"""五臂在线选择和复评后信用的 CPU 回归。 / Offline retrieval, attribution and replay-credit tests."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tau2_multidomain_policy import (
    ARMS, DOMAINS, TAG, Policy, apply_official_credit, approved_catalog, digest, history_snapshot, local_metrics,
)


class MultiDomainPolicyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bank = self.root / "history.sqlite3"
        self.catalog = approved_catalog("airline", self.root / "skills.sqlite3", "test")

    def scenario(self, arm, *, run="cell", task="fixture", score=0, history=None, retry=False):
        p = Policy("airline", arm, self.catalog, run_id=run, history=history)
        sim = {"task_id":task, "reward_info":{"reward":score}, "messages":[]}
        first, later = "Please change the booking.", "Actually, keep everything."
        initial = {"role":"user","content":first}
        lookup = {"id":"lookup","name":"get_booking","arguments":{"id":"synthetic"}}
        second = {"role":"tool","id":"lookup","error":False}
        third = {"role":"user","content":later}
        fix = {"id":"next","name":"get_booking","arguments":{"id":"different"}}
        for index, (source, response) in enumerate(((initial,{"tool_calls":[lookup]}),(second,{"content":"What now?"}),
                                                    (third,{"tool_calls":[fix]}))):
            p.start_generation()
            if source["role"] == "user":
                p.user(source["content"])
                request = source.copy()
            else:
                p.tools([SimpleNamespace(id="lookup",error=False,name="get_booking",requestor="assistant")])
                request = {"role":"tool","tool_call_id":"lookup","content":"Synthetic result."}
            sim["messages"].extend([source, {"role":"assistant",**response}])
            wire = {"model":"synthetic","messages":[{"role":"system","content":"Original policy."},request]}
            raw, receipt = p.prepare(wire)
            self.assertEqual(wire["messages"][0]["content"],"Original policy.")
            self.assertEqual(json.loads(raw)["messages"][1:],wire["messages"][1:])
            self.assertEqual(sha256(raw).hexdigest(),receipt["outbound_sha256"])
            receipt.update(status=200,wire_reply={"actions":response.get("tool_calls",[]),
                                                  "text_sha256":digest(response.get("content",""))})
            if retry and index == 2:
                _, again=p.prepare(wire)
                again.update(status=200,wire_reply=receipt["wire_reply"])
        sim["messages"].append({"role":"tool","id":"next","error":True})
        return p.result(), sim

    def archive(self, *, run, task, reward):
        e, sim = self.scenario("step_dynamic_evolve",run=run,task=task,score=reward,
                               history=history_snapshot(self.bank,"airline"))
        folder=self.root/run
        folder.mkdir()
        row={"domain":"airline","arm":"step_dynamic_evolve","run_id":run,"task_id":task,"official_rescore":reward}
        for name, obj, key in (("receipt",e,"receipt_sha256"),("simulation",sim,"trajectory_sha256")):
            raw=json.dumps(obj).encode()
            (folder/(name+".json")).write_bytes(raw)
            row[key]=sha256(raw).hexdigest()
        return row,folder,e

    def test_five_real_wire_paths_share_observations_but_differ_in_delivery(self):
        expected={"native":[None]*3,
                  "task_static":["confirm-action"]*3,
                  "step_oneshot":[None,None,"resolve-scope"],
                  "step_dynamic":["confirm-action",None,"resolve-scope"],
                  "step_dynamic_evolve":["confirm-action",None,"resolve-scope"]}
        for arm in ARMS:
            with self.subTest(arm=arm):
                e,sim=self.scenario(arm)
                rows=local_metrics(e,sim)
                self.assertEqual([d["state"] for d in e["decisions"]],
                                 ["initial/user/change_request/none/none", "after_tool/tools/change_request/success/read",
                                  "after_tool/user/revised_scope/success/read"])
                self.assertEqual([r["received_sha256"] for r in rows],[
                    self.catalog["airline-"+n]["sha256"] if n else None for n in expected[arm]])
                self.assertEqual([r["tool_success"] for r in rows],[True,None,False])
                self.assertEqual([r["next_action"] for r in rows],[["get_booking"],["text"],["get_booking"]])
                self.assertTrue(all(r["next_reply_matched"] for r in rows))
                self.assertEqual(len({d["decision_id"] for d in e["decisions"]}),3)

    def test_catalog_approved_hash_and_cross_domain_isolation(self):
        for domain in DOMAINS:
            bank=self.root/(domain+".db")
            skills=approved_catalog(domain,bank,"fixture")
            with sqlite3.connect(bank) as con:
                self.assertEqual(con.execute("SELECT COUNT(*) FROM active").fetchone()[0],3)
            self.assertEqual(len(skills),3)
            for name, entry in skills.items():
                self.assertTrue(name.startswith(domain+"-"))
                self.assertEqual(digest(entry["body"]),entry["sha256"])
        contaminated=dict(self.catalog)
        contaminated["airline-check-facts"]={**contaminated["airline-check-facts"],"body":"arbitrary"}
        with self.assertRaises(ValueError):
            Policy("airline","step_dynamic",contaminated,run_id="bad")

    def test_next_customer_and_tool_choices_both_depend_on_previous_turn(self):
        def trace(arm, initial, error):
            p=Policy("airline", arm, self.catalog, run_id="joint")
            p.start_generation()
            p.user(initial)
            p.start_generation()
            p.tools([SimpleNamespace(id="read",name="get_reservation",error=error)])
            p.start_generation()
            p.user("Yes, please proceed.")
            return p.result()["decisions"]
        for arm in ("step_oneshot","step_dynamic","step_dynamic_evolve"):
            ok=trace(arm,"Change the itinerary.",False)
            failed=trace(arm,"Change the itinerary.",True)
            self.assertEqual(ok[-1]["selected_skill"],"airline-confirm-action")
            self.assertEqual(failed[-1]["selected_skill"],"airline-check-facts")
            self.assertNotEqual(ok[-1]["state_bucket"],failed[-1]["state_bucket"])
        ordinary=trace("step_dynamic","What are the available options?",False)[1]
        revised=trace("step_dynamic","Actually, keep the original itinerary.",False)[1]
        self.assertIsNone(ordinary["selected_skill"])
        self.assertEqual(revised["selected_skill"],"airline-resolve-scope")
        self.assertEqual(revised["state_features"]["latest_user_intent"],"revised_scope")
        self.assertEqual(revised["state_features"]["trigger"],"tools")

    def test_attempts_retries_and_ambiguous_cases_never_get_duplicate_local_credit(self):
        for arm in ("task_static","step_dynamic"):
            e,sim=self.scenario(arm,retry=True)
            rows=local_metrics(e,sim)
            self.assertEqual(rows[-1]["local_reason"],"multiple_requests")
            self.assertIsNone(rows[-1]["local_credit"])
            self.assertFalse(rows[-1]["credit_eligible"])
            self.assertEqual(rows[-1]["received_requests"],2 if arm=="task_static" else 1)
        e,sim=self.scenario("step_dynamic")
        e["requests"][0]["status"]=503
        self.assertFalse(local_metrics(e,sim)[0]["exposed"])
        self.assertIsNone(local_metrics(e,sim)[0]["local_credit"])
        e,sim=self.scenario("step_dynamic")
        e["requests"][-1]["wire_reply"]["actions"]=[{"id":"rewritten","name":"get_booking","arguments":{}}]
        self.assertEqual(local_metrics(e,sim)[-1]["local_reason"],"wire_reply_mismatch")
        e,sim=self.scenario("step_dynamic")
        e["requests"][0]["outbound_system"]+=" forged"
        with self.assertRaises(ValueError):
            local_metrics(e,sim)
        p=Policy("airline","step_dynamic",self.catalog,run_id="ambiguous")
        p.start_generation()
        p.tools([SimpleNamespace(id="user-tool",error=False,requestor="user")])
        body={"messages":[{"role":"system","content":"Policy"},{"role":"tool","tool_call_id":"user-tool","content":TAG+"bad"}]}
        _,record=p.prepare(body)
        self.assertIsNone(record["body_sha256"])
        self.assertFalse(p.result()["decisions"])
        p.start_generation()
        p.user("change the booking")
        _,record=p.prepare({"messages":[{"role":"system","content":"a"},{"role":"system","content":"b"},
                                        {"role":"user","content":"change the booking"}]})
        self.assertIsNone(record["body_sha256"])

    def test_official_credit_exactly_once_after_replay_without_cross_domain_scores(self):
        self.assertFalse(self.bank.exists())
        row,folder,e=self.archive(run="first",task="A",reward=0)
        row.update(run_id="study", credit_run_id="first")
        self.assertFalse(self.bank.exists())
        wrong={**row,"official_rescore":1}
        with self.assertRaises(ValueError):
            apply_official_credit(self.bank,wrong,folder)
        with ThreadPoolExecutor(max_workers=2) as pool:
            applied=list(pool.map(lambda _: apply_official_credit(self.bank,row,folder),range(2)))
        self.assertEqual(sorted(r["applied"] for r in applied),[False,True])
        snap=history_snapshot(self.bank,"airline")
        self.assertEqual(snap["revision"],1)
        score=snap["scores"][e["decisions"][-1]["state_bucket"]]["airline-resolve-scope"]
        self.assertEqual((score["local_n"],score["local_sum"],score["global_n"],score["global_sum"]),(1,0.0,1,0.0))
        with sqlite3.connect(self.bank) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM credit_events").fetchone()[0],3)
        self.assertEqual(history_snapshot(self.bank,"telecom")["scores"],{})
        evolved,sim=self.scenario("step_dynamic_evolve",history=snap)
        self.assertEqual(evolved["decisions"][-1]["reason"],"prior_official_credit")
        self.assertIsNone(evolved["decisions"][-1]["selected_skill"])
        second,d2,e2=self.archive(run="second",task="B",reward=1)
        self.assertEqual(apply_official_credit(self.bank,second,d2)["revision"],2)
        again=apply_official_credit(self.bank,row,folder)
        self.assertEqual((again["applied"],again["revision"]),(False,1))
        self.assertEqual(history_snapshot(self.bank,"airline")["revision"],2)
        with self.assertRaises(ValueError):
            apply_official_credit(self.bank,{**row,"receipt_sha256":"0"*64},folder)

    def test_stale_history_and_conflicting_task_replay_rejected_atomically(self):
        row,folder,_=self.archive(run="one",task="A",reward=0)
        stale,stale_folder,_=self.archive(run="stale",task="B",reward=0)
        apply_official_credit(self.bank,row,folder)
        with self.assertRaisesRegex(ValueError,"revision"):
            apply_official_credit(self.bank,stale,stale_folder)
        other,d,_=self.archive(run="other",task="A",reward=1)
        with self.assertRaisesRegex(ValueError,"already consumed"):
            apply_official_credit(self.bank,other,d)
        self.assertEqual(history_snapshot(self.bank,"airline")["revision"],1)


if __name__ == "__main__":
    unittest.main()
