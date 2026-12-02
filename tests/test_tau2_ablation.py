import io
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from tau2_policy import ARMS, Opportunity, approved_catalog, digest, local_metrics, wire_reply

runner=runpy.run_path(str(ROOT/"scripts/tau2-prereg.py"))


class RetailPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db=Path(self.temp.name)/"skills.sqlite3"
        self.catalog=approved_catalog(self.db,"unit-retail")
        self.first="Please change my order."
        self.latest="Actually, keep it. What materials are available?"

    def evidence(self,arm):
        p=Opportunity(arm,self.catalog)
        p.start_generation()
        p.user(self.first)
        p.prepare({"messages":[{"role":"user","content":self.first}]})
        p.tools([SimpleNamespace(id="lookup",error=False)])
        p.user("Yes. ###STOP###")
        self.assertIsNone(p.boundary)
        p.start_generation()
        p.user(self.latest)
        body={"messages":[{"role":"system","content":"Retail policy"},{"role":"user","content":self.latest}]}
        before=json.dumps(body)
        outbound,r=p.prepare(body)
        self.assertEqual(json.dumps(body),before)
        self.assertEqual(r["outbound_sha256"],digest(outbound.decode()))
        self.assertEqual(r["body_sha256"] is not None,arm!="native")
        sent=json.loads(outbound)["messages"]
        self.assertEqual(sent[1:],body["messages"][1:])
        self.assertEqual(sent[0]["content"],r["outbound_system"])
        self.assertEqual(r["native_system"],"Retail policy")
        self.assertEqual(r["unique_leading_system"],True)
        msg={"choices":[{"message":{"content":"","tool_calls":[{"id":"wire-id","function":{"name":"get_product_details","arguments":"{}"}}]}}]}
        r.update(status=200,wire_reply=wire_reply(json.dumps(msg).encode()))
        p.start_generation()
        p.user("Yes, proceed")
        _,r2=p.prepare(body)
        self.assertFalse(r2["opportunity"])
        self.assertIsNone(r2["body_sha256"])
        return p.result()

    def trajectory(self):
        return {"task_id":"0","reward_info":{"db_check":{"db_match":False},"communicate_checks":None}, "messages":[
            {"role":"user","content":self.first}, {"role":"assistant","tool_calls":[{"id":"lookup","name":"look","arguments":{}}]},
            {"role":"tool","id":"lookup","error":False}, {"role":"assistant","content":"Do you still want the change?"},
            {"role":"user","content":self.latest}, {"role":"assistant","tool_calls":[{"id":"wire-id","name":"get_product_details","arguments":{}}]},
            {"role":"tool","id":"wire-id","error":False}, {"role":"assistant","content":"Here you are."},
            {"role":"user","content":"Thanks ###STOP###"}]}

    def test_three_arms_have_identical_boundary_and_distinct_selection(self):
        for arm,expected in zip(ARMS,(None,"retail-confirm-action","retail-resolve-scope")):
            evidence=self.evidence(arm)
            self.assertEqual(evidence["boundary"]["selected"],expected)
            self.assertEqual(evidence["boundary"]["user_number"],2)
            metrics=local_metrics(evidence,self.trajectory())
            self.assertEqual(metrics["exposed"],arm!="native")
            self.assertTrue(metrics["tool_success"])
            self.assertFalse(metrics["db"])
            folder=self.db.parent
            (folder/"receipt.json").write_text(json.dumps(evidence))
            (folder/"simulation.json").write_text(json.dumps(self.trajectory()))
            (folder/"config.json").write_text(json.dumps({"arm":arm,"protocol":runner["PROTOCOL"]}))
            checked=runner["verify_evidence"](folder,SimpleNamespace(id="0"),arm,{},{"local":metrics})
            self.assertEqual(checked["local"],metrics)

    def test_mismatch_provider_failure_parallel_and_missing_facts(self):
        e=self.evidence("static")
        sim=self.trajectory()
        rec=e["requests"][1]
        rec["status"]=503
        self.assertFalse(local_metrics(e,sim)["exposed"])
        self.assertIsNone(local_metrics(e,sim)["tool_success"])
        rec["status"]=200
        sim["messages"][5]["tool_calls"][0]["arguments"]={"wrong":1}
        self.assertIsNone(local_metrics(e,sim)["tool_success"])
        sim=self.trajectory()
        extra={"id":"next","name":"item","arguments":{}}
        sim["messages"][5]["tool_calls"].append(extra)
        rec["wire_reply"]["actions"].append({"id":"next","name":"item","arguments":{}})
        sim["messages"].insert(7,{"role":"tool","id":"next","error":True})
        m=local_metrics(e,sim)
        self.assertEqual(m["local_reason"],"parallel_batch")
        self.assertIsNone(m["tool_success"])
        self.assertEqual(len(m["tool_results"]),2)
        p=Opportunity("dynamic", self.catalog)
        p.user(self.first);p.user(self.latest)
        self.assertIsNone(p.boundary)
        p.tools([SimpleNamespace(id="failure",error=True)]);p.user("Yes, proceed")
        self.assertEqual(p.boundary["selected"],"retail-check-facts")
        _,r=p.prepare({"messages":[{"role":"user","content":"different turn"}]})
        self.assertFalse(r["customer_visible"])
        self.assertIsNone(r["body_sha256"])

    def test_official_budget_zero_and_ambiguous_system(self):
        e=self.evidence("native"); sim=self.trajectory()
        sim["reward_info"]={"db_check":None,"reward":0.0}
        self.assertIsNone(local_metrics(e,sim)["db"])
        for systems in ([],[{"role":"system","content":"a"}]*2):
            p=Opportunity("dynamic",self.catalog)
            p.user(self.first);p.tools([SimpleNamespace(id="a",error=False)]);p.user(self.latest)
            _,r=p.prepare({"messages":[*systems,{"role":"user","content":self.latest}]})
            self.assertFalse(r["unique_leading_system"])
            self.assertIsNone(r["body_sha256"])
        e=self.evidence("static")
        e["requests"][1]["outbound_system"]="tampered"
        with self.assertRaises(ValueError):
            local_metrics(e,self.trajectory())

    def test_retry_or_rewritten_id_does_not_receive_local_credit(self):
        e=self.evidence("dynamic")
        e["requests"].append({**e["requests"][1],"call":4,"body_sha256":None,"opportunity":False})
        m=local_metrics(e,self.trajectory())
        self.assertTrue(m["exposed"])
        self.assertIsNone(m["tool_success"])
        self.assertEqual(m["local_reason"],"multiple_requests_for_same_official_reply")
        e=self.evidence("dynamic")
        e["requests"][1]["wire_reply"]["actions"][0]["id"]="another-id"
        self.assertIsNone(local_metrics(e,self.trajectory())["tool_success"])

    def test_streamed_tool_fragment_assembly(self):
        items=[{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"lookup","arguments":"{"}}]}}]},
               {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}}]}]
        data="".join("data: "+json.dumps(i)+"\n\n" for i in items).encode()
        self.assertIsNone(wire_reply(data))
        self.assertEqual(wire_reply(data+b"data: [DONE]\n\n")["actions"],[{"id":"a","name":"lookup","arguments":{}}])

    def test_wire_forwards_verified_bytes_without_any_socket(self):
        import tau2_wire
        tracker=Opportunity("dynamic", self.catalog)
        tracker.start_generation(); tracker.user(self.first)
        tracker.tools([SimpleNamespace(id="a",error=False)])
        tracker.start_generation(); tracker.user(self.latest)
        body={"model":"fixture","messages":[{"role":"system","content":"Original policy"},
                                           {"role":"user","content":self.latest}]}
        original=json.dumps(body).encode()
        fake_server=MagicMock(); fake_server.__enter__.return_value.server_port=12345
        upstream=MagicMock(); reply=upstream.open.return_value.__enter__.return_value
        reply.status=200; reply.read.return_value=b'{"choices":[{"message":{"content":"Acknowledged"}}]}'
        with patch.object(tau2_wire,"ThreadingHTTPServer",return_value=fake_server) as factory, \
             patch.object(tau2_wire,"Thread"), patch.object(tau2_wire,"build_opener",return_value=upstream):
            with tau2_wire.agent_wire({"model":"fixture","endpoint":"http://127.0.0.1:9/v1"},tracker) as endpoint:
                relay=factory.call_args.args[1]
                handler=object.__new__(relay)
                handler.reply=MagicMock()
                handler.path="/v1/chat/completions"
                handler.headers={"Authorization":"Bearer "+endpoint["api_key"],"Content-Length":str(len(original))}
                handler.rfile=io.BytesIO(original)
                handler.do_POST()
                sent=upstream.open.call_args.args[0].data
                self.assertEqual(tracker.requests[0]["outbound_sha256"],digest(sent.decode()))
                self.assertEqual(json.loads(sent)["messages"][1:],body["messages"][1:])
                self.assertIn(self.catalog["retail-resolve-scope"]["body"],json.loads(sent)["messages"][0]["content"])
                self.assertEqual(tracker.requests[0]["status"],200)
                self.assertEqual(tracker.requests[0]["wire_reply"]["text_sha256"],digest("Acknowledged"))

    def test_generic_legacy_report_uses_planned_tasks_and_models(self):
        folder=self.db.parent;(folder/"tau2").mkdir()
        plan={"task_ids":["100"],"seed":300,"temperature":0,"max_steps":60,"max_errors":10,
              "max_tokens_per_response":768,"user_model":"user","upstream_commit":"test"}
        finish=runpy.run_path(str(ROOT/"scripts/tau2-batch.py"))["finish"]
        finish(folder,plan,{("new","100"):{"reward":0}},{"new":"custom"})
        text=(folder/"tau2/report.md").read_text()
        self.assertIn("custom 通过 0/1",text)
        self.assertIn("100",text)
        self.assertEqual(json.loads((folder/"tau-finished.json").read_text())["actual_n"],1)
