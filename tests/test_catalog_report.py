from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from sase import catalog_report as report
from sase.catalog_evaluate import catalog_files, freeze, paired
from sase.core import CAPABILITIES, CATALOG_SKILLS, Core
from sase.evaluate import record_outcomes
from sase.evaluation import cases, score


class CatalogReportTests(unittest.TestCase):
    def test_overriding_one_approved_skill_preserves_the_other_version(self):
        default = catalog_files([])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "skill.md")
            path.write_bytes(b"---\r\nname: paginate-stop\r\ndescription: test\r\n---\r\nFinish in JSON.\r\n")
            selected = catalog_files([path])
            self.assertEqual(selected["paginate-continue"], default["paginate-continue"])
            core = Core(Path(folder, "ledger.sqlite3"))
            try:
                actual = core.handle(dict(v=1, op="import", workspace="test", content=path.read_text()))
            finally:
                core.close()
            self.assertEqual(selected["paginate-stop"]["skill_version"], actual["skill_version"])
            self.assertNotEqual(selected["paginate-stop"], default["paginate-stop"])
            with self.assertRaises(ValueError):
                catalog_files([path, path])

    def test_strict_scoring_and_observability(self):
        task = cases(60)[2]
        good = dict(final_ids=task["pages"][0], tool_pages=[1], model_calls=2, first_page_next_action="stop")
        for patch in ({}, {"tool_pages": [1, 1]}, {"final_ids": None}, {"final_ids": ["extra"]},
                      {"final_ids": task["pages"][0]*2}, {"tool_pages": [True]}, {"tool_pages": [1, 2]},
                      {"termination_reason": "output_limit"}, {"termination_reason": "model_call_budget"},
                      {"error": "provider_error"}, {"tool_pages": None}):
            row = good | patch
            self.assertIs(report.strict_score(task, row), score(task, row)["success"])
        for patch, no_window in [({"first_reply_tool_count": 2}, True), ({"tool_pages": [2, 1]}, True),
                                 ({"tool_pages": []}, True), ({"error": "timeout", "tool_pages": []}, False),
                                 ({"tool_pages": [1, 2]}, False)]:
            row = good | patch | {"first_page_next_action": "unknown"}
            self.assertEqual(report.measures(task, row).no_window, no_window)
        with self.assertRaises(ValueError):
            report.measures(task, good | {"first_reply_tool_count": 2})

    def test_layout_bootstrap_and_conditional_denominators(self):
        tasks = cases(10, per_type=3)
        rows = {}
        for i, task in enumerate(tasks):
            for arm, local, final in [("catalog_static", i % 2 == 0, i % 4 == 0),
                                      ("catalog_dynamic", True, i % 3 == 0)]:
                rows[task["task_id"], arm] = report.Measures(local, final if i != 3 else None, False)
        x = report.compare(tasks, rows, "catalog_static")
        control = paired(tasks, {k: (v.local, v.final) for k, v in rows.items()}, "catalog_static")
        self.assertEqual(x["final"]["ci"], tuple(control["final_cluster_bootstrap95"]))
        self.assertEqual(x["final"]["n"], 8)
        self.assertEqual(x["final"]["clusters"], 3)
        self.assertEqual(x["local"]["n"], 9)
        self.assertEqual(x["improved"]["missing"], 1)
        self.assertEqual(sum(x["improved"].values()), 4)
        c = report.arm_counts(r for (_, a), r in rows.items() if a == "catalog_static")
        self.assertEqual(c["local_1_final_0"] + c["local_1_final_1"], 5)
        self.assertEqual(c["local_0_final_0"] + c["local_0_final_1"], 3)

    def test_sqlite_payload_and_outcomes_must_match_per_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            db = base/"trial.sqlite3"
            core = Core(db)
            versions = {}
            def request(op, **kwargs):
                return core.handle(dict(v=1, op=op, session="s", branch="b", run="r", workspace="w", **kwargs))
            try:
                for slug in CATALOG_SKILLS:
                    content = f"---\nname: {slug}\ndescription: fixture\n---\n{slug}"
                    versions[slug] = request("import", content=content)["skill_version"]
                    request("approve", skill_version=versions[slug])
                for kind, seq, value in [("goal", 0, "all"), ("page", 1, False), ("first_page", 1, True)]:
                    request("event", seq=seq, value=value, kind=kind, event_id=kind, tool_call_id="tool")
                d = request("decide", as_of_seq=1, episode_id="e", call_id="c", evaluation_policy="catalog_dynamic",
                            capabilities=dict.fromkeys(CAPABILITIES, True))
                for kind, loc in [("delivered", "context"), ("observed", "request_payload")]:
                    request("receipt", decision_id=d["decision_id"], receipt_id=kind, kind=kind, location=loc)
            finally:
                core.close()
            task = cases(11)[2]
            row = dict(task_id=task["task_id"], arm="catalog_dynamic", tool_pages=[1], final_ids=task["pages"][0],
                       ledger=db.name, trace_ref="w", first_page_next_action="stop", model_calls=2, decisions=[dict(
                           decision_id=d["decision_id"], assignment="inject", skill_version=d["skill_version"],
                           exposure_status="observed", receipt_locations=["context", "request_payload"], next_action="stop")])
            row["opportunity_outcomes"] = record_outcomes(db, "w", task, row)
            result = report.measures(task, row)
            self.assertEqual(report.audit_trial(base, row, result, versions), [])
            self.assertTrue(result.observed)
            with sqlite3.connect(db) as conn:
                conn.execute("DELETE FROM evidence WHERE entry_id='observed'")
            result = report.measures(task, row)
            self.assertTrue(report.audit_trial(base, row, result, versions))
            self.assertFalse(result.observed)

    def test_empty_partial_render_and_wrong_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            plan = freeze(base, 55, 1)
            self.assertIn("已归档 0/48", report.render(base, ["test"]))
            dest = base/"test/pi"
            dest.mkdir(parents=True)
            manifest = dict(host="pi", plan_sha256="bad", skills={})
            p = dest/"manifest.json"
            p.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                report.render(base, ["test"])
            manifest["plan_sha256"] = sha256((base/"plan.json").read_bytes()).hexdigest()
            p.write_text(json.dumps(manifest))
            i, (task_id, arm, _) = next((i, q) for i, q in enumerate(q for q in plan["schedule"] if q[2] == "pi")
                                        if q[1] == "native")
            task = next(t for t in plan["tasks"] if t["task_id"] == task_id)
            row = dict(task_id=task_id, arm=arm, tool_pages=[1], decisions=[], final_ids=task["pages"][0],
                       first_page_next_action="stop", model_calls=2)
            (dest/"trials").mkdir()
            (dest/"trials"/f"{i:04d}.json").write_text(json.dumps(row))
            self.assertIn("已归档 1/48", report.render(base, ["test"]))
