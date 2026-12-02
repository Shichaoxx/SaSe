from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile
import unittest

from sase.appworld_retrieval import AppWorldRetrieval, ARMS, INSPECT, REPAIR, SKILLS, VERIFY
from sase.core import Core


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name, "ledger.sqlite")

    def make(self, arm, instruction="Send an update", workspace=None):
        return AppWorldRetrieval(self.db, workspace or arm, arm, instruction)

    def test_first_round_is_matched_and_uses_real_approvals(self):
        for arm, expected in zip(ARMS, (None, INSPECT, VERIFY, REPAIR)):
            with self.subTest(arm=arm):
                r = self.make(arm)
                self.assertIsNone(r.next_hint())
                self.assertEqual(r.report()["status"], "no_tool_feedback")
                r.observe("call", "app", "operation", False)
                self.assertEqual(r.report()["status"], "awaiting_model_request")
                hint = r.next_hint()
                result = r.report()
                decision = result["decision"]
                self.assertTrue(decision["eligibility"])
                self.assertEqual(decision["first_round_feedback"], "repair")
                self.assertEqual(decision["feedback_ids"], [e["id"] for e in result["events"]])
                self.assertEqual(decision["selected_skill"], expected)
                if expected is None:
                    self.assertIsNone(hint)
                    self.assertEqual(result["candidates"], {})
                else:
                    self.assertCountEqual(result["candidates"], SKILLS)
                    self.assertEqual(decision["skill_version"], result["candidates"][expected])
                    self.assertEqual(decision["body_sha256"], sha256(hint.encode()).hexdigest())
                    with sqlite3.connect(self.db) as conn:
                        body, = conn.execute("SELECT body FROM skills WHERE workspace=? AND version=?",
                                             (arm, decision["skill_version"])).fetchone()
                    self.assertEqual(hint, body)
                r.observe("list", None, None, True)
                self.assertIsNone(self.make(arm).next_hint())
                self.assertEqual(r.report()["decision"], decision)

    def test_mixed_batch_consumes_opportunity_in_all_arms(self):
        for arm in ARMS:
            r = self.make(arm)
            r.observe("list", None, None, True)
            r.observe("call", "app", "api", True)
            self.assertIsNone(r.next_hint())
            d = r.report()["decision"]
            self.assertEqual(d["reason"], "mixed_feedback")
            self.assertFalse(d["eligibility"])
            self.assertEqual(len(d["feedback_ids"]), 2)
            r.observe("describe", "app", "api", True)
            self.assertIsNone(r.next_hint())

    def test_dynamic_buckets_and_missing_evidence(self):
        for i, (op, app, api, ok, expected) in enumerate([
                ("list", None, None, True, INSPECT), ("describe", "app", "api", True, INSPECT),
                ("call", "app", "api", True, VERIFY), ("list", "bad-app", None, False, REPAIR),
                ("call", None, None, True, None), ("call", "app", "api", None, None),
                ("invented", "app", "api", False, None)]):
            r = self.make("catalog_dynamic", workspace=f"trial-{i}")
            r.observe(op, app, api, ok)
            r.next_hint()
            self.assertEqual(r.report()["decision"]["selected_skill"], expected)
        r = self.make("catalog_static", instruction="   ")
        r.observe("list", None, None, True)
        self.assertIsNone(r.next_hint())
        self.assertEqual(r.report()["decision"]["reason"], "missing_instruction")

    def test_atomic_allocation_and_preservation_of_changed_approval(self):
        r = self.make("catalog_dynamic")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: r.observe("call", "app", "api", True), range(4)))
            hints = list(pool.map(lambda _: r.next_hint(), range(8)))
        self.assertEqual(sum(hint is not None for hint in hints), 1)
        self.assertEqual(len(r.report()["decision"]["feedback_ids"]), 4)
        r = self.make("catalog_fixed", workspace="changed")
        core = Core(self.db)
        try:
            content = f"---\nname: {REPAIR}\ndescription: A new review.\n---\nReplacement"
            version = core.handle(dict(v=1, op="import", workspace="changed", content=content))["skill_version"]
            core.handle(dict(v=1, op="approve", workspace="changed", skill_version=version))
        finally:
            core.close()
        r = self.make("catalog_fixed", workspace="changed")
        r.observe("list", None, None, True)
        self.assertIsNone(r.next_hint())
        self.assertEqual(r.report()["decision"]["reason"], "approved_catalog_changed")

    def test_text_is_reduced_to_intent_and_presence(self):
        for arm, instruction, expected in [("catalog_static", "Repair private-canary", REPAIR),
                                           ("catalog_static", "Read private-canary", INSPECT)]:
            r = self.make(arm, workspace=expected, instruction=instruction)
            r.observe("call", "private-canary", "private-canary", True)
            r.next_hint()
            self.assertEqual(r.report()["decision"]["selected_skill"], expected)
        self.assertNotIn(b"private-canary", self.db.read_bytes())

    def test_change_uses_first_distinct_clear_batch_once_across_reopens_and_retries(self):
        arm = "catalog_state_change"
        r = self.make(arm)
        self.assertIsNone(r.next_hint(request_call=1))
        r.observe("list", None, None, True, source_call=1)
        r.observe("call", "app", "api", True, source_call=1)
        self.assertIsNone(r.next_hint(request_call=2))
        r.observe("list", None, None, True, source_call=2)
        self.assertIsNone(r.next_hint(request_call=3))
        r.observe("call", None, None, True, source_call=3)
        self.assertIsNone(r.next_hint(request_call=4))
        self.assertIsNone(r.next_hint(request_call=5))
        r.observe("describe", "app", "api", True, source_call=5)
        self.assertIsNone(r.next_hint(request_call=6))
        reopened = self.make(arm)
        reopened.observe("call", "app", "api", False, source_call=6)
        reopened.observe("call", "app", "api", False, source_call=6)
        with ThreadPoolExecutor(4) as pool:
            hints = list(pool.map(lambda _: reopened.next_hint(request_call=7), range(4)))
        self.assertEqual(sum(h is not None for h in hints), 1)
        result = reopened.report()
        d = result["decision"]
        self.assertEqual([x["state"] for x in result["rounds"]], ["mixed", "inspect", "unknown", "inspect", "repair"])
        self.assertEqual((d["initial_tool_call"], d["trigger_tool_call"], d["request_call"]), (2, 6, 7))
        self.assertEqual((d["initial_feedback"], d["trigger_feedback"], d["selected_skill"]), ("inspect", "repair", REPAIR))
        self.assertEqual(d["feedback_ids"], [e["id"] for e in result["events"][-2:]])
        self.assertEqual(d["body_sha256"], sha256(next(h for h in hints if h).encode()).hexdigest())
        reopened.observe("call", "app", "api", True, source_call=7)
        self.assertIsNone(reopened.next_hint(request_call=8))

    def test_change_never_delivers_on_equal_ambiguous_stale_or_missing_rounds(self):
        r = self.make("catalog_state_change")
        for i in (1, 2, 3):
            r.observe("list", None, None, True, source_call=i)
            self.assertIsNone(r.next_hint(request_call=i+1))
        r.observe("call", "app", "api", False, source_call=1)
        self.assertIsNone(r.next_hint(request_call=2))
        r.observe("call", "app", "api", False, source_call=4)
        r.observe("unknown", None, None, None, source_call=4)
        self.assertIsNone(r.next_hint(request_call=5))
        self.assertIsNone(r.next_hint(request_call=6))
        self.assertIsNone(r.report()["decision"])
