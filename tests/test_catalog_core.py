import tempfile
import unittest
from pathlib import Path

from sase.core import CAPABILITIES, CATALOG_POLICIES, CATALOG_SKILLS, Core, parse_skill


ROOT = Path(__file__).resolve().parents[1]


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.core = Core(Path(self.directory.name, "ledger.sqlite"))
        self.addCleanup(self.core.close)
        self.versions = {}
        for name in CATALOG_SKILLS:
            content = (ROOT / "examples/catalog" / name / "SKILL.md").read_text()
            self.versions[name] = self.call("import", content=content)["skill_version"]

    def call(self, op, *, run="r", **params):
        return self.core.handle(dict(v=1, workspace="w", session="s", run=run, branch="b",
                                     op=op, **params))

    def facts(self, goal, more, *, run="r"):
        for kind, seq, value in [("goal", 0, goal), ("page", 2, more), ("first_page", 2, True)]:
            self.call("event", run=run, event_id=kind, kind=kind, seq=seq,
                      tool_call_id="tool", value=value)

    def decide(self, arm, *, call_id="d", run="r"):
        return self.call("decide", run=run, call_id=call_id, episode_id="episode",
                         capabilities=dict.fromkeys(CAPABILITIES, True), as_of_seq=2,
                         evaluation_policy=arm)

    def test_selection_content_and_one_opportunity(self):
        for version in self.versions.values():
            self.call("approve", skill_version=version)
        for goal in ("all", "first"):
            for more in (True, False):
                for arm in CATALOG_POLICIES:
                    with self.subTest(goal=goal, more=more, arm=arm):
                        run = f"{goal}-{more}-{arm}"
                        self.facts(goal, more, run=run)
                        d = self.decide(arm, run=run)
                        proceed = arm == "catalog_fixed" or (goal == "all" and
                                  (arm == "catalog_static" or more))
                        name = "paginate-continue" if proceed else "paginate-stop"
                        self.assertEqual(d["state"]["catalog_candidates"], self.versions)
                        self.assertEqual(d["state"]["selected_skill"], name)
                        self.assertEqual(d["skill_version"], self.versions[name])
                        body = parse_skill((ROOT / "examples/catalog" / name / "SKILL.md").read_text())[1]
                        self.assertTrue(d["patch"].endswith(body))
                        self.assertTrue(d["eligibility"])
                        self.assertEqual(d, self.decide(arm, run=run))
                        again = self.decide(arm, call_id="new", run=run)
                        self.assertEqual(again["reason"], "opportunity_used")
                        self.assertIsNone(again["state"]["selected_skill"])

    def test_static_uses_initial_goal(self):
        for version in self.versions.values():
            self.call("approve", skill_version=version)
        self.facts("all", True)
        self.call("event", event_id="updated", kind="goal", seq=1, value="first")
        static = self.decide("catalog_static")
        self.assertEqual(static["state"]["initial_goal"], "all")
        self.assertIn("goal", static["state"]["event_ids"])
        self.assertEqual(static["state"]["selected_skill"], "paginate-continue")
        self.assertEqual(self.decide("catalog_dynamic", call_id="dynamic")["state"]["selected_skill"], "paginate-stop")

    def test_catalog_requires_both_approvals_and_resolved_state(self):
        self.call("approve", skill_version=self.versions["paginate-continue"])
        self.facts("all", True)
        missing = self.decide("catalog_fixed")
        self.assertEqual(missing["reason"], "incomplete_approved_catalog")
        self.assertIsNone(missing["state"]["catalog_candidates"]["paginate-stop"])
        self.call("approve", skill_version=self.versions["paginate-stop"])
        for goal, more in [(None, True), ("all", None)]:
            run = str((goal, more))
            self.facts(goal, more, run=run)
            for arm in CATALOG_POLICIES:
                result = self.decide(arm, call_id=arm, run=run)
                self.assertFalse(result["eligibility"])
                self.assertIsNone(result["patch"])
                self.assertIsNone(result["state"]["selected_skill"])
