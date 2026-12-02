import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from sase.evaluation import cases
from test_call_budget import ROOT, provider


class CatalogPiTests(unittest.TestCase):
    def trial(self, arm, *, kind="all-last", limit=6, **options):
        task = next(task for task in cases(19) if task["task_type"] == kind)
        with tempfile.TemporaryDirectory() as directory, provider(task, **options) as (url, _):
            config = dict(case=task, arm=arm, model="synthetic", baseUrl=url, workspace=arm,
                          db=str(Path(directory)/"ledger.sqlite"), maxModelCalls=limit, timeoutMs=60000)
            result = subprocess.run(["node", "scripts/eval-runner.mjs"], cwd=ROOT, input=json.dumps(config),
                                    capture_output=True, text=True, check=True, timeout=90)
            return json.loads(result.stdout)

    def test_real_pi_exposes_selected_candidate_with_shared_native_measurement(self):
        for arm, name in [("native", None), ("catalog_fixed", "paginate-continue"),
                          ("catalog_static", "paginate-continue"), ("catalog_dynamic", "paginate-stop")]:
            with self.subTest(arm=arm):
                row = self.trial(arm, finish_on=2)
                self.assertIsNone(row["error"], row)
                self.assertEqual(row["first_page_next_action"], "stop")
                selected = [d for d in row["decisions"] if d.get("eligibility")]
                if name is None:
                    self.assertEqual(row["decisions"], [])
                else:
                    self.assertEqual(len(selected), 1, row)
                    self.assertEqual(selected[0]["selected_skill"], name)
                    self.assertEqual(selected[0]["catalog_candidates"][name], selected[0]["skill_version"])
                    self.assertIn("request_payload", selected[0]["receipt_locations"])
                    self.assertEqual(selected[0]["next_action"], "stop")

    def test_missing_or_parallel_first_request_never_opens_window(self):
        for arm in ("native", "catalog_dynamic"):
            for first in ((1, 2), (2,), (3,)):
                with self.subTest(arm=arm, first=first):
                    row = self.trial(arm, kind="all-more", finish_on=3, first_pages=first, following_pages=(1,))
                    self.assertIsNone(row["error"], row)
                    self.assertEqual(row["first_page_next_action"], "unknown")
                    self.assertFalse(any(d["assignment"] == "inject" for d in row["decisions"]))

    def test_native_action_is_classified_from_the_immediate_reply(self):
        for pages, expected in [((2,), "next_page"), ((1,), "other_tools"), ((2, 3), "other_tools")]:
            row = self.trial("native", kind="all-more", finish_on=3, following_pages=pages, limit=2)
            self.assertEqual(row["first_page_next_action"], expected)
        for reason in ("length", "http_error"):
            row = self.trial("native", finish_on=2, finish_reason=reason)
            self.assertEqual(row["first_page_next_action"], "unknown")
        self.assertEqual(self.trial("native", finish_on=2, limit=1)["first_page_next_action"], "unknown")
