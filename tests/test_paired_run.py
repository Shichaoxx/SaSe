"""End-to-end calibration of trial ordering, the three arms and stored evidence."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from sase.core import Core
from sase.evaluate import schedule
from sase.evaluation import ARMS, cases


class PairedRunTests(unittest.TestCase):
    def test_schedule_is_reproducible_and_each_task_is_matched(self):
        tasks = cases(10, 2)
        first = schedule(tasks, 10)
        self.assertEqual(first, schedule(tasks, 10))
        self.assertNotEqual(first, schedule(tasks, 11))
        for i in range(0, len(first), 3):
            group = first[i:i + 3]
            self.assertEqual(set(ARMS), {t["arm"] for t in group})
            self.assertEqual(1, len({t["task_id"] for t in group}))

    def test_native_calibration_runs_without_skill_or_interventions(self):
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory) / "calibration"
            run = subprocess.run(
                ["npm", "run", "evaluate", "--", "--fixture", "--calibrate-native",
                 "--seed", "7301", "--per-type", "1", "--output", str(batch)],
                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            manifest = json.loads((batch / "manifest.json").read_text())
            observations = json.loads((batch / "observations.json").read_text())
            summary = json.loads((batch / "summary.json").read_text())
            calibration = json.loads((batch / "calibration.json").read_text())

            self.assertEqual(manifest["arms"], ["native"])
            self.assertEqual(manifest["pi_version"], "1.6.0")
            self.assertIsNone(manifest["skill_version"])
            self.assertEqual(len(observations), 3)
            self.assertEqual(manifest["order"], [{k: o[k] for k in ("task_id", "arm")} for o in observations])
            self.assertEqual({o["task_id"] for o in observations}, {t["task_id"] for t in cases(7301, 1)})
            for observation in observations:
                self.assertEqual(observation["arm"], "native")
                self.assertIsNone(observation["error"])
                self.assertGreater(observation["model_calls"], 0)
                self.assertEqual(observation["decisions"], [])
                self.assertIsNone(observation["trace_ref"])
            self.assertEqual(summary["comparisons"], [])
            self.assertEqual(summary["failures"], [])
            self.assertEqual(calibration["status"], "insufficient_sample")
            self.assertFalse((batch / "SKILL.md").exists())
            self.assertFalse((batch / "ledger.sqlite3").exists())

    def test_fixture_scores_and_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory) / "batch"
            candidate = Path("examples/candidates/cursor-stop/paginate/SKILL.md")
            run = subprocess.run([sys.executable, "-m", "sase.evaluate", "--fixture",
                                  "--skill", str(candidate), "--output", str(batch)], capture_output=True, text=True,
                                 timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            summary = json.loads((batch / "summary.json").read_text())
            self.assertFalse(summary["failures"])
            manifest = json.loads((batch / "manifest.json").read_text())
            obs = json.loads((batch / "observations.json").read_text())
            self.assertEqual(9, len(obs))
            snapshot = (batch / "SKILL.md").read_bytes()
            self.assertEqual(candidate.read_bytes(), snapshot)
            version = "paginate@" + sha256(snapshot).hexdigest()
            self.assertEqual(manifest["skill_version"], version)
            self.assertEqual(manifest["max_model_calls"], 6)
            self.assertEqual(manifest["order"], [{k: o[k] for k in ("task_id", "arm")} for o in obs])
            tasks = {t["task_id"]: t for t in manifest["tasks"]}
            for trial in obs:
                expected = trial["arm"] == "fixed" or (
                    trial["arm"] == "gated" and tasks[trial["task_id"]]["task_type"] == "all-more")
                self.assertLessEqual(trial["model_calls"], manifest["max_model_calls"])
                self.assertTrue(all(d["skill_version"] == version for d in trial["decisions"]))
                injected = [d for d in trial["decisions"] if d["assignment"] == "inject"]
                self.assertEqual(int(expected), len(injected))
                self.assertTrue(all(d["exposure_status"] == "observed" for d in injected))
                if trial["arm"] == "native":
                    self.assertEqual([], trial["decisions"])
                    self.assertNotIn("opportunity_outcomes", trial)
                    continue
                outcome = trial["opportunity_outcomes"]
                expected_action = "next_page" if tasks[trial["task_id"]]["task_type"] == "all-more" else "stop"
                self.assertEqual(expected_action, outcome["next_action"])
                core = Core(batch / "ledger.sqlite3")
                try:
                    decisions = core.handle({"v": 1, "op": "inspect", "workspace": trial["trace_ref"]})["decisions"]
                finally:
                    core.close()
                opportunity, = [d for d in decisions if d["eligibility"]]
                self.assertEqual(outcome["decision_id"], opportunity["decision_id"])
                self.assertEqual(len(opportunity["outcomes"]), 2)
                self.assertTrue(all(not d["outcomes"] for d in decisions if not d["eligibility"]))
                for window in ("proximal", "distal"):
                    self.assertEqual(outcome[window], {"value": True, "missing_reason": None})
                    self.assertIs(opportunity[window + "_outcome"]["value"], True)
