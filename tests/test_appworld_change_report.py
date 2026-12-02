import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/appworld-state-change.py"
analysis = runpy.run_path(str(SCRIPT))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def cli(cwd, *args):
    return subprocess.run([sys.executable, "-B", str(SCRIPT), *args], cwd=cwd, capture_output=True,
                          text=True, check=True).stdout


class ChangeReportTest(unittest.TestCase):
    def test_post_exposure_action_is_the_tool_from_the_exposed_request(self):
        trace = [
            dict(kind="model", call=1), dict(kind="tool", call=1, operation="list", ok=True),
            dict(kind="model", call=2), dict(kind="tool", call=2, operation="describe", ok=True),
            dict(kind="model", call=3), dict(kind="tool", call=3, operation="call", ok=True),
            dict(kind="model", call=4, hint_sha256="verified"),
            dict(kind="tool", call=4, operation="call", ok=False),
        ]
        batches = analysis["tool_batches"](trace)
        self.assertEqual(analysis["next_action"](batches[4]), "rejected")
        self.assertEqual(analysis["next_action"](batches[2]), "accepted")

    def test_missing_parallel_or_host_rejected_actions_stay_unidentified(self):
        tool = dict(kind="tool", operation="list", ok=True)
        rejected = dict(kind="tool_validation", ok=False)
        for batch in ([], [tool, tool], [tool, rejected], [rejected], [{**tool, "ok": None}]):
            with self.subTest(batch=batch):
                self.assertEqual(analysis["next_action"](batch), "unidentified")

    def test_prepare_freezes_configured_locations_without_a_running_endpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            formal = root / "base/appworld/formal-v1"
            tasks = [str(i) for i in range(8)]
            schedules = [[t, h, "catalog_dynamic"] for t in tasks for h in ("pi", "hermes")]
            write_json(formal / "plan.json", dict(tasks=tasks, schedules={"mistral": schedules},
                       models={"mistral": "model-registration.json"}, source_sha256={}, dataset={}, sdk={}, world_seed=1))
            write_json(formal / "model-registration.json", {"model": "local-model"})
            write_json(root / "base/appworld/observer-v2/amendment.json", {})
            write_json(root / "provider.json", dict(model="local-model", model_sha256="a" * 64))
            write_json(root / "deps/@earendil-works/pi-coding-agent/package.json", {"version": "fixture"})
            (root / "venv-python").symlink_to(sys.executable)
            cli(root, "prepare", "--run-dir", "experiment", "--baseline", "base", "--service", "provider.json",
                "--node-modules", "deps", "--world-python", "venv-python", "--hermes-python", "venv-python")
            plan = json.loads((root / "experiment/plan.json").read_text())
            self.assertEqual(plan["service"], str(root / "provider.json"))
            self.assertEqual(plan["baseline"], str(root / "base"))
            self.assertEqual(plan["world_python"], str(root / "venv-python"))
            self.assertEqual(plan["hermes_python"], str(root / "venv-python"))
            self.assertEqual(plan["pi_version"], "fixture")
            self.assertEqual(len(plan["schedule"]), 16)

    def test_report_replays_old_manifest_and_writes_only_selected_marker(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_json(root / "experiment/plan.json", {"baseline": "/relocated/archive",
                                                       "schedule": [["example", "pi"]]})
            official = dict(task_id="example", success=False, num_tests=2, pass_count=1)
            for directory, arm in (("base/appworld/formal-v1/mistral", "catalog_dynamic"),
                                   ("experiment/mistral", "catalog_state_change")):
                folder = root / directory / ("example-pi-" + arm)
                write_json(folder / "result.json", dict(task_id="example", host="pi", arm=arm, budget=16,
                           trace=[dict(kind="model", call=1, upstream_status=200)], model_calls=1, timeout=False,
                           host_exit=0, upstream_failures=0, tool_failures=0, limit_hit=False, completed_by_api=False,
                           pi_terminal={"stop_reason": "stop"}, result={"ok": True, "result": official},
                           retrieval={"decision": None, "rounds": []}))
                write_json(folder / "world/score.json", official)
                report_path = folder / "world/experiments/outputs/run/tasks/example/evaluation/report.md"
                report_path.parent.mkdir(parents=True)
                report_path.write_text("Fixture official report\n")
            args = ("report", "--run-dir", "experiment", "--baseline", "base")
            stdout = cli(root, *args)
            marker = root / "experiment/state-change-finished.json"
            self.assertEqual(json.loads(stdout), json.loads(marker.read_text()))
            self.assertEqual(json.loads(stdout)["ties"], 1)
            original_marker = marker.read_bytes()
            stdout = cli(root, *args, "--completion-marker", "controller/done.json")
            self.assertEqual(json.loads(stdout), json.loads((root / "controller/done.json").read_text()))
            self.assertEqual(marker.read_bytes(), original_marker)
            self.assertEqual(list((root / "base").rglob("*finished*")), [])

    def test_resumed_trial_uses_selected_provider_data_and_scratch(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            out, base, data = (root / name for name in ("experiment", "baseline", "data"))
            formal = base / "appworld/formal-v1"
            write_json(formal / "plan.json", {})
            write_json(formal / "mistral/finished.json", {})
            split = data / "datasets/dev.txt"
            split.parent.mkdir(parents=True)
            split.write_text("example\n")
            plan = dict(source_sha256={}, dataset={"split_sha256": analysis["digest"](split)},
                        baseline_plan_sha256=analysis["digest"](formal / "plan.json"), schedule=[["example", "pi"]],
                        interpreter="host-python", world_python="world-python", hermes_python="hermes-python",
                        budget=16, timeout=1500)
            service, work = root / "current-provider.json", root / "scratch"
            runner = analysis["run"]
            with patch.dict(runner.__globals__, usable_endpoint=lambda manifest, _: manifest == service), \
                 patch.object(subprocess, "run", side_effect=InterruptedError) as launch, \
                 patch("time.sleep", side_effect=AssertionError("unexpected provider wait")):
                with self.assertRaises(InterruptedError):
                    runner(out, plan, 1, base, service, data, work, root / "done.json")
            command = launch.call_args.args[0]
            self.assertEqual(command[0], "host-python")
            for name, value in (("--service", service), ("--data", data), ("--world-python", "world-python"),
                                ("--hermes-python", "hermes-python")):
                self.assertEqual(command[command.index(name) + 1], str(value))
            self.assertTrue(Path(command[command.index("--output") + 1]).is_relative_to(work))
