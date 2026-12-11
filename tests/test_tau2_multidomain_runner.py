"""CPU-only regression for admission, resume, and immutable study identity."""

from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
runner = runpy.run_path(str(SCRIPTS / "tau2-multidomain.py"))
gpu = runner["gpu"]


class SchedulerTests(unittest.TestCase):
    def test_task_order_and_domain_ids(self):
        ids = ["0", "1", "2", "[mobile]foo|bar"]
        select = runner["select_tasks"]
        self.assertEqual(select("2,0-1", ids), ["2", "0", "1"])
        self.assertEqual(select("all", ids), ids)
        self.assertEqual(select(ids[-1], ids), [ids[-1]])
        for text in ["0,0-1", "1-4", "../", "", "3-1"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                select(text, ids)

    def test_shards_require_first_and_complete_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "q-00001-of-00002.gguf"
            second = root / "q-00002-of-00002.gguf"
            first.write_bytes(b"GGUF1")
            with self.assertRaises(FileNotFoundError):
                runner["model_record"](first, "a", 3, {})
            second.write_bytes(b"GGUF2")
            with self.assertRaises(ValueError):
                runner["model_record"](second, "a", 3, {})
            cache = {}
            agent = runner["model_record"](first, "agent", 3, cache)
            user = runner["model_record"](first, "user", 2, cache)
            self.assertEqual(agent["shards"], user["shards"])
            self.assertEqual(len(cache), 2)
            self.assertEqual((user["gpu_index"], agent["gpu_index"]), (2, 3))

    def test_visible_gpu_query_and_full_offload(self):
        with (
            patch.object(gpu.subprocess, "check_output", return_value="mock") as smi,
            patch.object(gpu, "_hw_cards", return_value={}) as parse,
        ):
            gpu._hw_probe()
        self.assertEqual(parse.call_count, 1)
        self.assertTrue(
            all(
                c.args[0][:3] == ["nvidia-smi", "-i", "2,3"] for c in smi.call_args_list
            )
        )
        log = "found 1 CUDA devices\noffloaded 70/70 layers to GPU"
        self.assertEqual(gpu.full_layers(log), 70)
        self.assertIsNone(gpu.full_layers(log.replace("70/70", "68/70")))
        self.assertIsNone(gpu.full_layers(log.replace("1 CUDA", "2 CUDA")))
        self.assertEqual(dict(zip(gpu.HW_MODELS, gpu.HW_GPUS)), dict(user=2, agent=3))

    def test_guard_single_failure_recovers_and_foreign_pid_retires(self):
        from unittest.mock import Mock

        card = dict(
            index=2,
            uuid="g2",
            compute_pids={44, 45},
            pid_names={"45": "other"},
            used=18000,
            util=99,
        )

        def owner():
            gpu._hw_require_owner(card, 44, {2: card})

        with self.assertRaisesRegex(RuntimeError, "45.*18000"):
            owner()
        for ticks, failures, expected in [
            (3, [OSError("smi"), None, None], 0),
            (3, [OSError("smi")] * 3, 1),
        ]:
            finished = Mock()
            finished.wait.side_effect = [False] * ticks + [True]
            abort = Mock()
            gpu._hw_watch(finished, lambda: None, Mock(side_effect=failures), abort)
            self.assertEqual(abort.call_count, expected)

    def test_freeze_protects_source_and_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = {"tasks": ["0"], "sources": {}}
            runner["freeze"](root, plan)
            runner["freeze"](root, plan)
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                runner["freeze"](root, {**plan, "tasks": ["1"]})

    def test_recover_scored_attempt_without_provider_or_second_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial = root / "attempts/task-0/native/abandoned/trial"
            trial.mkdir(parents=True)
            for key in ["simulation", "receipt"]:
                (trial / (key + ".json")).write_text("{}")
            plan = dict(run_id="x", domain="airline")

            def replay(_, __, folder, *args):
                record = dict(
                    **plan,
                    task_id="0",
                    arm="native",
                    reward=0,
                    official_rescore=0,
                    receipt_sha256=runner["digest"](folder / "receipt.json"),
                    trajectory_sha256=runner["digest"](folder / "simulation.json"),
                )
                runner["save"](folder / "rescore.json", record)

            obtain = runner["obtain_cell"]
            with patch.dict(obtain.__globals__, replay=replay):
                cell = obtain(root, plan, "0", "native", None, None, None)
                self.assertTrue((cell / "simulation.json").exists())
                self.assertEqual(
                    obtain(root, plan, "0", "native", None, None, None), cell
                )
                (cell / "receipt.json").write_text("corrupted")
                with self.assertRaises(ValueError):
                    obtain(root, plan, "0", "native", None, None, None)
