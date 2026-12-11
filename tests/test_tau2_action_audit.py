"""Offline regressions for semantic alignment and pairing. 全部测试不访问 GPU 或网络。"""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tau2_action_audit as a  # noqa: E402
import tau2_audit_inputs as inputs  # noqa: E402


def ref(i, name, args, **more):
    return dict(action_id=i, name=name, arguments=args, **more)


def call(i, name, args):
    return dict(id=i, name=name, arguments=args, requestor="assistant")


def reply(*calls):
    return dict(role="assistant", tool_calls=list(calls))


def result(i, error=False):
    return dict(role="tool", id=i, error=error, requestor="assistant")


class ActionTests(unittest.TestCase):
    def test_complete_nested_parameters(self):
        gold = [
            ref(
                "w",
                "write",
                {"x": {"a": 50, "passengers": ["a", "b"]}, "confirmed": True},
            )
        ]
        self.assertEqual(
            a.candidates(
                call("a", "write", {"x": {"a": 50, "passengers": ["a", "b"]}}), gold
            ),
            [],
        )
        self.assertEqual(a.candidates(call("a", "write", {}), gold), [])
        self.assertEqual(
            a.candidates(
                call(
                    "a",
                    "write",
                    {"x": {"passengers": ["a", "b"], "a": 50}, "confirmed": True},
                ),
                gold,
            ),
            ["w"],
        )
        self.assertEqual(
            a.candidates(
                call(
                    "a",
                    "write",
                    {"x": {"a": 50, "passengers": ["a", "b"]}, "confirmed": 1},
                ),
                gold,
            ),
            [],
        )
        gold[0]["compare_args"] = ["x"]
        self.assertEqual(
            a.candidates(
                call("a", "write", {"x": {"a": 50, "passengers": ["a", "b"]}}), gold
            ),
            ["w"],
        )

    def test_order_independent_and_partial_arguments_not_errors(self):
        gold = [ref("one", "get", {"id": "a"}), ref("two", "get", {"id": "b"})]
        cs = [
            call(str(i), "get", {"id": x}) for i, x in enumerate(("b", "b", "z", "a"))
        ]
        msgs = [m for c in cs for m in (reply(c), result(c["id"]))]
        status, attempted, success = a.official_actions(msgs, gold)
        self.assertEqual(
            [obs[0]["kind"] for obs in status.values()],
            [
                "new_reference",
                "repeat_reference",
                "same_name_other_arguments",
                "new_reference",
            ],
        )
        self.assertEqual(success, attempted)
        self.assertEqual(success, {"one", "two"})

    def test_success_requires_verified_call_batch(self):
        gold = [ref("a", "send_certificate", {"amount": 50})]
        c1 = call("first", "send_certificate", {"amount": 50})
        c2 = call("second", "send_certificate", {"amount": 50})
        for second in (result("bad-id"), result("second", True)):
            _, attempted, success = a.official_actions(
                [reply(c1), result("first", True), reply(c2), second], gold
            )
            self.assertEqual(attempted, {"a"})
            self.assertFalse(success)
        callouts, attempted, success = a.official_actions(
            [reply(c1), result("first", True), reply(c2), result("second")], gold
        )
        self.assertEqual(callouts[2][0]["kind"], "repeat_reference")
        self.assertEqual(attempted, success)

    def test_parallel_and_unmatched_segregated(self):
        gold = [ref("a", "lookup", {}), ref("b", "book_reservation", {"x": 1})]
        obs, _, success = a.official_actions(
            [
                reply(call("x", "lookup", {}), call("y", "book_reservation", {"x": 1})),
                result("y"),
                result("x"),
            ],
            gold,
        )
        self.assertEqual(a.classify(gold, True, obs[0]), "parallel")
        self.assertEqual(success, {"a", "b"})
        self.assertEqual(a.classify(gold, False, []), "unlinked")
        self.assertEqual(a.classify(gold, True, []), "text")
        self.assertEqual(a.classify([], True, obs[0]), "no_reference")

    def test_partial_skips_unpaired_study_rejects_premature_final(self):
        with tempfile.TemporaryDirectory() as temp:
            r = Path(temp)
            plan = {"tasks": ["0", "1"], "arms": a.ARMS}
            for t in plan["tasks"]:
                for arm in a.ARMS if t == "0" else a.ARMS[:1]:
                    p = r / "trials" / ("task-" + t) / arm / "rescore.json"
                    p.parent.mkdir(parents=True)
                    p.write_text("{}")
            self.assertEqual(a.paired_tasks(r, plan, True, "manifest"), (["0"], 6))
            with self.assertRaises((ValueError, FileNotFoundError)):
                a.paired_tasks(r, plan, False, "manifest")
            (r / "finished.json").write_text(json.dumps({"actual_n": 6}))
            with self.assertRaises(ValueError):
                a.paired_tasks(r, plan, False, "manifest")

    def test_checked_input_detects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "receipt.json"
            p.write_bytes(b"{}")
            expected = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(a.checked(p, expected), ({}, expected))
            p.write_bytes(b"{ }")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                a.checked(p, expected)

    def test_task_equal_not_pooled_and_judgment_exclusions(self):
        def arm(n, d, score):
            return {
                "official_reward": score,
                "counts": {"new_reference": n, "text": max(0, d - n)},
                "by_actual_skill_exposure": {
                    e: {"decisions": d, "new_reference_per_decision": a.rate(n, d)}
                    for e in ("received", "not_received")
                },
                **{k: a.rate(n, d) for k in a.RATES},
            }

        cells = {
            "0": {"native": arm(0, 99, 0), "step_dynamic": arm(1, 1, 1)},
            "1": {"native": arm(1, 1, 1), "step_dynamic": arm(1, 1, 1)},
            "2": {"native": arm(0, 0, 1), "step_dynamic": arm(0, 0, 0)},
        }
        summary, pairs = a.summarize(cells, ["native", "step_dynamic"])
        self.assertAlmostEqual(summary["native"][a.RATES[0]]["pooled"]["rate"], 0.01)
        self.assertAlmostEqual(summary["native"][a.RATES[0]]["equal_task"]["mean"], 0.5)
        p = pairs[0]
        self.assertEqual(
            (p["official_wins"], p["official_ties"], p["official_losses"]), (1, 1, 1)
        )
        self.assertEqual(
            p["new_reference_per_decision_delta"], {"mean": 0.5, "tasks": 2}
        )
        self.assertEqual(p["official_success_rate_delta"], {"mean": 0, "tasks": 3})


class FrozenInputsTests(unittest.TestCase):
    def test_relocated_tasks_and_arbitrary_registered_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            plan = {"tau_root": "old-checkout", "tasks": ["35", "13"]}
            self.assertEqual(
                inputs.task_file(plan, folder),
                folder / "data/tau2/domains/airline/tasks.json",
            )
            self.assertEqual(inputs.registered_tasks(plan), ["35", "13"])
            for invalid in (["35", "35"], ["../../x"], [], [3]):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    inputs.registered_tasks({"tasks": invalid})

    def test_each_snapshot_keeps_its_own_imports_and_detects_tampering(self):
        filenames = {
            "scripts/tau2_policy.py": "token = 'sample'",
            "scripts/tau2_system_prompt.py": "def system_prompt_hashes(value): return value",
            "scripts/tau2_multidomain_policy.py": "from tau2_policy import token\ndef label():\n from sase.core import label\n return (token, label)",
            "sase/__init__.py": "",
            "sase/core.py": "label = 'sample'",
        }
        old_policy = sys.modules.get("tau2_policy")
        for tag in ("first", "second"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                files = {}
                for name, source in filenames.items():
                    path = root / "sources" / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(source.replace("sample", tag))
                    files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                plan = {"sources": files}
                with inputs.frozen_methods(root, plan) as (policy, system_hashes):
                    self.assertEqual(policy.label(), (tag, tag))
                    self.assertEqual(system_hashes(tag), tag)
                self.assertIs(sys.modules.get("tau2_policy"), old_policy)
                self.assertFalse(list((root / "sources").rglob("__pycache__")))
                (root / "sources/scripts/tau2_policy.py").write_text("token = 1")
                with (
                    self.assertRaisesRegex(ValueError, "changed frozen source"),
                    inputs.frozen_methods(root, plan),
                ):
                    self.fail("corrupted source must never load")


if __name__ == "__main__":
    unittest.main()
