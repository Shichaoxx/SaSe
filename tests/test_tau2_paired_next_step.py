"""Regression for cross-arm context identity and reference progress (CPU only)."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tau2_paired_next_step as p  # noqa: E402


def example(cid="t1"):
    return [
        dict(role="user", content="Please keep the booking.", tool_calls=None),
        dict(
            role="assistant",
            content="I will look it up.",
            tool_calls=[
                dict(
                    requestor="assistant",
                    name="lookup",
                    id=cid,
                    arguments={"id": "OLD"},
                )
            ],
        ),
        dict(
            role="tool",
            id=cid,
            content='{"active": true}',
            error=False,
            requestor="assistant",
        ),
        dict(role="assistant", content="The booking is active.", tool_calls=None),
    ]


def choice(prefix="same", system="s", schema="toolset", new=(), wire="wire", body=None):
    return dict(
        prefix=prefix,
        system=system,
        tools=schema,
        wire=wire,
        raw_system="raw",
        body=body,
        label=dict(kind="new_reference" if new else "text_unknown", new=list(new)),
        action_sha256="text" if not new else "lookup",
    )


def cell(rows):
    return dict(
        indexed=rows,
        decisions=len(rows),
        rejected={},
        dialogue=p.canonical_messages(example()),
        outcome=1,
        receipt="r",
        trajectory="t",
    )


class PrefixContract(unittest.TestCase):
    def test_structural_ids_only_rename_and_runtime_metadata_excluded(self):
        a = example("x")
        b = example("y")
        b[0]["timestamp"] = "different"
        b[1]["usage"] = {"tokens": 20}
        self.assertEqual(p.canonical_messages(a), p.canonical_messages(b))
        b[1]["tool_calls"][0]["arguments"]["id"] = "x"
        self.assertNotEqual(p.canonical_messages(a), p.canonical_messages(b))

    def test_full_turn_and_tool_result_are_evidence(self):
        a = p.canonical_messages(example())
        for i, k, v in [
            (0, "content", "Cancel it."),
            (1, "content", "I already cancelled."),
            (2, "content", '{"active":false}'),
            (2, "error", True),
        ]:
            with self.subTest(index=i, field=k):
                raw = example()
                raw[i][k] = v
                d = p.first_divergence(a, p.canonical_messages(raw))
                self.assertEqual(d["message_index"], i)

    def test_bad_tool_links_duplicate_ids_and_wrong_requestors_rejected(self):
        for transform in (
            lambda x: x[2].update(id="bad"),
            lambda x: x[2].update(requestor="user"),
            lambda x: x.append(deepcopy(x[1])),
            lambda x: x.append(deepcopy(x[2])),
        ):
            rows = example()
            transform(rows)
            with self.assertRaises(ValueError):
                p.canonical_messages(rows)
        raw = example()
        raw[1]["tool_calls"].append(
            dict(raw[1]["tool_calls"][0], name="another", id="t2")
        )
        raw.insert(3, dict(raw[2], id="t2"))
        left = p.canonical_messages(raw)
        raw[2]["id"], raw[3]["id"] = raw[3]["id"], raw[2]["id"]
        self.assertNotEqual(left, p.canonical_messages(raw))

    def test_strict_attribution_not_based_on_bare_step_number(self):
        left = cell(
            {
                1: choice(new=["x"]),
                3: choice(prefix="later"),
                5: choice(system="s2"),
                7: choice(),
            }
        )
        right = cell({1: choice(), 3: choice(), 5: choice(), 8: choice()})
        left["decisions"] += 1
        left["rejected"] = {"missing_official_reply": 1}
        result = p.compare(left, right)
        self.assertEqual([r["message_index"] for r in result["shared"]], [1])
        self.assertEqual(result["shared"][0]["reference_direction"], "left_only_new")
        self.assertEqual(
            result["matched_index_but_different_context"],
            {
                "different_official_dialogue": 1,
                "different_preintervention_system_or_tool_schema": 1,
            },
        )
        self.assertEqual(
            (result["indexed_only_left"], result["indexed_only_right"]), (1, 1)
        )
        self.assertEqual(
            result["attribution_rejected_left"], {"missing_official_reply": 1}
        )
        self.assertFalse(p.compare(cell({1: choice(schema="other")}), right)["shared"])

    def test_separate_exact_wire_and_different_delivery(self):
        a, b = (
            cell({1: choice(wire="a", new=["a"], body="abc")}),
            cell({1: choice(wire="b", new=["a"], body=None)}),
        )
        row = p.compare(a, b)["shared"][0]
        self.assertFalse(row["same_wire_history_hash"])
        self.assertFalse(row["same_delivered_body"])
        self.assertTrue(row["same_next_action"])
        self.assertEqual(row["reference_direction"], "both_new")

    def test_strict_counts_exclude_equal_body_or_different_wire(self):
        left = cell(
            {1: choice(body="edited", new=["x"]), 2: choice(), 3: choice(wire="x")}
        )
        right = cell({1: choice(), 2: choice(), 3: choice(body="edited")})
        left["indexed"][1]["action"] = {"tools_sha256": "a", "tool_count": 1}
        right["indexed"][1]["action"] = {"tools_sha256": "b", "tool_count": 0}
        strict = p.strict_matches({"tasks": {"8": p.compare(left, right)}})
        self.assertEqual(strict["tasks"], ["8"])
        self.assertEqual(strict["decisions"], 1)
        self.assertEqual(strict["left_only_new"], 1)
        self.assertEqual(strict["only_one_uses_tools"], 1)
        self.assertEqual(strict["different_tool_or_args"], 1)

    def test_public_action_fingerprint_omits_dialogue_and_arguments(self):
        first = example()[1]
        changed = deepcopy(first)
        changed["tool_calls"][0]["arguments"]["id"] = "CHANGED"
        public = p.describe(first)
        self.assertNotIn("text", public)
        self.assertNotIn("tools", public)
        self.assertNotIn("OLD", repr(public))
        self.assertNotIn(first["content"], repr(public))
        self.assertNotEqual(public["tools_sha256"], p.describe(changed)["tools_sha256"])

    def test_new_and_repeated_reference_and_alternatives(self):
        m = example()[1]
        refs = [
            dict(
                action_id="r",
                name="lookup",
                arguments={"id": "OLD", "unused": 1},
                compare_args=["id"],
            )
        ]
        self.assertEqual(p.classify(m, refs, set())["new"], ["r"])
        self.assertEqual(p.classify(m, refs, {"r"})["kind"], "previous_reference")
        self.assertEqual(p.classify(m, [], set())["kind"], "no_reference_list")
        m["tool_calls"][0]["arguments"] = {"id": "OTHER"}
        self.assertEqual(p.classify(m, refs, set())["kind"], "unlisted_tool_unknown")
        self.assertEqual(p.classify(example()[3], refs, set())["kind"], "text_unknown")

    def test_first_divergence_in_user_or_after_end(self):
        a = example()
        b = example("different-id")
        b[0]["content"] = "Actually change my ticket."
        self.assertEqual(
            p.first_divergence(p.canonical_messages(a), p.canonical_messages(b))[
                "left"
            ]["role"],
            "user",
        )
        d = p.first_divergence(p.canonical_messages(a), p.canonical_messages(a[:-1]))
        self.assertIsNone(d["right"])
        self.assertEqual(d["message_index"], 3)

    def test_reject_changed_archived_data(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "sim.json"
            f.write_bytes(b'{"a":1}')
            digest = p.sha(f.read_bytes())
            self.assertEqual(p.checked(f, digest), {"a": 1})
            f.write_bytes(b'{"a":2}')
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                p.checked(f, digest)


if __name__ == "__main__":
    unittest.main()
