"""Offline action alignment for the frozen 50 × 5 airline study. 仅对已复评的同题五臂做事后诊断。"""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import statistics
from tempfile import NamedTemporaryFile

from tau2_audit_inputs import frozen_methods, registered_tasks, task_file

ARMS = ("native", "task_static", "step_oneshot", "step_dynamic", "step_dynamic_evolve")
WRITES = frozenset(
    {
        "book_reservation",
        "cancel_reservation",
        "send_certificate",
        "update_reservation_flights",
        "update_reservation_baggages",
        "update_reservation_passengers",
    }
)
KINDS = (
    "new_reference",
    "repeat_reference",
    "same_name_other_arguments",
    "unlisted_tool",
    "text",
    "parallel",
    "unlinked",
    "ambiguous_reference",
    "no_reference",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, expected=None):
    raw = path.read_bytes()
    actual = digest(raw)
    require(expected is None or actual == expected, f"SHA-256 mismatch: {path}")
    return json.loads(raw), actual


def rate(numerator, denominator):
    return {
        "n": numerator,
        "d": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def candidates(call, gold):
    """Named argument subsets are honored only when the official task explicitly declares them."""
    matches = []
    for ref in gold:
        if call["name"] != ref["name"] or ref.get("requestor", "assistant") not in (
            None,
            "assistant",
        ):
            continue
        actual, expected = call["arguments"], ref["arguments"]
        keys = ref.get("compare_args")
        if keys is None:
            valid = canonical(actual) == canonical(expected)
        else:
            valid = all(
                k in actual
                and k in expected
                and canonical(actual[k]) == canonical(expected[k])
                for k in keys
            )
        if valid:
            matches.append(ref["action_id"])
    return matches


def tool_results(messages, index):
    """Use the immediately following official batch, keyed by call ID and actor."""
    calls = messages[index].get("tool_calls") or []
    ids = [c.get("id") for c in calls]
    results = {}
    for m in messages[index + 1 :]:
        if m.get("role") != "tool" or m.get("requestor") not in (None, "assistant"):
            break
        if m.get("id") in results or type(m.get("error")) is not bool:
            return {}
        results[m.get("id")] = not m["error"]
    if None in ids or len(ids) != len(set(ids)) or set(ids) != set(results):
        return {}
    return results


def official_actions(messages, gold):
    """Use chronological actual calls; reference order never constrains alternatives. 顺序只取真实轨迹。"""
    attempted, successful = set(), set()
    status = {}
    for index, message in enumerate(messages):
        if message.get("role") != "assistant" or message.get("requestor") not in (
            None,
            "assistant",
        ):
            continue
        results = tool_results(messages, index)
        observations = []
        for call in message.get("tool_calls") or []:
            require(
                call.get("requestor") in (None, "assistant"),
                "unexpected tool actor on assistant message",
            )
            hits = candidates(call, gold)
            if not gold:
                kind = "no_reference"
            elif len(hits) > 1:
                kind = "ambiguous_reference"
            elif hits:
                kind = "repeat_reference" if hits[0] in attempted else "new_reference"
                attempted.add(hits[0])
                if results.get(call["id"]) is True:
                    successful.add(hits[0])
            elif any(action["name"] == call["name"] for action in gold):
                kind = "same_name_other_arguments"
            else:
                kind = "unlisted_tool"
            observations.append(
                {
                    "tool": call["name"],
                    "arguments_sha256": digest(canonical(call["arguments"]).encode()),
                    "reference_ids": hits,
                    "kind": kind,
                    "tool_success": results.get(call["id"]),
                }
            )
        status[index] = observations
    return status, attempted, successful


def classify(gold, linked, observations):
    if not gold:
        return "no_reference"
    if not linked:
        return "unlinked"
    if len(observations) == 0:
        return "text"
    if len(observations) > 1:
        return "parallel"
    return observations[0]["kind"]


def paired_tasks(root, plan, partial, manifest_hash):
    """Only accept a whole published set of five scored arms. 缺少任一臂即暂不纳入。"""
    recognized = {
        root / "trials" / f"task-{t}" / a / "rescore.json"
        for t in plan["tasks"]
        for a in plan["arms"]
    }
    seen = set((root / "trials").glob("*/*/rescore.json"))
    require(not (seen - recognized), "unregistered cells in trials")
    tasks = [
        t
        for t in plan["tasks"]
        if all(
            root / "trials" / f"task-{t}" / a / "rescore.json" in seen
            for a in plan["arms"]
        )
    ]
    if not partial:
        require(
            (root / "finished.json").is_file(),
            "正式批次尚未完成。查看已完成的同题对照可加 --partial。",
        )
        finished, _ = checked(root / "finished.json")
        require(
            tasks == plan["tasks"]
            and seen == recognized
            and finished
            == {
                "actual_n": len(recognized),
                "domain": "airline",
                "evaluator": "EvaluationType.ALL",
                "run_manifest_sha256": manifest_hash,
            },
            "expected the complete registered study",
        )
    return tasks, len(seen)


def audit_cell(folder, plan, task, arm, gold, policy):
    score, score_hash = checked(folder / "rescore.json")
    summary, _ = checked(folder / "summary.json")
    config, _ = checked(folder / "config.json")
    sim, sim_hash = checked(folder / "simulation.json", score["trajectory_sha256"])
    receipt, receipt_hash = checked(folder / "receipt.json", score["receipt_sha256"])
    identity = {
        "domain": "airline",
        "run_id": plan["run_id"],
        "task_id": task,
        "arm": arm,
        "seed": plan["seed"],
    }
    require(
        all(
            source.get(k) == v
            for source in (score, summary, config)
            for k, v in identity.items()
        ),
        f"cell identity mismatch: {folder}",
    )
    require(
        config["task_set_sha256"] == plan["domain_inputs"]["tasks.json"],
        "different reference file",
    )
    require(config["tau2_commit"] == plan["tau_commit"], "different official benchmark")
    require(
        score
        == {
            **summary,
            "evaluator": "official EvaluationType.ALL",
            "official_rescore": score["reward"],
        },
        "official replay differs from summary",
    )
    require(
        sim["task_id"] == task
        and sim["seed"] == plan["seed"]
        and score["reward"] == sim["reward_info"]["reward"]
        and score["breakdown"] == sim["reward_info"].get("reward_breakdown"),
        "trajectory score mismatch",
    )
    credit_id = "tau-" + digest(
        canonical(
            [identity[k] for k in ("run_id", "domain", "task_id", "arm", "seed")]
        ).encode()
    )
    require(
        receipt["run_id"] == score["credit_run_id"] == credit_id
        and receipt["arm"] == arm
        and receipt["domain"] == "airline",
        "receipt identity mismatch",
    )
    metrics = policy.local_metrics(receipt, sim)
    require(
        metrics == score["local"],
        "official anchors / provider replies failed frozen replay",
    )
    status, attempted, successful = official_actions(sim["messages"], gold)
    anchors = {d["decision_id"]: d["anchor"] for d in receipt["decisions"]}
    events = []
    claimed = set()
    for m in metrics:
        linked = m["next_reply_matched"]
        index = None
        obs = []
        if linked:
            ends = policy._anchor_ends(sim["messages"], anchors[m["decision_id"]])
            require(len(ends) == 1, "frozen reply lost unique anchor")
            index = ends[0] + 1
            require(index not in claimed, "two decisions claimed the same next action")
            claimed.add(index)
            obs = status[index]
            require(
                ([o["tool"] for o in obs] or ["text"]) == m["next_action"],
                "anchor moved across actions",
            )
        events.append(
            {
                "generation": m["generation"],
                "decision_id": m["decision_id"],
                "message_index": index,
                "state_bucket": m["state_bucket"],
                "decision": m["decision"],
                "exposed": m["exposed"],
                "received_skill": m["selected_skill"] if m["exposed"] else None,
                "received_body_sha256": m["received_sha256"],
                "anchor_status": m["local_reason"],
                "kind": classify(gold, linked, obs),
                "calls": obs,
            }
        )
    counts = Counter(e["kind"] for e in events)
    evaluable = sum(
        counts[k]
        for k in (
            "new_reference",
            "repeat_reference",
            "same_name_other_arguments",
            "unlisted_tool",
            "ambiguous_reference",
        )
    )
    # All actual assistant calls contribute to coverage; decision attribution needs a separately verified anchor.
    writes = {a["action_id"] for a in gold if a["name"] in WRITES}
    by_exposure = {}
    for label, sent in (("received", True), ("not_received", False)):
        group = [e for e in events if e["exposed"] == sent]
        labels = Counter(e["kind"] for e in group)
        by_exposure[label] = {
            "decisions": len(group),
            "counts": dict(labels),
            "new_reference_per_decision": rate(labels["new_reference"], len(group))
            if gold
            else rate(0, 0),
        }
    return {
        "official_reward": score["official_rescore"],
        "decisions": len(events),
        "counts": dict(counts),
        "by_actual_skill_exposure": by_exposure,
        "new_reference_per_decision": rate(counts["new_reference"], len(events))
        if gold
        else rate(0, 0),
        "new_reference_per_linked_single_tool": rate(
            counts["new_reference"], evaluable
        ),
        "reference_write_attempts": rate(len(writes & attempted), len(writes)),
        "reference_write_successes": rate(len(writes & successful), len(writes)),
        "all_reference_ids_attempted": sorted(attempted),
        "all_reference_ids_with_success_receipt": sorted(successful),
        "reference_write_ids": sorted(writes),
        "events": events,
        "source_sha256": {
            "official_rescore": score_hash,
            "trajectory": sim_hash,
            "receipt": receipt_hash,
        },
    }


def average(values):
    known = [v for v in values if v is not None]
    return {"mean": statistics.mean(known) if known else None, "tasks": len(known)}


RATES = (
    "new_reference_per_decision",
    "new_reference_per_linked_single_tool",
    "reference_write_attempts",
    "reference_write_successes",
)


def summarize(cells, arms):
    by_arm, pairs = {}, []
    for a in arms:
        rows = [v[a] for v in cells.values()]
        counts = Counter()
        for row in rows:
            counts.update(row["counts"])
        by_arm[a] = {
            "official_success": rate(
                sum(r["official_reward"] == 1 for r in rows), len(rows)
            ),
            "decisions": sum(counts.values()),
            "counts": dict(counts),
        }
        by_arm[a]["by_actual_skill_exposure"] = {}
        for label in ("received", "not_received"):
            groups = [r["by_actual_skill_exposure"][label] for r in rows]
            groups_rates = [g["new_reference_per_decision"] for g in groups]
            by_arm[a]["by_actual_skill_exposure"][label] = {
                "decisions": sum(g["decisions"] for g in groups),
                "new_reference_per_decision": rate(
                    sum(v["n"] for v in groups_rates), sum(v["d"] for v in groups_rates)
                ),
                "equal_task": average(v["rate"] for v in groups_rates),
            }
        for k in RATES:
            by_arm[a][k] = {
                "equal_task": average(r[k]["rate"] for r in rows),
                "pooled": rate(
                    sum(r[k]["n"] for r in rows), sum(r[k]["d"] for r in rows)
                ),
            }
    for right, left in combinations(arms, 2):
        scores = [
            (v[left]["official_reward"], v[right]["official_reward"])
            for v in cells.values()
        ]
        item = {
            "left": left,
            "right": right,
            "pairs": len(scores),
            "official_wins": sum(
                left_value > right_value for left_value, right_value in scores
            ),
            "official_ties": sum(
                left_value == right_value for left_value, right_value in scores
            ),
            "official_losses": sum(
                left_value < right_value for left_value, right_value in scores
            ),
            "official_success_rate_delta": average(
                int(left_value == 1) - int(right_value == 1)
                for left_value, right_value in scores
            ),
        }
        for k in RATES:
            matched = [
                (v[left][k]["rate"], v[right][k]["rate"]) for v in cells.values()
            ]
            item[k + "_delta"] = average(
                left_value - right_value
                for left_value, right_value in matched
                if left_value is not None and right_value is not None
            )
        pairs.append(item)
    return by_arm, pairs


def run(root, partial=False, tau_root=None):
    plan, manifest_hash = checked(root / "run.json")
    registered_tasks(plan)
    require(
        tuple(plan["arms"]) == ARMS and plan["domain"] == "airline",
        "unexpected study registration",
    )
    tasks, published = paired_tasks(root, plan, partial, manifest_hash)
    tasks_path = task_file(plan, tau_root)
    frozen_tasks, refs_hash = checked(tasks_path, plan["domain_inputs"]["tasks.json"])
    task_map = {t["id"]: t for t in frozen_tasks}
    with frozen_methods(root, plan) as (policy, _):
        cells = {}
        for t in tasks:
            gold = task_map[t]["evaluation_criteria"]["actions"] or []
            require(
                len({x["action_id"] for x in gold}) == len(gold),
                "duplicate reference ID",
            )
            cells[t] = {
                a: audit_cell(
                    root / "trials" / f"task-{t}" / a, plan, t, a, gold, policy
                )
                for a in ARMS
            }
    arm_summary, pairs = summarize(cells, ARMS)
    return {
        "run_id": plan["run_id"],
        "mode": "partial" if partial else "final",
        "manifest_sha256": manifest_hash,
        "tasks_sha256": refs_hash,
        "evaluator": "official EvaluationType.ALL",
        "published_cells_at_scan": published,
        "paired_tasks": tasks,
        "paired_cells": len(tasks) * len(ARMS),
        "arms": arm_summary,
        "pairs": pairs,
        "by_task": cells,
    }


def percentage(value):
    return "—" if value is None else f"{value:.1%}"


def markdown(report):
    lines = [
        "# 航空五臂的下一步动作与终局",
        "",
        f"本次纳入 {len(report['paired_tasks'])} 道完整配对题、{report['paired_cells']} 场。"
        f"扫描时有 {report['published_cells_at_scan']} 场官方复评落盘。",
        "",
        "逐轮按已验证的出站请求与官方下一条客服消息配对。首次命中表示该次单工具调用完整匹配本题一个尚未调用过的参考动作，"
        "匹配不约束参考列表的顺序。分母为有参考动作题目的全部决策。等权值先逐题求比例再平均。",
        "",
        "参考表未穷尽合理的核验、澄清或替代方案。首次命中率只度量参考动作进展，"
        "无法直接推断每轮正确率。工具返回成功、首次选择参考动作、写操作实际成功与官方终局分别统计。",
        "",
        "| 臂 | 官方满分 | 全部决策 | 首次命中 / 有参考题的决策 | 按题等权 | 参考写成功 / 参考写 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, s in report["arms"].items():
        f, n, w = (
            s["official_success"],
            s[RATES[0]],
            s["reference_write_successes"]["pooled"],
        )
        lines.append(
            f"| {arm} | {f['n']}/{f['d']} | {s['decisions']} | {n['pooled']['n']}/{n['pooled']['d']} | "
            f"{percentage(n['equal_task']['mean'])} | {w['n']}/{w['d']} |"
        )
    lines += [
        "",
        "## 配对差值",
        "",
        "差值为左臂减右臂。参考进展只使用双方均有分母的题目。",
        "",
        "| 左臂 | 右臂 | 终局胜 / 平 / 负 | 成功率差 | 首次命中率差（等权） | 可比较题数 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for p in report["pairs"]:
        local = p[RATES[0] + "_delta"]
        lines.append(
            f"| {p['left']} | {p['right']} | {p['official_wins']}/{p['official_ties']}/{p['official_losses']} | "
            f"{percentage(p['official_success_rate_delta']['mean'])} | {percentage(local['mean'])} | {local['tasks']} |"
        )
    lines += [
        "",
        "## 按实际技能投递分层",
        "",
        "只统计有参考动作的题目。各组包含不同状态，组间差异仅作描述。",
        "",
        "| 臂 | 实收后首次命中 / 决策 | 无投递首次命中 / 决策 |",
        "|---|---:|---:|",
    ]
    for arm, s in report["arms"].items():
        groups = s["by_actual_skill_exposure"]
        values = [
            groups[k]["new_reference_per_decision"]
            for k in ("received", "not_received")
        ]
        lines.append(
            "| " + arm + " | " + " | ".join(f"{v['n']}/{v['d']}" for v in values) + " |"
        )
    lines += [
        "",
        "## 逐题结果",
        "",
        "格中依次为官方终局、首次参考命中 / 有参考题决策、实际成功的参考写 / 参考写。",
        "",
        "| 题号 | " + " | ".join(ARMS) + " |",
        "|---|" + "---:|" * len(ARMS),
    ]
    for t, cells in report["by_task"].items():
        row = []
        for a in ARMS:
            r = cells[a]
            n, w = r[RATES[0]], r["reference_write_successes"]
            row.append(
                f"{r['official_reward']:g} · {n['n']}/{n['d']} · {w['n']}/{w['d']}"
            )
        lines.append("| " + t + " | " + " | ".join(row) + " |")
    lines += [
        "",
        "同名参数不同仅表示与参考不匹配；读取其他订单、查询航班等可能合理。重复命中、并行批、文本、"
        "未列工具、无参考题与未能唯一对齐的轮次单列于 JSON；并行调用仍可贡献整场参考写覆盖。"
        "写成功要求实际工具回执无错。0/0 表示不适用。",
        "",
    ]
    return "\n".join(lines)


def publish(path, content):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        f.write(content)
        temp = Path(f.name)
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument(
        "--tau-root",
        type=Path,
        help="relocated benchmark checkout with the registered task digest",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--partial",
        action="store_true",
        help="include only tasks with all five completed arms",
    )
    args = p.parse_args()
    try:
        root, out = args.run.resolve(), args.output_dir.resolve()
        require(
            root != out and root not in out.parents,
            "report output must be outside official study",
        )
        result = run(root, args.partial, args.tau_root)
    except (OSError, ValueError) as e:
        p.exit(2, f"{e}\n")
    base = "action-audit-" + result["mode"]
    publish(
        out / (base + ".json"),
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    publish(out / (base + ".md"), markdown(result))
    print(
        f"{result['paired_cells']} paired cells, {len(result['paired_tasks'])} tasks: {out / (base + '.md')}"
    )


if __name__ == "__main__":
    main()
