"""离线比较同域同题的五种技能策略。 / Compare five paired strategies on verified domain trials."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import tempfile

from tau2_multidomain_policy import ARMS, DOMAINS, apply_official_credit, history_snapshot, local_metrics
from tau2_multidomain_trial import (
    COMMIT,
    EVALUATOR,
    HERMES_COMMIT,
    HOST,
    MODEL_USER,
    PROTOCOL,
    credit_id,
)
from tau2_system_prompt import system_prompt_hashes


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def rate(values):
    known = [value for value in values if value is not None]
    require(all(type(value) is bool for value in known), "expected true, false or unknown")
    return {
        "numerator": sum(known),
        "denominator": len(known),
        "unknown": len(values) - len(known),
        "rate": sum(known) / len(known) if known else None,
    }


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def checked(path, expected_hash):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected_hash, f"SHA-256 mismatch: {path}")
    return json.loads(data)


def read_cell(folder, plan, task, arm, manifest_hash, credit_db):
    def check(condition, message):
        require(condition, f"{task}/{arm}: {message}")

    config, summary, official = (
        read(folder / name) for name in ("config.json", "summary.json", "rescore.json")
    )
    identity = {"domain": plan["domain"], "task_id": task, "arm": arm, "run_id": plan["run_id"]}
    for entry in (config, summary, official):
        check(all(entry.get(k) == v for k, v in identity.items()), "cell identity mismatch")
    check(
        official
        == {**summary, "official_rescore": official["official_rescore"], "evaluator": EVALUATOR},
        "official rescore differs from summary",
    )
    check(
        config["protocol"] == PROTOCOL
        and config["host"] == HOST
        and config["user_implementation"] == MODEL_USER
        and config["tau2_commit"] == plan["tau_commit"] == COMMIT
        and config["evaluator"] == EVALUATOR,
        "host, evaluator or upstream mismatch",
    )
    check(
        config["agent_model"]["model"] == plan["agent"]["alias"]
        and config["user_model"]["model"] == plan["user"]["alias"],
        "model identity mismatch",
    )
    check(
        type(config["seed"]) is int and config["seed"] == plan["seed"] == official["seed"],
        "seed mismatch",
    )
    check(
        all(config[k] == official[k] for k in ("agent_model", "user_model")),
        "rescore endpoint/model mismatch",
    )
    for name in ("max_steps", "max_errors", "max_tokens", "temperature"):
        check(config[name] == plan[name], f"changed generation budget or temperature: {name}")
    sim = checked(folder / "simulation.json", official["trajectory_sha256"])
    receipt = checked(folder / "receipt.json", official["receipt_sha256"])
    check(
        receipt["domain"] == plan["domain"]
        and receipt["arm"] == arm
        and receipt["run_id"] == official["credit_run_id"] == credit_id(config),
        "receipt identity mismatch",
    )
    check(
        sim["task_id"] == task and sim["seed"] == plan["seed"],
        "official trajectory task or seed mismatch",
    )
    score = official["official_rescore"]
    grades = [score, official["reward"], summary["reward"], sim["reward_info"]["reward"]]
    check(all(number(v) and 0 <= v <= 1 and v == score for v in grades), "official reward mismatch")
    check(
        official["breakdown"] == sim["reward_info"].get("reward_breakdown") == summary["breakdown"],
        "official reward breakdown mismatch",
    )
    check(
        official["trajectory_sha256"] == summary["trajectory_sha256"]
        and official["receipt_sha256"] == summary["receipt_sha256"],
        "summary hashes mismatch",
    )
    runtime = read(folder / "host-runtime.json")
    check(
        runtime == receipt["host_runtime"]
        and runtime["commit"] == plan["hermes_commit"] == HERMES_COMMIT
        and runtime["version"] == HOST.removeprefix("hermes-")
        and runtime["cuda_visible_devices"] == "",
        "Hermes runtime does not match the registered host",
    )
    check(
        config["task_set_sha256"] == plan["domain_inputs"]["tasks.json"],
        "official task inventory changed",
    )
    metrics = local_metrics(receipt, sim)
    check(
        isinstance(metrics, list) and metrics == summary["local"] == official["local"],
        "official/local measurements disagree with replay",
    )
    ids = [row["decision_id"] for row in metrics]
    check(len(ids) == len(set(ids)), "duplicate decision id")
    root = folder.parents[2]
    deployment = read(folder / "deployment.json")
    check(
        all(deployment[k] == value for k, value in identity.items())
        and deployment["run_manifest_sha256"] == manifest_hash,
        "deployment registration mismatch",
    )
    for role in ("agent", "user"):
        proof = deployment["providers"][role]
        path = (root / proof["ready"]).resolve()
        check(path.is_relative_to(root / "services"), "unexpected archived provider location")
        ready = checked(path, proof["sha256"])
        check(
            ready["endpoint"] == config[role + "_model"]["endpoint"]
            and ready["model"] == plan[role]["alias"]
            and ready["model_sha256"] == plan[role]["sha256"]
            and ready["binary_sha256"] == plan["server_sha256"]
            and ready["gpu"] == proof["gpu"]
            and len(ready["gpu"]) == 1
            and ready["gpu"][0][0] == plan[role]["gpu_index"]
            and ready["context_per_slot"] == plan["ctx_size"]
            and ready["slots"] == 1
            and proof["layers"] == ready["offloaded_layers"] == ready["total_layers"]
            and proof["layers"] > 0,
            f"{role} provider identity mismatch",
        )
    first_prompt = None
    for request in receipt["requests"]:
        check(request.get("agent_channel") is True, "unexpected non-agent request in agent relay")
        if request["unique_leading_system"]:
            pair = system_prompt_hashes(request["native_system"])
            check(
                pair["raw_sha256"] == request["original_system_sha256"]
                and pair["normalized_sha256"] == request["normalized_system_sha256"],
                "original prompt fingerprint mismatch",
            )
            sent = system_prompt_hashes(request["outbound_system"])
            check(
                sent["raw_sha256"] == request["sent_system_sha256"]
                and sent["normalized_sha256"] == request["normalized_sent_system_sha256"],
                "sent prompt fingerprint mismatch",
            )
            if first_prompt is None and request.get("status") == 200:
                first_prompt = {**pair, "call": request["call"], "generation": request["generation"]}
    cell = {
        "task_id": task,
        "arm": arm,
        "official_rescore": score,
        "breakdown": official["breakdown"],
        "termination_reason": sim["termination_reason"],
        "decisions": metrics,
        "trajectory_sha256": official["trajectory_sha256"],
        "receipt_sha256": official["receipt_sha256"],
        "tool_counts": summary["tool_counts"],
        "infrastructure": summary["infrastructure"],
        "first_agent_system": first_prompt,
        "host_runtime": runtime,
        "source": folder.relative_to(root).as_posix(),
    }
    if arm == "step_dynamic_evolve":
        before, after = (read(folder / name) for name in ("credit-before.json", "credit-after.json"))
        check(
            before == history_snapshot(credit_db, plan["domain"]),
            "knowledge snapshot before trial does not replay",
        )
        update = apply_official_credit(credit_db, official, folder)
        recorded = after["update"]
        check(
            all(update[k] == recorded[k] for k in ("task_id", "domain", "events", "revision"))
            and after["snapshot"] == history_snapshot(credit_db, plan["domain"]),
            "credit update does not replay",
        )
        cell["credit"] = {
            "before_revision": before["revision"],
            "after_revision": update["revision"],
            "events": update["events"],
            "scores_after": after["snapshot"]["scores"],
        }
    return cell


def arm_metrics(cells):
    decisions = [decision for cell in cells for decision in cell["decisions"]]
    eligible = [d for d in decisions if d["opportunity"]]
    injected = [d for d in eligible if d["decision"] == "inject"]
    exposed = [d for d in decisions if d["exposed"]]
    checks = [d["tool_success"] for d in decisions]
    local = [d["local_credit"] for d in exposed]
    measured = [v for v in local if v is not None]
    require(all(number(v) for v in measured), "invalid local credit")
    scores = [c["official_rescore"] for c in cells]
    credited = [d for d in decisions if d["credit_eligible"]]
    updates = [c["credit"] for c in cells if "credit" in c]
    opportunity_outcomes = Counter(d["local_reason"] for d in eligible)
    gates = Counter((d["state"], d["decision"]) for d in eligible)
    local_by_official = {}
    for label, value in (("full_credit", True), ("below_full_credit", False)):
        local_by_official[label] = rate(
            [
                d["tool_success"]
                for c in cells
                if (c["official_rescore"] == 1) == value
                for d in c["decisions"]
            ]
        )
    policy_changes = (
        rate([d["reason"] == "prior_official_credit" for d in eligible]) if updates else None
    )
    return {
        "tasks": len(cells),
        "official_success": rate([score == 1 for score in scores]),
        "mean_official_reward": sum(scores) / len(scores),
        "opportunities": rate([d["opportunity"] for d in decisions]),
        "injection_given_opportunity": rate([d["decision"] == "inject" for d in eligible]),
        "delivery_given_injection": rate([d["exposed"] for d in injected]),
        "next_tool_success": rate(checks),
        "next_tool_success_given_exposure": rate([d["tool_success"] for d in exposed]),
        "gate_reasons": dict(Counter(d["reason"] for d in decisions)),
        "skip_given_opportunity": rate([d["decision"] == "skip" for d in eligible]),
        "credit_eligible": rate([d["credit_eligible"] for d in decisions]),
        "exposure_with_matched_followup": rate([d["next_reply_matched"] for d in exposed]),
        "local_credit_evaluable": rate([d["local_credit"] is not None for d in credited]),
        "next_tool_success_by_official_outcome": local_by_official,
        "next_outcome_reasons": dict(opportunity_outcomes),
        "gate_by_state": {s: {"inject": gates[s, "inject"], "skip": gates[s, "skip"]} for s, _ in gates},
        "changes_due_to_prior_credit": policy_changes,
        "evolution_updates": updates,
        "local_credit_given_exposure": {
            "mean": sum(measured) / len(measured) if measured else None,
            "denominator": len(measured),
            "unknown": len(local) - len(measured),
        },
    }


def prompt_comparisons(matrix, arms):
    results = {}
    for arm in arms:
        if arm == "native":
            continue
        by_task = {}
        for task, cells in matrix.items():
            baseline = cells.get("native", {}).get("first_agent_system")
            candidate = cells[arm]["first_agent_system"]
            if not baseline or not candidate:
                status = "unavailable"
            elif baseline["raw_sha256"] == candidate["raw_sha256"]:
                status = "raw_match"
            elif baseline["normalized_sha256"] == candidate["normalized_sha256"]:
                status = "private_home_only"
            else:
                status = "different_after_normalization"
            by_task[task] = status
        counts = Counter(by_task.values())
        results[arm] = {
            "by_task": by_task,
            "counts": {
                k: counts[k]
                for k in (
                    "raw_match",
                    "private_home_only",
                    "different_after_normalization",
                    "unavailable",
                )
            },
            "comparable": len(by_task) - counts["unavailable"],
        }
    return results


def compare(root):
    root = Path(root).resolve()
    plan = read(root / "run.json")
    manifest_hash = hashlib.sha256((root / "run.json").read_bytes()).hexdigest()
    tasks, arms = plan["tasks"], plan["arms"]
    require(
        type(plan["seed"]) is int and isinstance(plan["run_id"], str) and plan["run_id"],
        "missing run identity",
    )
    require(
        isinstance(tasks, list)
        and tasks
        and all(isinstance(t, str) and t and "/" not in t for t in tasks)
        and len(set(tasks)) == len(tasks),
        "invalid or duplicate registered task IDs",
    )
    require(plan["domain"] in DOMAINS, "unregistered domain")
    require(
        isinstance(arms, list) and arms and len(arms) == len(set(arms)) and set(arms) <= set(ARMS),
        "unregistered or duplicate arms",
    )
    expected = {(task, arm) for task in tasks for arm in arms}
    found = set()
    for directory in (root / "trials").glob("*/*"):
        if directory.is_dir():
            require(directory.parent.name.startswith("task-"), f"invalid trial path: {directory}")
            found.add((directory.parent.name[5:], directory.name))
    require(
        expected == found,
        f"incomplete or unexpected trial matrix: missing={sorted(expected - found)}, extra={sorted(found - expected)}",
    )
    matrix = {}
    # 在临时账本重放历史版本；运行归档只读。 / Replay credit history in an isolated scratch database.
    with tempfile.TemporaryDirectory() as temp:
        for task in tasks:
            matrix[task] = {}
            for arm in arms:
                folder = root / "trials" / ("task-" + task) / arm
                matrix[task][arm] = read_cell(
                    folder, plan, task, arm, manifest_hash, Path(temp) / "replay.sqlite3"
                )
    paired = {}
    for left, right in combinations([a for a in reversed(ARMS) if a in arms], 2):
        outcomes = {}
        for task, trials in matrix.items():
            delta = trials[left]["official_rescore"] - trials[right]["official_rescore"]
            outcomes[task] = "win" if delta > 0 else "loss" if delta < 0 else "tie"
        counts = Counter(outcomes.values())
        paired[f"{left}_vs_{right}"] = {
            "left": left,
            "right": right,
            "denominator": len(tasks),
            "wins": counts["win"],
            "ties": counts["tie"],
            "losses": counts["loss"],
            "by_task": outcomes,
        }
    return {
        "schema_version": 1,
        "domain": plan["domain"],
        "run_id": plan["run_id"],
        "seed": plan["seed"],
        "agent_model": plan["agent"]["alias"],
        "user_model": plan["user"]["alias"],
        "official_rescore_count": len(expected),
        "tasks": matrix,
        "registered_arms": arms,
        "unregistered_arms": [a for a in ARMS if a not in arms],
        "run_manifest_sha256": manifest_hash,
        "first_agent_system_vs_native": prompt_comparisons(matrix, arms),
        "arms": {arm: arm_metrics([row[arm] for row in matrix.values()]) for arm in arms},
        "paired": paired,
    }


def markdown(report):
    lines = [
        f"# τ² {report['domain']} 同题策略对照",
        "",
        f"客服模型为 `{report['agent_model']}`，模拟顾客为 `{report['user_model']}`。"
        f"种子为 {report['seed']}，共 {len(report['tasks'])} 题、{len(report['registered_arms'])} 臂、"
        f"{report['official_rescore_count']} 次官方复评分。",
        "",
        "| 策略 | 官方满分 / 任务 | 官方平均得分 | 注入 / 机会 | 实收 / 注入 | 下一次工具成功 / 可判 | 工具结果未知 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def fraction(stat):
        return f"{stat['numerator']}/{stat['denominator']}" if stat["denominator"] else "0/0（无可判项）"

    for arm, row in report["arms"].items():
        lines.append(
            f"| {arm} | {fraction(row['official_success'])} | {row['mean_official_reward']:.3f} | "
            f"{fraction(row['injection_given_opportunity'])} | {fraction(row['delivery_given_injection'])} | "
            f"{fraction(row['next_tool_success'])} | {row['next_tool_success']['unknown']} |"
        )
    lines.extend(
        [
            "",
            "## 按同题官方得分配对",
            "",
            "| 左侧策略 | 对照 | 胜 | 平 | 负 | 配对数 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for pair in report["paired"].values():
        lines.append(
            f"| {pair['left']} | {pair['right']} | {pair['wins']} | {pair['ties']} | "
            f"{pair['losses']} | {pair['denominator']} |"
        )
    if report["first_agent_system_vs_native"]:
        lines.extend(
            [
                "",
                "## 相对 Native 的原生系统提示",
                "",
                "每场取第一个含唯一前置系统提示且返回 HTTP 200 的客服请求。规范化仅替换 Hermes 声明的私有主目录。",
                "",
                "| 对照 | 原文一致 | 仅私有目录不同 | 规范化后仍不同 | 缺证 | 可比 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, match in report["first_agent_system_vs_native"].items():
            counts = match["counts"]
            lines.append(
                f"| {arm} | {counts['raw_match']} | {counts['private_home_only']} | "
                f"{counts['different_after_normalization']} | {counts['unavailable']} | {match['comparable']} |"
            )
    lines.extend(
        [
            "",
            "## 门控和信用",
            "",
            "| 策略 | 暂缓 / 机会 | 可归因 / 决策 | 实收后下一步工具成功 / 可判 | 实收后工具结果未知 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, row in report["arms"].items():
        local = row["next_tool_success_given_exposure"]
        lines.append(
            f"| {name} | {fraction(row['skip_given_opportunity'])} | {fraction(row['credit_eligible'])} | "
            f"{fraction(local)} | {local['unknown']} |"
        )
    evolution = report["arms"].get("step_dynamic_evolve")
    if evolution:
        updates = evolution["evolution_updates"]
        lines.extend(
            [
                "",
                f"历史信用改变规则默认选择的次数为 {fraction(evolution['changes_due_to_prior_credit'])}。"
                f"按登记任务顺序重放了 {len(updates)} 次信用更新，最终版本为 {updates[-1]['after_revision']}。",
            ]
        )
    lines.extend(
        [
            "",
            "逐题得分、暂缓原因、局部结果未知的原因和各版本累计信用见 [结构化报告](compare-report.json)。",
        ]
    )
    return "\n".join(lines) + "\n"


def write_reports(root):
    root = Path(root).resolve()
    result = compare(root)
    outputs = {
        "compare-report.json": json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "compare-report.md": markdown(result),
    }
    lock = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=root) as staging:
            for name, content in outputs.items():
                (Path(staging) / name).write_text(content, encoding="utf-8")
            for name in outputs:
                (Path(staging) / name).replace(root / name)
    finally:
        os.close(lock)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    try:
        write_reports(args.run_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Cannot verify trial archive: {error}\n")
