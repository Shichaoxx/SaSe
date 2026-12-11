"""同题同上下文的下一步；只读实验。 / Post-run matched-prefix analysis, without model calls."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from tau2_audit_inputs import frozen_methods, registered_tasks, task_file

PAIRS = (
    ("step_dynamic", "native"),
    ("step_dynamic", "task_static"),
    ("step_dynamic", "step_oneshot"),
    ("step_dynamic_evolve", "step_dynamic"),
)
INFRA_FIELDS = {"timestamp", "turn_idx", "usage", "raw_data", "cost"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha(b):
    return hashlib.sha256(b).hexdigest()


def checked(path, expected=None):
    data = path.read_bytes()
    require(expected is None or sha(data) == expected, f"digest mismatch: {path}")
    return json.loads(data)


def canonical_messages(messages):
    """Keep all official dialogue and tool returns; rename only typed call IDs and references."""
    ids, returned, result = {}, set(), []
    for message in messages:
        m = {k: v for k, v in message.items() if k not in INFRA_FIELDS}
        calls = m.get("tool_calls")
        if calls:
            out = []
            for call in calls:
                cid = call["id"]
                require(
                    isinstance(cid, str) and cid and cid not in ids,
                    "missing/duplicate call id",
                )
                ids[cid] = (len(ids), call.get("requestor", m["role"]))
                out.append({**call, "id": ids[cid][0]})
            m["tool_calls"] = out
        if m["role"] == "tool":
            cid = m["id"]
            require(
                cid in ids
                and cid not in returned
                and m.get("requestor") == ids[cid][1],
                "unbound, repeated or wrong-role tool result",
            )
            returned.add(cid)
            m["id"] = ids[cid][0]
        result.append(m)
    return result


def fingerprint(message):
    return sha(encode(message).encode())


def reference_match(call, reference):
    """Pinned v0.1.3 Action.compare_with_tool_call semantics, additionally scoped to assistant."""
    if call["name"] != reference["name"]:
        return False
    keys = reference.get("compare_args")
    if keys is None:
        keys = call["arguments"].keys()
    return {k: v for k, v in call["arguments"].items() if k in keys} == {
        k: v for k, v in reference["arguments"].items() if k in keys
    }


def classify(message, references, seen):
    hits = set()
    calls = message.get("tool_calls") or []
    for c in calls:
        if c.get("requestor", "assistant") == "assistant":
            hits.update(r["action_id"] for r in references if reference_match(c, r))
    new = hits - seen
    if new:
        kind = "new_reference"
    elif hits:
        kind = "previous_reference"
    elif not references:
        kind = "no_reference_list"
    elif calls:
        kind = "unlisted_tool_unknown"
    else:
        kind = "text_unknown"
    return dict(kind=kind, new=sorted(new), matched=sorted(hits))


def describe(m):
    calls = m.get("tool_calls") or []
    return dict(
        role=m["role"],
        tool_count=len(calls),
        tools_sha256=fingerprint(
            [dict(name=c["name"], arguments=c["arguments"]) for c in calls]
        ),
        text_sha256=sha((m.get("content") or "").encode()),
        message_sha256=fingerprint(m),
    )


def meaningful(message):
    """Equality here includes tool arguments and all simultaneous dialogue, even for a tool call."""
    return {k: v for k, v in message.items() if k != "tool_calls"} | {
        "tool_calls": [
            {k: v for k, v in c.items() if k != "id"}
            for c in (message.get("tool_calls") or [])
        ]
    }


def indexed_cell(root, plan, task, arm, refs, policy, system_hashes):
    folder = root / "trials" / ("task-" + task) / arm
    res = checked(folder / "rescore.json")
    summary = checked(folder / "summary.json")
    sim = checked(folder / "simulation.json", res["trajectory_sha256"])
    rec = checked(folder / "receipt.json", res["receipt_sha256"])
    identity = dict(
        task_id=task,
        domain=plan["domain"],
        arm=arm,
        run_id=plan["run_id"],
        seed=plan["seed"],
    )
    require(
        all(res[k] == v for k, v in identity.items())
        and sim["task_id"] == task
        and sim["seed"] == plan["seed"]
        and rec["run_id"] == res["credit_run_id"]
        and rec["arm"] == arm
        and rec["domain"] == plan["domain"],
        f"crossed archives in {folder}",
    )
    require(
        res["evaluator"] == "official EvaluationType.ALL"
        and res
        == {
            **summary,
            "official_rescore": res["official_rescore"],
            "evaluator": res["evaluator"],
        }
        and res["official_rescore"]
        == sim["reward_info"]["reward"]
        == summary["reward"],
        f"official rescore/summary mismatch: {folder}",
    )
    reported = [r["action"] for r in (sim["reward_info"].get("action_checks") or [])]

    def project(x):
        return (
            x["action_id"],
            x["name"],
            x["arguments"],
            x.get("compare_args"),
            x.get("requestor", "assistant"),
        )

    # 官方提前终止直接给零分，不生成 action_checks。 / Early termination omits official action checks.
    early = sim["termination_reason"] in {"max_steps", "too_many_errors"}
    if early:
        require(
            not reported and res["official_rescore"] == 0,
            f"unexpected early termination reward: {folder}",
        )
    else:
        require(
            [project(x) for x in reported] == [project(x) for x in refs],
            f"gold actions differ: {folder}",
        )
    refs = [r for r in refs if r.get("requestor", "assistant") == "assistant"]
    rows = policy.local_metrics(rec, sim)
    require(rows == res["local"], f"could not reproduce action attribution: {folder}")
    messages = sim["messages"]
    normalized = canonical_messages(messages)
    prefix = []
    rolling = hashlib.sha256()
    for m in normalized:
        rolling.update(bytes.fromhex(fingerprint(m)))
        prefix.append(rolling.hexdigest())
    seen = set()
    labels = {}
    for i, m in enumerate(normalized):
        if m["role"] == "assistant":
            labels[i] = classify(m, refs, seen)
            seen.update(labels[i]["matched"])
    requests = defaultdict(list)
    for req in rec["requests"]:
        requests[req["decision_id"]].append(req)
    decisions = {e["decision_id"]: e for e in rec["decisions"]}
    indexed, excluded = {}, Counter()
    for row in rows:
        did = row["decision_id"]
        if not row["next_reply_matched"]:
            excluded[row["local_reason"]] += 1
            continue
        (req,) = requests[did]
        (anchor,) = policy._anchor_ends(messages, decisions[did]["anchor"])
        index = anchor + 1
        m = normalized[index]
        if req["wire_reply"]["text_sha256"] != sha((m.get("content") or "").encode()):
            excluded["wire_text_mismatch"] += 1
            continue
        baseline = system_hashes(req["native_system"])
        require(
            req["original_system_sha256"] == baseline["raw_sha256"]
            and req["normalized_system_sha256"] == baseline["normalized_sha256"]
            and req["other_messages_before"]
            == req["other_messages_sent"]
            == req["non_system_messages_sha256"],
            f"wire context mismatch: {folder}, decision {did}",
        )
        require(index not in indexed, "multiple accepted decisions for one action")
        indexed[index] = dict(
            prefix=prefix[anchor],
            system=baseline["normalized_sha256"],
            raw_system=baseline["raw_sha256"],
            wire=req["non_system_messages_sha256"],
            tools=req["tools_sha256"],
            generation=row["generation"],
            skill=req["sent_skill"],
            body=req["body_sha256"],
            label=labels[index],
            action=describe(m),
            action_sha256=fingerprint(meaningful(m)),
            wire_tool_success=row["tool_success"],
        )
    return dict(
        dialogue=normalized,
        indexed=indexed,
        rejected=dict(excluded),
        decisions=len(rows),
        outcome=res["official_rescore"],
        receipt=res["receipt_sha256"],
        trajectory=res["trajectory_sha256"],
    )


def first_divergence(left, right):
    for i in range(max(len(left), len(right))):
        a = left[i] if i < len(left) else None
        b = right[i] if i < len(right) else None
        if a != b:
            return dict(
                message_index=i,
                left=describe(a) if a else None,
                right=describe(b) if b else None,
            )
    return None


def compare(left, right):
    shared, mismatches = [], Counter()
    li, ri = left["indexed"], right["indexed"]
    for i in sorted(li.keys() & ri.keys()):
        a, b = li[i], ri[i]
        if a["prefix"] != b["prefix"]:
            mismatches["different_official_dialogue"] += 1
            continue
        if a["system"] != b["system"] or a["tools"] != b["tools"]:
            mismatches["different_preintervention_system_or_tool_schema"] += 1
            continue
        plus, minus = bool(a["label"]["new"]), bool(b["label"]["new"])
        direction = (
            ("both_new" if minus else "left_only_new")
            if plus
            else ("right_only_new" if minus else "neither_new")
        )
        shared.append(
            dict(
                message_index=i,
                full_official_prefix_sha256=a["prefix"],
                same_wire_history_hash=a["wire"] == b["wire"],
                same_raw_system=a["raw_system"] == b["raw_system"],
                same_delivered_body=a["body"] == b["body"],
                same_next_action=a["action_sha256"] == b["action_sha256"],
                reference_direction=direction,
                left=a,
                right=b,
            )
        )
    return dict(
        decisions_left=left["decisions"],
        decisions_right=right["decisions"],
        attribution_rejected_left=left["rejected"],
        attribution_rejected_right=right["rejected"],
        indexed_only_left=len(li.keys() - ri.keys()),
        indexed_only_right=len(ri.keys() - li.keys()),
        matched_index_but_different_context=dict(mismatches),
        shared=shared,
        first_dialogue_divergence=first_divergence(left["dialogue"], right["dialogue"]),
        outcome_left=left["outcome"],
        outcome_right=right["outcome"],
        archive_sha256={
            s: {k: c[k] for k in ("receipt", "trajectory")}
            for s, c in (("left", left), ("right", right))
        },
    )


def lens(rows):
    return dict(
        contexts=len(rows),
        reference_directions=dict(Counter(r["reference_direction"] for r in rows)),
        same_actual_action=sum(r["same_next_action"] for r in rows),
        left_labels=dict(Counter(r["left"]["label"]["kind"] for r in rows)),
        right_labels=dict(Counter(r["right"]["label"]["kind"] for r in rows)),
    )


def strict_matches(group):
    """同出站上下文且投递正文不同。 / Same wire history, different skill body."""
    counts = Counter()
    tasks = []
    for task, data in group["tasks"].items():
        rows = [
            r
            for r in data["shared"]
            if r["same_wire_history_hash"] and not r["same_delivered_body"]
        ]
        if rows:
            tasks.append(task)
        for row in rows:
            counts["decisions"] += 1
            counts[row["reference_direction"]] += 1
            counts["identical_responses"] += row["same_next_action"]
            left, right = (row[side]["action"] for side in ("left", "right"))
            counts["different_tool_or_args"] += (
                left["tools_sha256"] != right["tools_sha256"]
            )
            ltools, rtools = bool(left["tool_count"]), bool(right["tool_count"])
            counts["both_use_tools"] += ltools and rtools
            counts["only_one_uses_tools"] += ltools != rtools
            counts["both_no_tool"] += not ltools and not rtools
    keys = (
        "decisions",
        "left_only_new",
        "right_only_new",
        "both_new",
        "neither_new",
        "identical_responses",
        "different_tool_or_args",
        "both_use_tools",
        "only_one_uses_tools",
        "both_no_tool",
    )
    return {"tasks": sorted(tasks, key=int), **{k: counts[k] for k in keys}}


def analyze(root, partial, tau_root=None):
    plan = checked(root / "run.json")
    registered_tasks(plan)
    finish = root / "finished.json"
    expected = len(plan["tasks"]) * len(plan["arms"])
    require(
        plan["domain"] == "airline"
        and all(x in plan["arms"] for pair in PAIRS for x in pair),
        "requires airline comparisons",
    )
    if not partial:
        marker = checked(finish)
        require(
            marker["actual_n"] == expected
            and marker["run_manifest_sha256"] == sha((root / "run.json").read_bytes()),
            "incomplete or changed run manifest",
        )
    tasks = {
        t["id"]: t
        for t in checked(task_file(plan, tau_root), plan["domain_inputs"]["tasks.json"])
    }
    with frozen_methods(root, plan) as (policy, system_hashes):
        result = dict(
            run_id=plan["run_id"],
            manifest_sha256=sha((root / "run.json").read_bytes()),
            partial=partial,
            planned_cells=expected,
            collected_cells=0,
            comparisons={},
        )
        arms = {a for pair in PAIRS for a in pair}
        for task in plan["tasks"]:
            available = {
                a
                for a in plan["arms"]
                if (root / "trials" / ("task-" + task) / a / "rescore.json").is_file()
            }
            result["collected_cells"] += len(available)
            require(
                partial or len(available) == len(plan["arms"]),
                "missing rescore for finished run",
            )
            refs = tasks[task]["evaluation_criteria"].get("actions") or []
            cells = {
                a: indexed_cell(root, plan, task, a, refs, policy, system_hashes)
                for a in available & arms
            }
            for a, b in PAIRS:
                group = result["comparisons"].setdefault(
                    f"{a} vs {b}", {"tasks": {}, "pending_tasks": []}
                )
                if a in cells and b in cells:
                    group["tasks"][task] = compare(cells[a], cells[b])
                else:
                    group["pending_tasks"].append(task)
    for group in result["comparisons"].values():
        group["strict"] = strict_matches(group)
        rows = [r for t in group["tasks"].values() for r in t["shared"]]
        group["lenses"] = {
            "official_dialogue": lens(rows),
            "wire_history_identical": lens(
                [r for r in rows if r["same_wire_history_hash"]]
            ),
            "different_skill_body": lens(
                [r for r in rows if not r["same_delivered_body"]]
            ),
            "wire_history_identical_and_different_skill_body": lens(
                [
                    r
                    for r in rows
                    if r["same_wire_history_hash"] and not r["same_delivered_body"]
                ]
            ),
        }
    return result


def excerpt(action):
    if action is None:
        return "结束"
    return f"{action['role']} ({action['tool_count']} tools)"


def markdown(result):
    lines = [
        "# 同题同上下文的下一步动作",
        "",
        f"本批归档已收录 {result['collected_cells']} / {result['planned_cells']} 场。表中单位为成对决策点，同一题可以贡献多行。",
        "",
        "| 左臂 vs 右臂 | 已配对题 | 已归属决策 左 / 右 | 共同上下文 | 仅左命中新参考 | 双方命中 | 仅右命中 | 双方无新命中 | 下一步完全相同 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def line(name, tasks, denom, block):
        d = block["reference_directions"]
        return (
            f"| {name} | {tasks} | {denom} | {block['contexts']} | {d.get('left_only_new', 0)} | {d.get('both_new', 0)} | "
            f"{d.get('right_only_new', 0)} | {d.get('neither_new', 0)} | {block['same_actual_action']} |"
        )

    for name, group in result["comparisons"].items():
        pairs = list(group["tasks"].values())
        nl = sum(
            t["decisions_left"] - sum(t["attribution_rejected_left"].values())
            for t in pairs
        )
        nr = sum(
            t["decisions_right"] - sum(t["attribution_rejected_right"].values())
            for t in pairs
        )
        lines.append(
            line(name, len(pairs), f"{nl} / {nr}", group["lenses"]["official_dialogue"])
        )
        lines.append(
            line(
                "其中非系统出站哈希相同且技能正文不同",
                "—",
                "—",
                group["lenses"]["wire_history_identical_and_different_skill_body"],
            )
        )
    lines.extend(
        [
            "",
            "## 判定与边界",
            "",
            "共同上下文逐消息保留双方原文、角色、工具参数和每条结果；只等价重命名结构化工具调用 ID，并要求工具模式与规范化干预前系统提示相同。响应需经唯一的 HTTP 回执与官方轨迹共同归属。JSON 另列比较前两臂总决策数、无法归属、单侧索引和上下文不同的数量与原因。",
            "原始非系统消息哈希可因工具调用 ID 随机化或宿主附加文本而不同，仅凭官方会话一致无法区分这些情形。出站哈希也相同的子集额外排除了这种不确定性。两种口径均保留干预前系统提示原始哈希；规范化仅折叠可核实的 Hermes 运行目录。",
            "新参考命中表示本次助理工具调用首次匹配本题某条官方参考，参数按固定版本的 compare_args 口径。参考动作没有唯一顺序；无参考、未列替代、文本答复以及重复命中均单列。工具调用成功、沟通合规和终局达标需分别判读。已分岔的后续轮次保留在逐臂分析，不进入同前缀比较。",
            "临时技能投递正文与工具模式均附 SHA-256。相同提示也可能生成不同答复；同前缀与投递差异仍是观察性对照。",
            "",
            "## 首次会话分歧",
            "",
            "消息索引从 0 起。表中记录分歧处的角色与工具数。JSON 使用指纹比较具体参数和回复。",
            "",
            "| 对照 | 题 | 首次不同消息索引 | 左侧消息 | 右侧消息 | 共同决策数 |",
            "|---|---:|---:|---|---|---:|",
        ]
    )
    for name, group in result["comparisons"].items():
        for task, t in group["tasks"].items():
            d = t["first_dialogue_divergence"]
            note = (
                " | ".join(excerpt(d[k]) for k in ("left", "right"))
                if d
                else "相同 | 相同"
            )
            lines.append(
                f"| {name} | {task} | {d['message_index'] if d else '—'} | {note} | {len(t['shared'])} |"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--tau-root",
        type=Path,
        help="relocated benchmark checkout with the registered task digest",
    )
    parser.add_argument(
        "--partial", action="store_true", help="只读预览已复评场次，只输出到 stdout"
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        help="部分预览格式",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="independent output directory for a complete report",
    )
    args = parser.parse_args()
    root = args.run.resolve()
    if not args.partial and args.output_dir is None:
        parser.error("--output-dir is required for a completed run")
    result = analyze(root, args.partial, args.tau_root)
    if args.partial:
        print(
            json.dumps(result, ensure_ascii=False)
            if args.format == "json"
            else markdown(result),
            end="\n",
        )
        return
    out = args.output_dir.resolve()
    require(
        out != root and root not in out.parents and out.is_dir(),
        "output must be an existing independent directory",
    )
    for name, content in (
        (
            "paired-next-step.json",
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        ),
        ("paired-next-step.md", markdown(result)),
    ):
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, delete=False) as f:
            f.write(content)
        os.replace(f.name, out / name)
        print(out / name)


if __name__ == "__main__":
    main()
