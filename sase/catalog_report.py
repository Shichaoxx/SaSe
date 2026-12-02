"""Read a frozen pagination plan, trial JSON and archived ledgers; render the Chinese research report."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import sqlite3
import tempfile


ARMS = ("native", "catalog_fixed", "catalog_static", "catalog_dynamic")
LABEL = dict(zip(ARMS, ("Native", "Fixed", "Static", "Dynamic")))
DRAWS = 4000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def strict_score(task, row):
    pages = row.get("tool_pages")
    ending = row.get("termination_reason")
    if row.get("error") or (not isinstance(pages, list) and ending != "model_call_budget"):
        return None
    required = task["pages"][:1] if task["goal"] == "first" else task["pages"]
    ids = row.get("final_ids")
    if ending in ("output_limit", "model_call_budget") or not isinstance(ids, list):
        return False
    expected_ids = {record for page in required for record in page}
    return (all(isinstance(i, str) for i in ids) and len(ids) == len(expected_ids)
            and set(ids) == expected_ids and all(type(p) is int for p in pages)
            and set(pages) == set(range(1, 1 + len(required))))


@dataclass
class Measures:
    local: bool | None
    final: bool | None
    no_window: bool
    eligible: bool = False
    observed: bool = False
    chosen: str | None = None
    ledger_missing: bool = False


def measures(task, row):
    action = row.get("first_page_next_action")
    expected = "next_page" if task["goal"] == "all" and len(task["pages"]) > 1 else "stop"
    local = action == expected if action in ("stop", "next_page", "other_tools") else None
    n_tools = row.get("first_reply_tool_count")
    pages = row.get("tool_pages")
    no_window = (type(n_tools) is int and n_tools != 1) or (
        not row.get("error") and row.get("model_calls", 0) > 0 and isinstance(pages, list)
        and (1 not in pages or (pages and type(pages[0]) is int and pages[0] != 1)))
    if local is not None and no_window:
        raise ValueError("known first-page action contradicts the recorded first reply or page reads")
    return Measures(local, strict_score(task, row), bool(no_window))


def audit_trial(directory, row, result, expected_versions):
    # 仅读取原子归档后的账本。 / Read the finalized per-trial ledger without modifying it.
    claims = {d["decision_id"]: d for d in row["decisions"]}
    if len(claims) != len(row["decisions"]):
        raise ValueError("duplicate decision_id in trial")
    if row["arm"] == "native":
        if claims or row.get("ledger"):
            raise ValueError("native trial contains SaSe decisions")
        return []
    relative = row.get("ledger")
    db = (directory / relative).resolve() if relative else None
    if db is not None and not db.is_relative_to(directory.resolve()):
        raise ValueError("archived ledger outside trial directory")
    if db is None or not db.is_file():
        result.ledger_missing = True
        return []
    issues = []
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro", uri=True)) as conn:
        records = {i: json.loads(data) for i, data in conn.execute("SELECT decision_id,record FROM decisions")}
        if set(records) != set(claims):
            issues.append("JSON 与 SQLite 的决策集合不同")
        if any(d["workspace"] != row.get("trace_ref") for d in records.values()):
            issues.append("账本中含其他工作区的决策")
        selected = [(i, d) for i, d in records.items() if d["eligibility"]]
        if len(selected) > 1:
            return issues + ["同一试验有多个首页机会"]
        if not selected:
            if row.get("opportunity_outcomes"):
                issues.append("无合格决策却记录了关联结果")
            return issues
        i, d = selected[0]
        result.eligible = True
        receipts, outcomes = [], {}
        for category, value in conn.execute("SELECT category,record FROM evidence WHERE decision_id=?", (i,)):
            item = json.loads(value)
            if category == "receipt":
                receipts.append(item)
            elif category == "outcome":
                outcomes[item["window"]] = {k: item[k] for k in ("value", "missing_reason")}
        observed = any(r["kind"] == "observed" and r["location"] == "request_payload" for r in receipts)
        claim = claims.get(i, {})
        result.chosen = d["state"].get("selected_skill")
        if (d["assignment"] != "inject" or not result.chosen or
                expected_versions.get(result.chosen) != d["skill_version"] or
                d["state"].get("catalog_candidates") != expected_versions):
            issues.append("所选版本或候选库与冻结版本不符")
        skill = conn.execute("""SELECT s.content,s.body FROM active a JOIN skills s
            ON s.workspace=a.workspace AND s.version=a.version
            WHERE a.workspace=? AND a.name=? AND a.version=?""",
                             (d["workspace"], result.chosen, d["skill_version"])).fetchone()
        if (not skill or d["content_hash"] != sha256(skill[0].encode()).hexdigest()
                or d["patch"] != f"[SaSe {i} {d['skill_version']}]\n{skill[1]}"):
            issues.append("注入正文与批准版本不符")
        result.observed = d["assignment"] == "inject" and observed
        if (claim.get("assignment") != d["assignment"] or claim.get("skill_version") != d["skill_version"]
                or Counter(claim.get("receipt_locations", [])) != Counter(r["location"] for r in receipts)
                or (claim.get("exposure_status") == "observed") != observed):
            issues.append("逐题曝光与 SQLite 收据不符")
        linked = row.get("opportunity_outcomes") or {}
        if linked.get("decision_id") != i or any(w not in outcomes or outcomes[w] != linked.get(w)
                                                 for w in ("proximal", "distal")):
            issues.append("双时间窗与 SQLite 关联不符")
        elif outcomes["proximal"]["value"] is not result.local or outcomes["distal"]["value"] is not result.final:
            issues.append("宿主动作或独立严格评分与账本时间窗不符")
    return issues


def layout(task):
    suffix = "-" + task["task_type"]
    if not task["task_id"].endswith(suffix):
        raise ValueError("task_id lacks the frozen layout suffix")
    return task["task_id"][:-len(suffix)]


def paired_delta(groups):
    raw = [v for values in groups.values() for v in values]
    if not raw:
        return dict(n=0, win=0, tie=0, loss=0, pp=None, ci=None, clusters=0)
    units = [(sum(values), len(values)) for values in groups.values()]
    rng = random.Random(4209)
    draws = []
    for _ in range(DRAWS):
        sample = rng.choices(units, k=len(units))
        draws.append(100 * sum(s for s, n in sample)/sum(n for s, n in sample))
    draws.sort()
    return dict(n=len(raw), win=raw.count(1), tie=raw.count(0), loss=raw.count(-1),
                pp=100*sum(raw)/len(raw), ci=(draws[99], draws[3899]), clusters=len(units))


def compare(tasks, rows, baseline):
    local, final = defaultdict(list), defaultdict(list)
    improved = Counter()
    for task in tasks:
        key, group = task["task_id"], layout(task)
        left, right = rows.get((key, baseline)), rows.get((key, "catalog_dynamic"))
        if left is None or right is None:
            continue
        if left.final is not None and right.final is not None:
            final[group].append(int(right.final)-int(left.final))
        if left.local is not None and right.local is not None:
            local[group].append(int(right.local)-int(left.local))
            if right.local and not left.local:
                if right.final is None or left.final is None:
                    improved["missing"] += 1
                else:
                    improved[int(right.final)-int(left.final)] += 1
    return dict(local=paired_delta(local), final=paired_delta(final), improved=improved)


def arm_counts(rows):
    counts = Counter()
    for r in rows:
        counts.update({"completed_rows": 1, "eligible": int(r.eligible), "request_seen": int(r.observed),
                       "ledger_missing": int(r.ledger_missing), "no_window": int(r.no_window)})
        if r.local is not None:
            counts["local_n"] += 1
            counts["local_success"] += int(r.local)
        if r.final is not None:
            counts["final_n"] += 1
            counts["final_success"] += int(r.final)
        if r.local is not None and r.final is not None:
            counts[f"local_{int(r.local)}_final_{int(r.final)}"] += 1
    return counts


def load_cell(base, model, host, plan, digest):
    directory = base / model / host
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return {}, ["宿主运行清单未登记"], False
    manifest = read(manifest_path)
    if manifest["host"] != host or manifest["plan_sha256"] != digest:
        raise ValueError(f"{directory}: manifest refers to another host or plan")
    versions = {slug: data["skill_version"] for slug, data in manifest["skills"].items()}
    tasks = {t["task_id"]: t for t in plan["tasks"]}
    order = [(task, arm) for task, arm, h in plan["schedule"] if h == host]
    expected = {(t, a) for t in tasks for a in plan["arms"]}
    if len(order) != len(expected) or set(order) != expected:
        raise ValueError("plan schedule is not a complete task × arm grid")
    rows, issues = {}, []
    for path in sorted((directory / "trials").glob("*.json")):
        row = read(path)
        key = row["task_id"], row["arm"]
        index = int(path.stem)
        if not 0 <= index < len(order) or order[index] != key or key in rows:
            raise ValueError(f"{path}: trial does not match frozen schedule")
        result = measures(tasks[key[0]], row)
        issues.extend(path.name + " " + issue for issue in audit_trial(directory, row, result, versions))
        rows[key] = result
    complete = directory / "completed.json"
    if complete.exists() and (read(complete)["trials"] != len(order) or len(rows) != len(order)):
        issues.append("运行完结标记与归档行数不符")
    return rows, issues, complete.is_file() and len(rows) == len(order)


def check_summary(ref, counts, comparisons, last):
    if ref is None:
        return "尚无对应汇总"
    if any(counts[a]["completed_rows"] != ref["arms"].get(a, {}).get("completed_rows", 0) for a in ARMS):
        return "汇总与当前快照行数不同"
    for arm in ARMS:
        theirs = ref["arms"].get(arm, {})
        for key in ("request_seen", "local_n", "local_success", "final_n", "final_success",
                    *(f"local_{l}_final_{f}" for l in (0, 1) for f in (0, 1))):
            if counts[arm][key] != theirs.get(key, 0):
                return f"{LABEL[arm]} 的 {key} 与汇总不符"
    for ours, theirs in [*((comp, ref["comparisons"][arm]) for arm, comp in comparisons.items()),
                         (last, ref["dynamic_vs_static_by_state"]["all-last"])]:
        for window in ("local", "final"):
            if any(ours[window][k] != theirs[window][k] for k in ("n", "win", "tie", "loss", "pp")):
                return "配对计数与汇总不符"
        if (list(ours["final"]["ci"] or ()) != (theirs["final_cluster_bootstrap95"] or [])
                or ours["final"]["clusters"] != theirs["clusters"]):
            return "终局布局重采样与汇总不符"
        for k, name in ((1, "win"), (0, "tie"), (-1, "loss")):
            if ours["improved"][k] != theirs["final_on_local_improvements"].get(name, 0):
                return "局部改善后的终局计数与汇总不符"
    return "一致"


def rate(n, d):
    return f"{n}/{d}（{100*n/d:.0f}%）" if d else "—（0/0）"


def delta_text(result):
    if result["pp"] is None:
        return "—"
    lo, hi = result["ci"]
    return (f'{result["win"]}/{result["tie"]}/{result["loss"]} · {result["pp"]:+.1f} '
            f'[{lo:+.1f}, {hi:+.1f}] · {result["clusters"]}组')


def render(base, models):
    planfile = base / "plan.json"
    plan = read(planfile)
    digest = sha256(planfile.read_bytes()).hexdigest()
    tasks = plan["tasks"]
    if not tasks or len({t["task_id"] for t in tasks}) != len(tasks) or set(plan["arms"]) != set(ARMS):
        raise ValueError("invalid four-arm task plan")
    layouts = defaultdict(list)
    for task in tasks:
        layouts[layout(task)].append(task)
    for group in layouts.values():
        if (set(t["task_type"] for t in group) != {"all-more", "all-last", "first-more"} or len(group) != 3
                or len({tuple(t["pages"][0]) for t in group}) != 1):
            raise ValueError("shared-layout cluster is incomplete or its first page differs")
    summary = read(base/"summary.json") if (base/"summary.json").is_file() else {}
    table, pairs, conflict, audits, primary = [], [], [], [], []
    model_ids = {}
    last_tasks = [t for t in tasks if t["task_type"] == "all-last"]
    total, done, finished = len(models)*len(plan["hosts"])*len(tasks)*len(ARMS), 0, 0
    for model in models:
        for host in plan["hosts"]:
            name = f"{model}/{host}"
            rows, issues, marked = load_cell(base, model, host, plan, digest)
            manifest = base/model/host/"manifest.json"
            if manifest.exists():
                actual = read(manifest).get("model")
                if actual and model_ids.setdefault(model, actual) != actual:
                    raise ValueError(f"{model}: hosts used different model IDs")
            counts = {a: arm_counts(r for (_, arm), r in rows.items() if arm == a) for a in ARMS}
            comps = {a: compare(tasks, rows, a) for a in ("catalog_static", "catalog_fixed", "native")}
            if comps["catalog_static"]["final"]["pp"] is not None:
                primary.append(comps["catalog_static"]["final"]["pp"])
            last = compare(last_tasks, rows, "catalog_static")
            done += len(rows)
            finished += marked
            cross = check_summary(summary.get(name), counts, comps, last)
            missing_ledgers = sum(c["ledger_missing"] for c in counts.values())
            checked = len(rows) - counts["native"]["completed_rows"] - missing_ledgers
            audits.append(f"- {name} 已核 {checked} 份 SQLite，缺 {missing_ledgers} 份。"
                          f"逐题对账差异 {len(issues)} 项，汇总复核为「{cross}」。")
            audits.extend(f"  - {i}" for i in issues[:5])
            for a, c in counts.items():
                n = c["completed_rows"]
                joint = [rate(c[f"local_{k}_final_1"], c[f"local_{k}_final_0"]+c[f"local_{k}_final_1"])
                         for k in (1, 0)]
                exposure = f'{c["request_seen"]}/{len(tasks)}' + ("（基线）" if a == "native" else "")
                unsigned = "—" if a == "native" else str(c["eligible"]-c["request_seen"])
                table.append(f'| {name} | {LABEL[a]} | {n}/{len(tasks)} | {exposure} | {unsigned} | '
                             f'{rate(c["local_success"], c["local_n"])} | {c["no_window"]}/'
                             f'{n-c["local_n"]-c["no_window"]} | {rate(c["final_success"], c["final_n"])} | '
                             f'{n-c["final_n"]} | {joint[0]} | {joint[1]} |')
            for a, comparison in comps.items():
                imp = comparison["improved"]
                pairs.append(f'| {name} | {LABEL[a]} | {delta_text(comparison["local"])} | '
                             f'{delta_text(comparison["final"])} | {imp[1]}/{imp[0]}/{imp[-1]}（缺 {imp["missing"]}） |')
            exposed = []
            for a, selected in (("catalog_static", "paginate-continue"), ("catalog_dynamic", "paginate-stop")):
                subset = [rows[t["task_id"], a] for t in last_tasks if (t["task_id"], a) in rows]
                exposed.append(sum(r.observed and r.chosen == selected for r in subset))
            imp = last["improved"]
            conflict.append(f'| {name} | {exposed[0]}/{len(last_tasks)} | {exposed[1]}/{len(last_tasks)} | '
                            f'{delta_text(last["local"])} | {delta_text(last["final"])} | '
                            f'{imp[1]}/{imp[0]}/{imp[-1]}（缺 {imp["missing"]}） |')
    status = "完整" if done == total and finished == len(models)*len(plan["hosts"]) else "未完整"
    primary_text = (f"在已有严格终局配对的 {len(primary)} 个组合中，Dynamic 相对 Static 的成功率点差"
                    f"在 {sum(x > 0 for x in primary)} 个为正、{sum(x == 0 for x in primary)} 个为零、"
                    f"{sum(x < 0 for x in primary)} 个为负。" if primary else "尚无可判的 Dynamic 与 Static 终局配对。")
    return "\n".join([
        "# SaSe 分页多技能检索实验", "",
        f"**{status}。** 已归档 {done}/{total} 次试验，{finished}/{len(models)*len(plan['hosts'])} 个模型与宿主组合已写入完结标记。"
        f"冻结任务 {len(tasks)} 个，来自 {len(layouts)} 个共享布局。每题每臂最多 {plan['max_model_calls']} 次模型调用。",
        "", primary_text + ("当前仅覆盖已发布的部分题目。" if status == "未完整" else ""),
        "", "模型为 " + "、".join(f"`{model_ids.get(m,m)}`" for m in models)
        + f"。计划上下文 {plan['context']} tokens，单次输出上限 {plan['max_output_tokens']} tokens，温度 {plan['temperature']}。"
        + "报告生成于 " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") + "。",
        "", "## 首页动作、终局与请求曝光", "",
        "占比均给出分子与可评分分母。曝光要求同一分配在归档 SQLite 中有请求载荷 observed 收据。"
        "已分配无收据计入「未证曝光」。局部正确指全部记录且有续页时单独请求第二页，其余目标在首页自然结束。"
        "严格成功要求按范围读取全部必要页、自然完成并恰好返回所需 ID。", "",
        "| 模型/宿主 | 臂 | 归档/计划 | 曝光/计划 | 未证曝光 | 动作正确/可判 | 无机会/局部证据不足 | 严格成功/可判 | 终局缺 | 成功率给定动作对 | 成功率给定动作错 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|", *table, "",
        "无机会仅计可证明首条回复工具数不为一、完整轨迹未执行首页或首个已知执行页非首页的试验。"
        "其余无法判定的已归档试验归入局部证据不足。空白配对与尚未发布的行均不计为失败。"
        "两个条件成功率只使用局部与终局均可判的试验。", "",
        "## 同题配对的策略差异", "",
        "每个格依次为 Dynamic 相对对照的胜/平/负、成功率差（百分点）及其 95% 布局重采样范围、布局数。"
        "分别使用两臂都有对应结局的配对。最后一列只看对照动作错、Dynamic 动作对的配对。", "",
        "| 模型/宿主 | 对照 | 局部动作 | 严格终局 | 局部错→对时终局胜/平/负 |",
        "|---|---|---|---|---|", *pairs, "", "## 单页全量任务的策略冲突", "",
        "all-last 中，初始目标要求全部记录，实际首页已到末页。Static 选择继续，Dynamic 选择停止。"
        "曝光列按该状态的计划任务数计算，差异列仍使用同题配对。", "",
        "| 模型/宿主 | Static 继续曝光/计划 | Dynamic 停止曝光/计划 | 局部差异 | 严格差异 | 局部错→对时终局胜/平/负 |",
        "|---|---:|---:|---|---|---|", *conflict, "", "## 复核与解释范围", "", *audits, "",
        f"共享布局内的三个任务使用同一首页。每次有放回抽取同样数量的布局，保留布局内可判任务并重算平均配对差。"
        f"固定种子 4209，共 {DRAWS} 次，取经验 2.5% 与 97.5% 分位。布局数较少时区间可能退化。"
        "不同模型与宿主组合复用同一批任务，分别报告。局部错→对以观测动作筛选样本，"
        "和条件终局成功率一起描述关联。估计局部动作对终局的中介因果效应，还需要独立的动作干预。", "",
        f"冻结计划 SHA-256 为 `{digest}`。来源为 [冻结计划](plan.json)、各宿主的逐题 JSON 和 SQLite。"
        + ("可对照[既有汇总](summary.json)。" if summary else ""), ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["qwen", "mistral"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("duplicate model key")
    result = render(args.directory, args.models)
    target = args.output or args.directory/"report.md"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                     prefix=target.name+".", suffix=".tmp", delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(result)
            stream.flush()
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    print(target)


if __name__ == "__main__":
    main()
