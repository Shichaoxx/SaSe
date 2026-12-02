"""Freeze, execute and compare the opt-in delayed AppWorld retrieval experiment."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sqlite3
import subprocess
import sys
import time
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
ARM = "catalog_state_change"
BASELINE = "catalog_dynamic"
strict_grade = runpy.run_path(str(ROOT / "scripts/appworld-report.py"))["inspect_trial"]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    temp = path.with_name("." + path.name + "." + uuid4().hex)
    with temp.open("x") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def prepare(out, baseline, service, reference_service, node_modules, interpreter, world_python, hermes_python):
    if out.exists():
        raise FileExistsError(out)
    formal = baseline / "appworld/formal-v1"
    original = read(formal / "plan.json")
    schedule = [(task, host) for task, host, arm in original["schedules"]["mistral"] if arm == BASELINE]
    if set(schedule) != {(t, h) for t in original["tasks"] for h in ("pi", "hermes")} or len(schedule) != 16:
        raise ValueError("expected exactly sixteen distinct baseline pairs")
    prior = read(reference_service or formal / original["models"]["mistral"])
    provider = read(service)
    if provider["model"] != prior["model"] or (
        prior.get("model_sha256") and prior["model_sha256"] != provider["model_sha256"]
    ):
        raise ValueError("provider does not match the registered baseline model")
    checksum = provider["model_sha256"]
    if len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
        raise ValueError("expected a lowercase SHA-256 model fingerprint")
    pi_version = read(node_modules / "@earendil-works/pi-coding-agent/package.json")["version"]
    # 冻结源文件和分析规则，然后才允许首次模型调用。 / Freeze sources and analysis before inference.
    stage = out.parent / ("." + out.name + "." + uuid4().hex)
    source = stage / "source"
    source.mkdir(parents=True)
    files = set(original["source_sha256"]) | {
        "scripts/appworld-state-change.py", "scripts/appworld-report.py", "tests/test_appworld_retrieval.py",
        "tests/test_appworld_change_report.py",
    }
    hashes = {}
    for name in sorted(files):
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
        hashes[name] = digest(target)
    (source / "node_modules").symlink_to(node_modules, target_is_directory=True)
    plan = dict(registered=now(), arm=ARM, baseline_arm=BASELINE, baseline=str(baseline),
                baseline_plan_sha256=digest(formal / "plan.json"), baseline_observer_sha256=
                digest(baseline / "appworld/observer-v2/amendment.json"),
                source_sha256=hashes, dataset=original["dataset"], sdk=original["sdk"],
                tasks=original["tasks"], schedule=schedule, model=prior["model"], model_sha256=checksum,
                service=str(service), pi_version=pi_version,
                hermes_version="0.23.5", interpreter=str(interpreter),
                world_python=str(world_python), hermes_python=str(hermes_python),
                budget=16, temp=0, seed=42, tokens_per_request=768, world_seed=original["world_seed"], timeout=1500,
                analysis=[
                    "Exactly the same eight public dev tasks on both hosts, ordered as original Mistral dynamic cells. One run per cell. Score on untouched official final world, including budget exhaustion.",
                    "After the first unambiguous completed batch, withhold guidance until the first subsequent single-state batch with a different inspect, repair or verify label. Mixed, unknown, unchanged and missing batches do not trigger; at most one approved skill body per trial.",
                    "Show every raw official score and strict terminal grade using existing observer rules. Count all 16 per arm and W/T/L only within task and host where both grades are verifiable. Preserve infrastructure exclusions and all valid failures.",
                    "For every actual exposure, verify status 200 and exact outgoing body against the approved SQLite version. Show skill text, initial and triggering model-call numbers, exposure-call number, and all bridged tools from the exposure-call reply.",
                    "Accepted next-tool rate is defined only for exactly one bridged tool with a boolean response to the exposure request; no tool, mixed batch, unknown validation or no exposure are unidentified. Never substitute the first-round response for the response to a later exposure.",
                    "Record whether arms share the same visible initial batch. Count actual body/coverage differences. Conditional mechanism and action comparisons are descriptive; different trajectories and host prompts prevent assigning them a causal score.",
                ])
    save(stage / "plan.json", plan)
    (stage / "mistral").mkdir()
    stage.rename(out)


def fetch_trial(folder, task, host, arm):
    row = read(folder / "result.json")
    if (row["task_id"], row["host"], row["arm"], row["budget"]) != (task, host, arm, 16):
        raise ValueError("trial identity mismatch " + str(folder))
    official = folder / "world/experiments/outputs/run/tasks" / task / "evaluation/report.md"
    if not official.is_file() or not official.stat().st_size or not row["result"]["ok"]:
        raise ValueError("missing official grade " + str(folder))
    info = strict_grade(folder, row)
    if info["official"] != (info["passed"] == info["checks"]) or info["model_calls"] > 16:
        raise ValueError("inconsistent official grade or budget " + str(folder))
    return row, info


def tool_batches(trace):
    batches = {}
    for event in trace:
        if event["kind"] in ("tool", "tool_validation"):
            batches.setdefault(event["call"], []).append({
                k: event.get(k) for k in ("kind", "operation", "app", "api", "ok")
            })
    return batches


def next_action(batch):
    if len(batch) == 1 and batch[0]["kind"] == "tool" and type(batch[0].get("ok")) is bool:
        return "accepted" if batch[0]["ok"] else "rejected"
    return "unidentified"


def inspect(folder, task, host, arm):
    row, score = fetch_trial(folder, task, host, arm)
    retrieval = row["retrieval"]
    decision = retrieval["decision"] or {}
    batches = tool_batches(row["trace"])
    observed = [e for e in row["trace"] if e["kind"] == "model" and e.get("hint_sha256") and e.get("upstream_status") == 200]
    exposure_call = observed[0]["call"] if observed else None
    initial_batch = next(iter(batches.values()), [])
    initial_call = next(iter(batches), None)
    initial = decision.get("first_round_feedback")
    trigger_call = initial_call if decision else None
    trigger = initial
    if arm == ARM:
        rounds = retrieval["rounds"]
        first_clear = next((r for r in rounds if r["state"] in ("inspect", "repair", "verify")), {})
        initial, initial_call = first_clear.get("state"), first_clear.get("source_call")
        trigger, trigger_call = decision.get("trigger_feedback"), decision.get("trigger_tool_call")
        if decision and ((initial, initial_call) != (decision["initial_feedback"], decision["initial_tool_call"])
                         or initial == trigger or not initial_call < trigger_call
                         or decision["request_call"] != trigger_call + 1
                         or not any((r["source_call"], r["state"], r["feedback_ids"]) ==
                                    (trigger_call, trigger, decision["feedback_ids"]) for r in rounds)):
            raise ValueError("unverified state transition at " + str(folder))
    body = None
    if observed:
        if exposure_call != trigger_call + 1:
            raise ValueError("unverified exposure boundary at " + str(folder))
        with closing(sqlite3.connect((folder / "skills.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
            body, = db.execute("""SELECT s.body FROM skills s JOIN active a ON a.workspace=s.workspace
                AND a.name=s.name AND a.version=s.version WHERE s.workspace=? AND s.name=? AND s.version=?""",
                (retrieval["workspace"], decision["selected_skill"], decision["skill_version"])).fetchone()
        if hashlib.sha256(body.encode()).hexdigest() != score["delivered_hash"]:
            raise ValueError("approved skill body mismatch " + str(folder))
    actions = batches.get(exposure_call, [])
    return dict(path=str(folder), official=score["official"], strict=score["final"], passed=score["passed"],
                checks=score["checks"], model_calls=score["model_calls"], exhausted=score["exhausted"],
                host_exit=row["host_exit"], timeout=row["timeout"], upstream_failures=row["upstream_failures"],
                tool_failures=row["tool_failures"], pi_terminal=row.get("pi_terminal"), hermes_terminal=row.get("host_completion"),
                initial_batch=initial_batch, initial_state=initial, initial_call=initial_call, trigger_state=trigger,
                trigger_call=trigger_call, exposure_call=exposure_call, skill=decision.get("selected_skill"),
                approved_version=decision.get("skill_version"), body=body, body_sha256=score["delivered_hash"],
                observed_rounds=retrieval.get("rounds"), next_tools=actions, next_action=next_action(actions))


def report(out, plan, base, completion_marker):
    pairs = []
    for task, host in plan["schedule"]:
        older = inspect(base / "appworld/formal-v1/mistral" / f"{task}-{host}-{BASELINE}", task, host, BASELINE)
        newer = inspect(out / "mistral" / f"{task}-{host}-{ARM}", task, host, ARM)
        pairs.append(dict(task=task, host=host, prior=older, delayed=newer,
                          same_initial_batch=older["initial_batch"] == newer["initial_batch"],
                          strict_comparable=older["strict"] is not None and newer["strict"] is not None))
    save(out / "pairs.json", pairs)
    comparable = [p for p in pairs if p["strict_comparable"]]
    def tally(group):
        return {key: sum(p[key]["official"] for p in group) for key in ("prior", "delayed")}
    wins = sum(p["delayed"]["strict"] > p["prior"]["strict"] for p in comparable)
    losses = sum(p["delayed"]["strict"] < p["prior"]["strict"] for p in comparable)
    outcome = dict(completed=now(), actual_n=len(pairs), official_successes=tally(pairs),
                   comparable_n=len(comparable), comparable_successes=tally(comparable), wins=wins,
                   ties=len(comparable)-wins-losses, losses=losses, same_initial_batch=sum(p["same_initial_batch"] for p in pairs),
                   report=str(out / "report.md"), pairs=str(out / "pairs.json"))
    lines = ["# AppWorld 状态变化后的单次技能投递", "",
             "Mistral Small 3.2 24B Q4_K_M、8 个 dev 任务、Pi 和 Hermes。每项最多 16 次模型请求。逐题原始账本、正文、终局及每个工具返回可在 [pairs.json](pairs.json) 核对。", "",
             f"原首轮策略与延迟策略分别完成 {outcome['official_successes']['prior']}/16 与 {outcome['official_successes']['delayed']}/16 个官方任务。双方终局都有严格证据的 {len(comparable)} 对中，延迟策略 {wins} 胜、{outcome['ties']} 平、{losses} 负。首批可见工具调用、应用、API 和成功状态逐项相同的有 {outcome['same_initial_batch']}/16 对；调用参数和完整返回未归入该比较。", ""]
    for key, label in (("prior", "原首轮"), ("delayed", "延迟")):
        cells = [p[key] for p in pairs]
        exposed = [c for c in cells if c["body"] is not None]
        known = [c for c in exposed if c["next_action"] != "unidentified"]
        counts = Counter(c["skill"] for c in exposed)
        counts_text = "、".join(f"{k.removeprefix('appworld-')} ×{v}" for k, v in sorted(counts.items())) or "无"
        lines.append(f"{label}策略实际投递 {len(exposed)}/16 次（{counts_text}）。在模型收到技能后恰有一项可判定工具结果的 {len(known)} 次中，工具接受 {sum(c['next_action']=='accepted' for c in known)} 次。")
        lines.append("")
    lines += ["表中两列分数均按官方 evaluator；星号表示该分数缺严格宿主终局证据。投递列依次给出触发状态、技能正文对应的模型请求序号、该请求产生的工具结果。多项或无可判定单项记为 ?。", "",
              "|任务|宿主|原评分|延迟评分|原投递|延迟投递|首批一致|", "|---|---|---:|---:|---|---|---|"]
    def score(c):
        return str(int(c["official"])) + ("*" if c["strict"] is None else "")
    def hint(c):
        if c["exposure_call"] is None:
            return "无"
        action = {"accepted":"接受", "rejected":"拒绝", "unidentified":"?"}[c["next_action"]]
        return f"{c['trigger_state']} → #{c['exposure_call']} → {action}"
    for p in pairs:
        a, b = p["prior"], p["delayed"]
        lines.append(f"|{p['task']}|{p['host']}|{score(a)}|{score(b)}|{hint(a)}|{hint(b)}|{'是' if p['same_initial_batch'] else '否'}|")
    lines.extend(["", "## 经出站摘要校验的实际正文", ""])
    bodies = {p[a]["skill"]:p[a]["body"] for p in pairs for a in ("prior","delayed") if p[a]["body"]}
    for skill, body in sorted(bodies.items()):
        lines += [f"**{skill}**", "", body, ""]
    lines.append("模型接触技能后的下一步按实际投递的模型请求定位。每个宿主、任务、策略各一次，早晚投递可能改变后续轨迹；仅凭这个子集无法归因到技能正文、投递时机或泛化到其他任务。")
    temp = out / ".report.md"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(out / "report.md")
    completion_marker.parent.mkdir(parents=True, exist_ok=True)
    save(completion_marker, outcome)
    return outcome


def usable_endpoint(service, plan):
    if not service.is_file():
        return False
    info = read(service)
    if (info["model"], info["model_sha256"]) != (plan["model"], plan["model_sha256"]):
        raise ValueError("model fingerprint changed")
    endpoint = urlsplit(info["endpoint"])
    if endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "::1", "localhost"):
        raise ValueError("expected a loopback HTTP model endpoint")
    try:
        with build_opener(ProxyHandler({})).open(info["endpoint"].removesuffix("/v1") + "/props", timeout=5) as response:
            props = json.load(response)
        return props["total_slots"] == 1 and props["default_generation_settings"]["n_ctx"] == 65536
    except OSError:
        return False


def run(out, plan, lock_fd, base, service, data, work_dir, completion_marker):
    source = out / "source"
    for name, checksum in plan["source_sha256"].items():
        if digest(source / name) != checksum:
            raise ValueError("frozen source changed " + name)
    if digest(data / "datasets/dev.txt") != plan["dataset"]["split_sha256"]:
        raise ValueError("public split changed")
    if digest(base / "appworld/formal-v1/plan.json") != plan["baseline_plan_sha256"]:
        raise ValueError("original plan changed")
    while not (base / "appworld/formal-v1/mistral/finished.json").exists():
        time.sleep(20)
    for task, host in plan["schedule"]:
        case = f"{task}-{host}-{ARM}"
        dest = out / "mistral" / case
        if dest.is_dir():
            fetch_trial(dest, task, host, ARM)
            continue
        pending = work_dir / case
        pending.mkdir(parents=True, exist_ok=True)
        def publish(work):
            row, _ = fetch_trial(work, task, host, ARM)
            if not any(e.get("upstream_status") == 200 for e in row["trace"]):
                return False
            stage = dest.with_name("." + case + "." + uuid4().hex)
            shutil.copytree(work, stage, symlinks=True)
            fetch_trial(stage, task, host, ARM)
            stage.rename(dest)
            print(now(), "scored", case, row["result"]["result"]["success"], flush=True)
            return True
        if any(publish(path.parent) for path in sorted(pending.glob("*/trial/result.json"))):
            continue
        if service is None:
            raise ValueError("this plan has no provider manifest; run outstanding trials with --service PATH")
        for _ in range(3):
            while not usable_endpoint(service, plan):
                time.sleep(20)
            attempt = pending / uuid4().hex
            attempt.mkdir()
            work = attempt / "trial"
            command = [plan["interpreter"], str(source / "scripts/appworld-host.py"), "--task-id", task,
                       "--arm", ARM, "--host", host, "--budget", str(plan["budget"]), "--timeout", str(plan["timeout"]),
                       "--data", str(data), "--service", str(service), "--output", str(work),
                       "--world-python", plan["world_python"], "--hermes-python", plan["hermes_python"]]
            print(now(), "start", case, str(work), flush=True)
            env = {**os.environ, "PYTHONPATH": str(source), "PATH": str(Path(plan["interpreter"]).parent) + ":" + os.environ["PATH"]}
            with (attempt / "log").open("w") as log:
                result = subprocess.run(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            if result.returncode == 0 and (work / "result.json").is_file() and publish(work):
                break
        else:
            raise RuntimeError("three attempts without a scored model response: " + case)
    print(json.dumps(report(out, plan, base, completion_marker)), flush=True)


def absolute_path(value):
    # 保留虚拟环境的解释器符号链接。 / Preserve interpreter symlinks that identify a virtual environment.
    return Path(value).expanduser().absolute()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    registration = commands.add_parser("prepare", help="freeze a new experiment without starting inference")
    execution = commands.add_parser("run", help="resume a registered experiment")
    analysis = commands.add_parser("report", help="recompute the report from scored local trials")
    for command in (registration, execution, analysis):
        command.add_argument("--run-dir", type=absolute_path, required=True)
        command.add_argument("--baseline", type=absolute_path, required=command is registration,
                             help="original AppWorld run root (defaults to the registered path on replay)")
    for command in (execution, analysis):
        command.add_argument("--completion-marker", type=absolute_path,
                             help="completion JSON (default: RUN_DIR/state-change-finished.json)")
    for command in (registration, execution):
        command.add_argument("--service", type=absolute_path, required=command is registration,
                             help="provider ready.json with the model alias, SHA-256 and local endpoint")
    registration.add_argument("--baseline-service", type=absolute_path, help="relocated baseline model manifest")
    registration.add_argument("--node-modules", type=absolute_path, default=ROOT / "node_modules",
                              help="Node dependencies containing the Pi host (default: repository node_modules)")
    for name in ("interpreter", "world-python", "hermes-python"):
        registration.add_argument("--" + name, type=absolute_path, default=absolute_path(sys.executable),
                                  help="Python executable path (default: the current interpreter)")
    execution.add_argument("--data", type=absolute_path, help="relocated AppWorld data with the frozen dev split")
    execution.add_argument("--work-dir", type=absolute_path,
                           help="scratch root shared across attempts (default: RUN_DIR/work)")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run_dir, args.baseline, args.service, args.baseline_service, args.node_modules,
                args.interpreter, args.world_python, args.hermes_python)
    else:
        with (args.run_dir / ".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = read(args.run_dir / "plan.json")
            base = args.baseline or absolute_path(plan["baseline"])
            marker = args.completion_marker or args.run_dir / "state-change-finished.json"
            if args.command == "run":
                service = args.service or (absolute_path(plan["service"]) if plan.get("service") else None)
                data = args.data or absolute_path(plan["dataset"]["data"])
                work_dir = (args.work_dir or args.run_dir / "work") / digest(args.run_dir / "plan.json")
                run(args.run_dir, plan, handle.fileno(), base, service, data, work_dir, marker)
            else:
                print(json.dumps(report(args.run_dir, plan, base, marker)))


if __name__ == "__main__":
    main()
