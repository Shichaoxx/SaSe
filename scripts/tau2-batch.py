"""Resume the registered local Hermes × tau2 retail matrix with official trajectory rescoring."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

DRIVER = Path(__file__).with_name("tau2-retail.py").resolve()
LOCAL_HTTP = build_opener(ProxyHandler({}))


def read(path):
    return json.loads(path.read_text())


def publish(path, contents):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(contents)
    temp.replace(path)


def write_json(path, contents):
    publish(path, json.dumps(contents, indent=2, ensure_ascii=False) + "\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def provider(path, expected, read_endpoint):
    try:
        metadata = read_endpoint(path)
        if metadata["model"] == expected:
            with LOCAL_HTTP.open(metadata["endpoint"] + "/models", timeout=5) as response:
                return any(model["id"] == expected for model in json.load(response)["data"])
    except (OSError, KeyError, ValueError):
        pass
    return False


def archive_partial(folder, attempts):
    paths = [p for p in (folder, folder.with_suffix(".log")) if p.exists()]
    if paths:
        dest = Path(tempfile.mkdtemp(prefix="incomplete-", dir=attempts))
        for path in paths:
            path.rename(dest / path.name)
        print("Preserved incomplete trial in", dest, flush=True)


def rescore(folder, task, model, user_model, plan):
    from tau2.data_model.simulation import SimulationRun
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

    summary = read(folder / "summary.json")
    cfg = read(folder / "config.json")
    trajectory = folder / "simulation.json"
    simulation = SimulationRun.model_validate_json(trajectory.read_text())
    if (cfg["task_id"] != task.id or cfg["agent_model"]["model"] != model or cfg["user_model"]["model"] != user_model
            or cfg["agent"] != "hermes-0.23.5-native" or cfg["tau2_commit"] != plan["upstream_commit"]
            or any(cfg[k] != plan[k] for k in ("seed", "max_steps", "max_errors", "temperature"))
            or cfg["max_tokens"] != plan["max_tokens_per_response"] or simulation.task_id != task.id):
        raise ValueError(f"Trial identity does not match the registration in {folder}")
    checked = evaluate_simulation(simulation, task, EvaluationType.ALL, solo_mode=False, domain="retail")
    roles = [m.role for m in simulation.messages]
    if (checked.reward != simulation.reward_info.reward or checked.reward_breakdown != simulation.reward_info.reward_breakdown
            or summary["reward"] != checked.reward or summary["breakdown"] != checked.reward_breakdown
            or summary["task_id"] != task.id or summary["model"] != model or summary["messages"] != len(roles)
            or summary["termination_reason"] != simulation.termination_reason
            or summary["user_messages"] != roles.count("user") or summary["tools"] != roles.count("tool")):
        raise ValueError(f"Official rescore disagrees with trial archive in {folder}")
    return {**summary, "trajectory_sha256": sha256(trajectory.read_bytes()).hexdigest(),
            "official_rescore": checked.reward, "trajectory": str(trajectory)}


def finish(root, plan, rows, models):
    archive = root / "tau2"
    write_json(archive / "rescore.json", list(rows.values()))
    tot = {m: sum(rows[m, t]["reward"] for t in plan["task_ids"]) for m in models}
    task_count = len(plan["task_ids"])
    names = plan.get("model_labels", models)
    labels = plan.get("task_labels", {"0": "键盘与恒温器换货", "24": "撤回取消请求后查询商品",
                                      "48": "退空气净化器并询问能否退吸尘器", "72": "修改订单地址与商品规格"})
    report = ["# τ²-bench 零售实测", "",
              "Hermes Agent 0.23.5 原生工具调用。" + "，".join(
                  f"{names[m]} 通过 {tot[m]:g}/{task_count}" for m in models) + "。", "",
              "| 任务 | 业务情境 | " + " | ".join(f"{names[m]} 官方得分" for m in models) + " |",
              "|---|---|" + "---:|" * len(models)]
    for t in plan["task_ids"]:
        cells = [f"[{rows[m,t]['reward']:.0f}]({m}/task-{t}/simulation.json)" for m in models]
        report.append(f"| {t} | {labels.get(t, t)} | " + " | ".join(cells) + " |")
    report += ["", f"官方 UserSimulator 使用预登记的 {plan['user_model']} 实时生成顾客回复。"
               f"temperature 为 {plan['temperature']}、seed 为 {plan['seed']}，每次回复上限 "
               f"{plan['max_tokens_per_response']} tokens，每场最多 {plan['max_steps']} 步和 {plan['max_errors']} 次错误。",
               "", f"全部 {len(rows)} 条正式轨迹均通过官方 EvaluationType.ALL 独立复算。"
               "COMMUNICATE 对没有登记沟通条目的任务默认给 1，具体条目见 simulation.json。", "",
               "[预登记](preregistration.json) · [逐题复算与 SHA-256](rescore.json) · "
               f"[官方固定版本](https://github.com/sierra-research/tau2-bench/tree/{plan['upstream_commit']})", ""]
    publish(archive / "report.md", "\n".join(report))
    write_json(root / "tau-finished.json", dict(completed_utc=now(), actual_n=len(rows),
        planned_n=len(plan["task_ids"]) * len(models), distinct_tasks=len(plan["task_ids"]),
        correct=tot, report=str(archive / "report.md"), rescore=str(archive / "rescore.json")))


def run(config):
    # POSIX 锁跨子进程传递；调度意外退出后，下一实例会等待在途任务结束。 / Share the lock with the active trial.
    root = config.run_dir
    archive = root / "tau2"
    plan = read(archive / "preregistration.json")
    with (archive / "scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as private:
        fcntl.flock(lock, fcntl.LOCK_EX)
        os.environ.update(HOME=private, TAU2_DATA_DIR=str(config.tau_root / "data"), MPLCONFIGDIR=private,
                          LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_TELEMETRY="False")
        os.chdir(private)
        driver = runpy.run_path(str(DRIVER))
        sys.addaudithook(driver["loopback_only"])
        sys.path.insert(0, str(config.tau_root / "src"))
        from tau2.run import load_tasks
        tasks = {t.id: t for t in load_tasks("retail")}
        models = {m.removesuffix("-tp"): read(root / m / "ready.json")["model"] for m in plan["agent_models"]}
        user = plan["user_model"].removesuffix("-tp")
        user_model = read(root / plan["user_model"] / "ready.json")["model"]
        services = {**models, user: user_model}
        cells = [(m, t) for t in plan["execution_order"] for m in models]
        rows = {}
        queue = []
        attempts = archive / "attempts"
        attempts.mkdir(exist_ok=True)
        for m, t in cells:
            dest = archive / m / ("task-" + t)
            if (dest / "summary.json").is_file() and (dest / "simulation.json").is_file():
                rows[m, t] = rescore(dest, tasks[t], models[m], user_model, plan)
                continue
            history = attempts / m / ("task-" + t)
            history.mkdir(parents=True, exist_ok=True)
            archive_partial(dest, history)
            # 上次退出可能恰在评分和发布之间。 / Recover a scored attempt even if publication was interrupted.
            for scored in sorted(history.glob("run-*/trial/summary.json")):
                rescore(scored.parent, tasks[t], models[m], user_model, plan)
                dest.parent.mkdir(exist_ok=True)
                scored.parent.rename(dest)
                rows[m, t] = rescore(dest, tasks[t], models[m], user_model, plan)
                break
            if (m, t) not in rows:
                queue.append((m, t))
        print(f"{now()} verified {len(rows)} scored, remaining {len(queue)}", flush=True)
        retry = {}
        while queue:
            m, t = queue.pop(0)
            dest = archive / m / ("task-" + t)
            dest.parent.mkdir(exist_ok=True)
            needed = {m, user}
            print(f"{now()} waiting for {', '.join(sorted(needed))} before {m}/{t}", flush=True)
            while not all(provider(config.ready_dir / name / "ready.json", services[name], driver["endpoint"]) for name in needed):
                time.sleep(10)
            history = attempts / m / ("task-" + t)
            attempt = Path(tempfile.mkdtemp(prefix="run-", dir=history))
            trial = attempt / "trial"
            cmd = [sys.executable, str(DRIVER), "--tau-root", str(config.tau_root), "--hermes-python", str(config.hermes_python),
                   "--agent-ready", str(config.ready_dir / m / "ready.json"), "--user-ready", str(config.ready_dir / user / "ready.json"),
                   "--task", t, "--output", str(trial)]
            print(f"{now()} running {m}/{t} in {attempt}", flush=True)
            with (attempt / "console.log").open("w") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),), start_new_session=True)
                try:
                    status = proc.wait(timeout=3600)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    status = proc.wait()
            write_json(attempt / "exit.json", {"utc": now(), "exit_code": status})
            if (trial / "summary.json").exists() and (trial / "simulation.json").exists():
                rescore(trial, tasks[t], models[m], user_model, plan)
                trial.rename(dest)
                dest.with_suffix(".log").symlink_to(attempt / "console.log")
                rows[m, t] = rescore(dest, tasks[t], models[m], user_model, plan)
                print(f"{now()} {m}/{t}: official reward {rows[m,t]['reward']}, {len(rows)}/{len(cells)}", flush=True)
            else:
                retry[m, t] = retry.get((m, t), 0) + 1
                print(f"{now()} {m}/{t} did not produce a complete score, retry after other cells", flush=True)
                if retry[m, t] < 3:
                    queue.append((m, t))
                time.sleep(10)
        if len(rows) != len(cells):
            raise RuntimeError(f"Scored {len(rows)}/{len(cells)}; preserved all incomplete attempts for diagnosis")
        finish(root, plan, rows, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ready-dir", type=Path, required=True)
    parser.add_argument("--tau-root", type=Path, required=True)
    parser.add_argument("--hermes-python", type=Path, required=True)
    args = parser.parse_args()
    for key in vars(args):
        setattr(args, key, getattr(args, key).absolute())
    run(args)
