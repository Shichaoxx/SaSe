"""One official AppWorld dev task per JSONL process (requires appworld==0.1.3.post1)."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys


# 只注册业务应用的公开接口。 / Register only public APIs of the simulated apps.
APPS = {"supervisor", "amazon", "phone", "spotify", "gmail", "simple_note", "todoist", "splitwise", "venmo"}
EXCLUDED = {"signup", "delete_account", "send_password_reset_code", "reset_password",
            "send_verification_code", "verify_account"}


def dispatch(world, registry, req):
    tool, app, api = req.get("tool"), req.get("app"), req.get("api")
    if tool == "list" and app is None:
        return sorted(registry)
    if app not in registry:
        raise ValueError("Unknown app. Use list without an app to see available apps.")
    if tool == "list":
        return sorted(registry[app])
    if api not in registry[app]:
        raise ValueError("Unknown API. Use list with an app to see available APIs.")
    doc = registry[app][api]
    if tool == "describe":
        return {k: doc[k] for k in ("app_name", "api_name", "description", "parameters") if k in doc}
    if tool != "call":
        raise ValueError("Unknown tool. Choose list, describe, or call.")
    args = req.get("args", {})
    if not isinstance(args, dict) or set(args) - {p['name'] for p in doc['parameters']}:
        raise ValueError("Unexpected arguments. Use describe for this API's parameter names.")
    # 只调用预注册的函数，参数始终为 JSON。 / Dispatch JSON arguments to a registered function only.
    return world.apis[app][api](**args)


def run(cfg, emit):
    from appworld import AppWorld, load_task_ids
    from appworld.evaluator import evaluate_task

    if cfg.task_id not in load_task_ids(cfg.split):
        raise ValueError("Task must be in the requested official split.")
    with AppWorld(task_id=cfg.task_id, experiment_name="run", load_ground_truth=False,
                  random_seed=100, raise_on_extra_parameters=True) as world:
        registry = {app: {api: doc for api, doc in world.task.api_docs[app].items()
                          if api in world.apis[app] and api not in EXCLUDED}
                    for app in sorted(APPS & set(world.apis))}
        user = world.task.supervisor
        emit({"type": "ready", "task_id": cfg.task_id, "instruction": world.task.instruction,
              "supervisor": {k: user[k] for k in ("first_name", "last_name", "email", "phone_number")},
              "datetime": world.task.datetime.isoformat(), "tools": ["list", "describe", "call"]})
        for line in sys.stdin:
            req_id = None
            try:
                req = json.loads(line)
                req_id = req["id"]
                if req.get("tool") == "finish":
                    # 固定空语句将状态写到官方输出目录。 / A fixed no-op flushes state to the official output.
                    world.execute("pass")
                    break
                result = dispatch(world, registry, req)
                emit({"id": req_id, "ok": True, "result": result})
            except Exception as error:
                emit({"id": req_id, "ok": False, "error": str(error)[:1600]})
        else:
            return
    # 模型交互结束后，再访问任务评分器。 / Load the official grader after closing the agent's world.
    tracker = evaluate_task(cfg.task_id, experiment_name="run", save_report=True)
    metrics = {"task_id": cfg.task_id, "success": tracker.success, "num_tests": tracker.num_tests,
               "pass_count": tracker.pass_count, "fail_count": tracker.fail_count}
    (cfg.output / "score.json").write_text(json.dumps(metrics, indent=2) + "\n")
    emit({"id": req_id, "ok": True, "result": metrics})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--split", choices=("train", "dev"), default="dev")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    cfg = parser.parse_args()
    cfg.output = cfg.output.resolve()
    cfg.data = cfg.data.resolve(strict=True)
    os.umask(0o077)
    cfg.output.mkdir(parents=True, exist_ok=False)
    (cfg.output / "data").symlink_to(cfg.data, target_is_directory=True)
    os.environ.update(APPWORLD_ROOT=str(cfg.output), APPWORLD_CACHE=str(cfg.output / ".cache"),
                      IPYTHONDIR=str(cfg.output / ".ipython"))
    transport = sys.stdout
    def emit(message):
        print(json.dumps(message, ensure_ascii=False), file=transport, flush=True)
    with redirect_stdout(sys.stderr):
        run(cfg, emit)


if __name__ == "__main__":
    main()
