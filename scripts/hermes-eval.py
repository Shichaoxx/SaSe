"""Run a single matched pagination trial, or serve JSON Lines with --jsonl (Linux, Hermes 0.23.5)."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sase.core import Core

SYSTEM = "Use the supplied tool to answer the user's data request. Follow the requested scope and output format."
PAGE_SCHEMA = {"name": "sase_page", "description": "Retrieve records by page. Start at page 1. A next_cursor, when present, is the page number for the next request.",
               "parameters": {"type": "object", "properties": {"page": {"type": "integer", "minimum": 1,
                   "description": "Page number to read."}}, "required": ["page"]}}
POLICIES = ("catalog_fixed", "catalog_static", "catalog_dynamic")
ANALYZE = """
import {readFileSync} from 'node:fs';
import {analyzeAnswer} from './scripts/answer-diagnostics.mjs';
const [text, task] = JSON.parse(readFileSync(0, 'utf8'));
console.log(JSON.stringify(analyzeAnswer({role:'assistant', content:[{type:'text', text}], stopReason:'stop'}, task)));
"""


def empty_row(cfg):
    return dict(task_id=cfg["case"]["task_id"], arm=cfg["arm"], final_ids=None, tool_pages=[],
                first_page_next_action="unknown", first_reply_tool_count=None, parallel_tool_batches=[],
                answer_diagnostics=None, budget_exhausted=None, termination_reason=None, total_tokens=None,
                usage=None, model_calls=0, trace_ref=None, decisions=[], error=None)


def model_args(call):
    fn = call.get("function") or {}
    try:
        args = json.loads(fn.get("arguments", ""))
    except (TypeError, ValueError, RecursionError):
        args = None
    n = args.get("page") if fn.get("name") == "sase_page" and isinstance(args, dict) else None
    return n if type(n) is int else None


class Trial:
    """Collect only this child's native host observations and the model-facing test tool."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.replies = []
        self.exhausted = False
        self.agent = None
        self.first_tool = None
        self.first_has_next = None
        self.next_action = "unknown"

    def page(self, args, **kwargs):
        n = args.get("page")
        pages = self.cfg["case"]["pages"]
        if type(n) is not int or n < 1 or n > len(pages):
            return "Page does not exist."
        return json.dumps(dict(page=n, ids=pages[n - 1], next_cursor=n + 1 if n < len(pages) else None),
                          separators=(",", ":"))

    def request(self, request, api_call_count, **kwargs):
        messages = request["messages"]
        # 和 Pi 使用同一系统指令，保留真实 agent 的工具往返与 SaSe 的临时补丁。 / Match Pi's system prompt.
        normalized = [{"role": "system", "content": SYSTEM}, *(m for m in messages if m["role"] != "system")]
        if api_call_count == 2 and len(self.replies) == 1:
            # 只在首页调用紧邻下一请求时观察结果。 / Require the original call and its single result.
            preceding = self.replies[0]["calls"]
            if len(preceding) == 1 and model_args(preceding[0]) == 1:
                tails = [m for m in messages if m.get("role") == "tool"]
                assistants = [m for m in messages if m.get("role") == "assistant"]
                wire_calls = assistants[0].get("tool_calls") if len(assistants) == 1 else None
                expected_id = preceding[0]["id"]
                # Hermes 对 Mistral 出站消息成对转换工具 ID。 / Join using Hermes' wire-side ID on Mistral routes.
                from agent.transports.chat_completions import _mistral_tool_id, _route_requires_mistral_tool_ids
                if isinstance(expected_id, str) and _route_requires_mistral_tool_ids(
                        "custom", self.cfg["model"], self.cfg["baseUrl"]):
                    expected_id = _mistral_tool_id(expected_id)
                if (isinstance(expected_id, str) and expected_id and isinstance(wire_calls, list)
                        and len(wire_calls) == 1 and model_args(wire_calls[0]) == 1
                        and wire_calls[0].get("id") == expected_id and len(tails) == 1
                        and tails[0].get("tool_call_id") == expected_id):
                    try:
                        data = json.loads(tails[0]["content"])
                    except (ValueError, TypeError, RecursionError):
                        data = None
                    if (isinstance(data, dict) and type(data.get("page")) is int and data["page"] == 1
                            and "next_cursor" in data and (data["next_cursor"] is None or
                            type(data["next_cursor"]) is int and data["next_cursor"] == 2)):
                        self.first_tool = sha256(expected_id.encode()).hexdigest()
                        self.first_has_next = data["next_cursor"] is not None
        return {"request": {**request, "messages": normalized, "temperature": 0}, "source": "sase-eval"}

    def response(self, assistant_message, finish_reason, usage, **kwargs):
        calls = [dict(id=c.id, function=dict(name=c.function.name, arguments=c.function.arguments))
                 for c in (assistant_message.tool_calls or [])]
        self.replies.append(dict(calls=calls, reason=finish_reason, content=assistant_message.content or "", usage=usage))
        if len(self.replies) >= self.cfg["maxModelCalls"] and calls:
            self.exhausted = True
            # 末次包含工具调用时，在执行前结束此轮。 / Charge the last reply, then stop before its tools run.
            self.agent.interrupt(hard_cancel=True, tool_reason="model_call_budget")

    def block_spent(self, **kwargs):
        if self.exhausted:
            return {"action": "block", "message": "Model call budget exhausted."}

    def finish(self, row, result, node):
        replies = self.replies
        row["model_calls"] = len(replies)
        row["first_reply_tool_count"] = len(replies[0]["calls"]) if replies else None
        row["parallel_tool_batches"] = [{"model_call": i, "size": len(r["calls"])}
                                        for i, r in enumerate(replies, 1) if len(r["calls"]) > 1]
        if self.first_tool and len(replies) > 1:
            second = replies[1]
            calls = second["calls"]
            if second["reason"] == "length":
                self.next_action = "output_limit"
            elif second["reason"] in ("stop", "tool_calls"):
                self.next_action = ("next_page" if len(calls) == 1 and model_args(calls[0]) == 2 else
                                    "other_tools" if calls else "stop" if second["reason"] == "stop" else "unknown")
            if self.next_action in ("next_page", "stop", "other_tools"):
                row["first_page_next_action"] = self.next_action
        # 仅最后预算回合会被阻止执行。 / Omit suppressed tool callbacks when the final reply reached budget.
        spent_ids = {c["id"] for c in replies[-1]["calls"]} if self.exhausted else set()
        attempted = {}
        for message in result.get("messages", []):
            if message.get("role") == "assistant":
                attempted = {c.get("id"): model_args(c) for c in message.get("tool_calls") or []}
            if message.get("role") != "tool" or message.get("tool_call_id") in spent_ids:
                continue
            requested = attempted.get(message.get("tool_call_id"))
            try:
                page = json.loads(message.get("content", "")).get("page")
            except (ValueError, TypeError, AttributeError, RecursionError):
                page = None
            outside = type(requested) is int and not 1 <= requested <= len(self.cfg["case"]["pages"])
            row["tool_pages"].append(page if type(page) is int else requested if outside else None)
        if len(replies) > self.cfg["maxModelCalls"]:
            row["error"] = "model_call_budget_violation"
        elif not self.exhausted and (not replies or result.get("failed") or result.get("interrupted")):
            row["error"] = "provider_error" if result.get("failed") or not replies else "runtime_error"
        else:
            row["budget_exhausted"] = self.exhausted
            row["termination_reason"] = ("model_call_budget" if self.exhausted else
                                        "output_limit" if replies[-1]["reason"] == "length" else "completed")
            if not self.exhausted and not replies[-1]["calls"]:
                scoring = subprocess.run([node, "--input-type=module", "-e", ANALYZE], cwd=ROOT, check=True,
                    text=True, capture_output=True, input=json.dumps([replies[-1]["content"], self.cfg["case"]]))
                row.update(json.loads(scoring.stdout))
            if all(r["usage"] and r["usage"].get("total_tokens", 0) > 0 for r in replies):
                buckets = dict(input="input_tokens", output="output_tokens", cacheRead="cache_read_tokens",
                               cacheWrite="cache_write_tokens", totalTokens="total_tokens")
                row["usage"] = {k: sum(r["usage"].get(f, 0) for r in replies) for k, f in buckets.items()}
                row["total_tokens"] = row["usage"]["totalTokens"]


def register(ctx):
    """Entry point discovered as the evaluation-only Hermes plugin."""
    ctx.register_tool(name="sase_page", toolset="sase_fixture", handler=trial.page, schema=PAGE_SCHEMA)
    ctx.register_middleware("llm_request", trial.request)
    ctx.register_hook("post_api_request", trial.response)
    ctx.register_hook("pre_tool_call", trial.block_spent)


def prepare_profile(profile, treated):
    fixture = profile / "plugins" / "sase-fixture"
    fixture.mkdir(parents=True)
    (fixture / "__init__.py").write_text("from __main__ import register\n", encoding="utf-8")
    (fixture / "plugin.yaml").write_text("name: sase-fixture\nversion: 1.0.0\n")
    enabled = ["sase-fixture"]
    if treated:
        shutil.copytree(ROOT / "plugins/hermes", profile / "plugins/sase", ignore=shutil.ignore_patterns("__pycache__"))
        # 固定评测的系统提示先生成，随后实际插件才能附加技能。 / Normalize the fixture prompt before SaSe runs.
        with (profile / "plugins/sase/plugin.yaml").open("a") as manifest:
            manifest.write("\nrequires_plugins: [sase-fixture]\n")
        enabled.append("sase")
    (profile / "config.yaml").write_text(json.dumps({"plugins": {"enabled": enabled},
        "tools": {"tool_search": {"enabled": "off", "defer": []}}}))


def run(cfg, node):
    from hermes_cli.plugins import discover_plugins
    from run_agent import AIAgent

    row = empty_row(cfg)
    arm, workspace = cfg["arm"], cfg["workspace"]
    treated = arm != "native"
    db = Path(cfg["db"])
    os.environ.update(SASE_DB=str(db), SASE_WORKSPACE=workspace)
    if treated:
        os.environ["SASE_EVAL_POLICY"] = arm
        os.environ["SASE_INJECTION_PLACEMENT"] = cfg.get("injectionPlacement", "user")
        db.parent.mkdir(parents=True, exist_ok=True)
        with closing(Core(str(db))) as core:
            versions = []
            for name in ("paginate-continue", "paginate-stop"):
                frozen = cfg.get("catalogSkills", {}).get(name)
                if "catalogSkills" in cfg and (not isinstance(frozen, dict) or not frozen.get("path")
                                                or not frozen.get("skill_version")):
                    return {**row, "error": "invalid_catalog_snapshot"}
                doc = Path(frozen["path"]) if frozen else ROOT / "examples/catalog" / name / "SKILL.md"
                version = core.handle(dict(v=1, op="import", workspace=workspace, content=doc.read_text()))["skill_version"]
                if not version.startswith(name + "@") or (frozen and version != frozen["skill_version"]):
                    return {**row, "error": "skill_version_mismatch"}
                versions.append(version)
            for version in versions:
                core.handle(dict(v=1, op="approve", workspace=workspace, skill_version=version))
        row["trace_ref"] = workspace
    session = "hermes-eval-" + uuid4().hex
    global trial
    trial = Trial(cfg)
    discover_plugins(force=True)
    agent = AIAgent(base_url=cfg["baseUrl"], api_key="loopback-fixture", provider="custom", api_mode="chat_completions",
                    model=cfg["model"], platform="cli", session_id=session, enabled_toolsets=["sase_fixture"],
                    max_iterations=cfg["maxModelCalls"] + 1, max_tokens=768, skip_context_files=True, skip_memory=True,
                    skip_background_review=True, quiet_mode=True, save_trajectories=False)
    trial.agent = agent
    if [f["function"]["name"] for f in agent.tools] != ["sase_page"]:
        raise RuntimeError("Unexpected tool inventory")
    result = agent.run_conversation(cfg["case"]["prompt"], task_id=cfg["case"]["task_id"], system_message=SYSTEM)
    trial.finish(row, result, node)
    if treated:
        with closing(Core(str(db))) as core:
            records = core.handle(dict(v=1, op="inspect", workspace=workspace))["decisions"]
        for d in records:
            if d["session"] != sha256(session.encode()).hexdigest() or d["branch"] != "hermes-root":
                continue
            entry = {k: d[k] for k in ("decision_id", "assignment", "exposure_status", "reason",
                     "policy_version", "skill_version")}
            entry.update(goal=d["state"]["goal"], has_next=d["state"]["has_next"], eligibility=d["eligibility"],
                         selected_skill=d["state"].get("selected_skill"), catalog_candidates=d["state"].get("catalog_candidates"),
                         receipt_locations=[r["location"] for r in d["receipts"]])
            if d["eligibility"]:
                entry["next_action"] = (trial.next_action if d["state"]["as_of_seq"] == 2 and
                    d["state"]["tool_call_id"] == trial.first_tool and d["state"]["has_next"] == trial.first_has_next
                    else "unknown")
            row["decisions"].append(entry)
    return row


def worker(profile, node, channel):
    # 第三方日志走 stderr，stdout 专供 JSONL。 / Keep Hermes console output outside the result stream.
    os.dup2(2, 1)
    os.environ["HERMES_HOME"] = str(profile)
    from hermes_cli.version_info import get_version_info
    if get_version_info().display_version != "0.23.5":
        raise RuntimeError("This benchmark was calibrated on Hermes Agent 0.23.5")
    while (cfg := channel.recv()) is not None:
        try:
            with tempfile.TemporaryDirectory() as work:
                os.chdir(work)
                try:
                    row = run(cfg, node)
                finally:
                    os.chdir(profile)
        except Exception as exc:
            print(f"Hermes trial failed ({type(exc).__name__}): {exc}", file=sys.stderr, flush=True)
            row = {**empty_row(cfg), "error": "runtime_error"}
        channel.send(row)


def close_worker(pair):
    proc, channel = pair
    if proc.is_alive():
        try:
            channel.send(None)
        except (BrokenPipeError, EOFError):
            pass
    channel.close()
    proc.join(0.5)
    if proc.is_alive():
        proc.kill()
        proc.join()


def local_only(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple) and args[1][0] not in ("127.0.0.1", "::1"):
        raise OSError("The Hermes evaluation only allows a loopback model")
    if event == "socket.getaddrinfo" and args[0] not in ("127.0.0.1", "::1", "localhost", None):
        raise OSError("The Hermes evaluation only allows loopback name resolution")


def evaluate(cfg, profiles, node, seen, workers):
    task = cfg["case"]
    limit = cfg.setdefault("maxModelCalls", 6)
    timeout = cfg.get("timeoutMs", 120000)
    url = urlsplit(cfg["baseUrl"])
    if (cfg["arm"] not in ("native", *POLICIES) or not isinstance(cfg["workspace"], str) or not cfg["workspace"]
            or cfg.get("injectionPlacement", "user") not in ("user", "system")
            or not isinstance(cfg["model"], str) or not cfg["model"] or not task.get("task_id")
            or not isinstance(task["prompt"], str) or task.get("goal") not in ("first", "all")
            or not isinstance(task["pages"], list) or not task["pages"]
            or not all(isinstance(p, list) and all(isinstance(i, str) for i in p) for p in task["pages"])
            or type(limit) is not int or limit < 1 or type(timeout) is not int or timeout < 1
            or url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1") or not url.port
            or url.username or url.password or url.query or url.fragment or url.path.rstrip("/") != "/v1"):
        raise ValueError("Invalid Hermes eval input or loopback endpoint")
    scope = (cfg["db"], cfg["workspace"])
    if scope in seen:
        raise ValueError("Use a distinct workspace for each trial")
    seen.add(scope)
    # Native 和 SaSe 各自独享进程，逐题重建 agent 与插件绑定。 / Keep two warm profiles; isolate each trial's agent.
    treated = cfg["arm"] != "native"
    if treated not in workers:
        ctx = multiprocessing.get_context("fork")
        channel, child_channel = ctx.Pipe()
        proc = ctx.Process(target=worker, args=(profiles[treated], node, child_channel), daemon=True)
        proc.start()
        child_channel.close()
        workers[treated] = (proc, channel)
    proc, channel = workers[treated]
    try:
        channel.send(cfg)
        if channel.poll(timeout / 1000):
            return channel.recv()
        error = "timeout"
    except (EOFError, BrokenPipeError):
        error = "runtime_error"
    close_worker(workers.pop(treated))
    return {**empty_row(cfg), "error": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", action="store_true")
    args = parser.parse_args()
    cwd = Path.cwd()
    node = shutil.which("node")
    if not node:
        parser.error("Node is required for the shared Pi/Hermes answer grader")
    with tempfile.TemporaryDirectory(prefix="sase-hermes-eval-") as temp:
        root = Path(temp)
        profiles = [root / "native", root / "treated"]
        for treated, profile in enumerate(profiles):
            prepare_profile(profile, treated)
        # 先隔离宿主再导入 Hermes。 / Preload Hermes without inherited credentials, user config or memory.
        os.environ.clear()
        os.environ.update(PATH=os.defpath, HOME=str(root), HERMES_HOME=str(root / "preload"),
                          XDG_CONFIG_HOME=str(root / "xdg-config"), XDG_CACHE_HOME=str(root / "xdg-cache"))
        sys.addaudithook(local_only)
        os.chdir(root)
        seen, workers = set(), {}
        try:
            for line in sys.stdin if args.jsonl else [sys.stdin.read()]:
                cfg = json.loads(line)
                cfg["db"] = str((cwd / cfg["db"]).resolve())
                for frozen in (cfg.get("catalogSkills") or {}).values():
                    if isinstance(frozen, dict) and frozen.get("path"):
                        frozen["path"] = str((cwd / frozen["path"]).resolve())
                try:
                    row = evaluate(cfg, profiles, node, seen, workers)
                except (ValueError, KeyError, TypeError) as exc:
                    print(f"Invalid trial: {exc}", file=sys.stderr)
                    row = {**empty_row(cfg), "error": "setup_error"}
                print(json.dumps(row, separators=(",", ":")), flush=True)
        finally:
            for pair in workers.values():
                close_worker(pair)


if __name__ == "__main__":
    main()
