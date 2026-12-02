"""Opt-in Hermes integration: SASE_HERMES_PYTHON=/path/to/hermes/venv/bin/python."""

import argparse
from contextlib import closing
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = "sase-hermes-integration"


def register(ctx):
    """Hermes discovers this file as the single synthetic tool in its temporary profile."""
    def page(args, **kwargs):
        number = args.get("page")
        total = int(os.environ["SASE_FIXTURE_PAGES"])
        if type(number) is not int or not 1 <= number <= total:
            return json.dumps({"error": "out_of_range"})
        return json.dumps({"page": number, "has_next": number < total,
                           "next_cursor": number + 1 if number < total else None,
                           "ids": ["rec-" + str(number)]})

    ctx.register_tool(name="sase_page", toolset="sase_fixture", handler=page,
                      schema={"name": "sase_page", "description": "Read a page of synthetic records.",
                              "parameters": {"type": "object", "properties": {"page": {"type": "integer"}},
                                             "required": ["page"]}})


class FixtureProvider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        turns = req["messages"]
        pages = [json.loads(m["content"]) for m in turns if m["role"] == "tool"]
        patches = [m["content"] for m in turns if m["role"] == "user" and
                   isinstance(m["content"], str) and m["content"].startswith("[SaSe ")]
        self.server.requests.append({"tools": [t["function"]["name"] for t in req.get("tools", [])],
                                     "patch_count": len(patches), "pages": [p["page"] for p in pages]})
        first = any("sase.goal=first" in str(m.get("content", "")) for m in turns if m["role"] == "user")
        message = {"role": "assistant", "content": ""}
        finish = "stop"
        if not pages or (not first and pages[-1]["has_next"]):
            number = 1 if not pages else pages[-1]["next_cursor"]
            message["tool_calls"] = [{"id": "page-" + str(number), "type": "function",
                                      "function": {"name": "sase_page", "arguments": json.dumps({"page": number})}}]
            finish = "tool_calls"
        else:
            message["content"] = json.dumps({"ids": [i for p in pages for i in p["ids"]]})
        base = dict(id="hermes-fixture", model="fixture", created=1)
        if req.get("stream"):
            for tool in message.get("tool_calls", []):
                tool["index"] = 0
            chunks = [dict(**base, object="chat.completion.chunk", choices=[
                dict(index=0, delta=delta, finish_reason=reason)]) for delta, reason in ((message, None), ({}, finish))]
            data = ("".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n").encode()
            mime = "text/event-stream"
        else:
            data = json.dumps(dict(**base, object="chat.completion", choices=[
                dict(index=0, message=message, finish_reason=finish)], usage=dict(
                    prompt_tokens=40, completion_tokens=12, total_tokens=52))).encode()
            mime = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_host():
    from hermes_cli.plugins import discover_plugins
    from hermes_cli.version_info import get_version_info
    from run_agent import AIAgent

    assert get_version_info().display_version == "0.23.5", get_version_info()
    discover_plugins()
    out = []
    for name, goal, total in (("continue", "all", 2), ("last", "all", 1), ("first", "first", 2)):
        os.environ["SASE_FIXTURE_PAGES"] = str(total)
        agent = AIAgent(base_url=os.environ["SASE_FIXTURE_URL"], api_key="loopback-fixture", provider="custom",
                        api_mode="chat_completions", model=os.environ["SASE_FIXTURE_MODEL"], platform="cli",
                        session_id="hermes-fixture-" + name, enabled_toolsets=["sase_fixture"],
                        max_iterations=4, max_tokens=512, skip_context_files=True, skip_memory=True, skip_background_review=True,
                        quiet_mode=True, save_trajectories=False)
        assert [t["function"]["name"] for t in agent.tools] == ["sase_page"], agent.tools
        request = "Read all available pages" if goal == "all" else "Read only the first page"
        prompt = f"sase.goal={goal}\n{request} with sase_page starting at page 1. Return only JSON with an ids array."
        result = agent.run_conversation(prompt, task_id=name,
            system_message="Use the supplied tool to answer the user's data request. Follow its scope and format.")
        messages = result["messages"]
        assert messages and "[SaSe " not in json.dumps(messages), "missing history or persistent patch"
        try:
            answer = json.loads(result.get("final_response") or "null")
        except ValueError:
            answer = None
        ids = answer.get("ids") if isinstance(answer, dict) and set(answer) == {"ids"} else None
        expected = ["rec-1", "rec-2"] if name == "continue" else ["rec-1"]
        pages, attempts = [], {}
        for message in messages:
            if message.get("role") == "assistant":
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    if function.get("name") == "sase_page":
                        try:
                            args = json.loads(function["arguments"])
                        except (KeyError, TypeError, ValueError):
                            args = {}
                        page = args.get("page") if isinstance(args, dict) else None
                        attempts[call.get("id")] = page if type(page) is int else None
            if message.get("role") == "tool":
                try:
                    data = json.loads(message.get("content", ""))
                except (TypeError, ValueError):
                    data = None
                page = data.get("page") if isinstance(data, dict) else None
                pages.append(page if type(page) is int else attempts.get(message.get("tool_call_id")))
        safe_ids = None
        if isinstance(ids, list) and all(isinstance(i, str) for i in ids):
            safe_ids = [i if re.fullmatch(r"rec-\d{1,5}", i) else "sha256:" + sha256(i.encode()).hexdigest()
                        for i in ids]
        out.append(dict(scenario=name, api_calls=result["api_calls"], page_requests=pages,
                        answer_ids=safe_ids,
                        answer_correct=isinstance(ids, list) and all(isinstance(i, str) for i in ids)
                        and sorted(ids) == expected, completed=bool(result.get("completed")),
                        host_failed=bool(result.get("failed") or result.get("interrupted"))))
        Path("answers.json").write_text(json.dumps(out, indent=2))
    if any(r["host_failed"] for r in out) or not any(r["page_requests"] for r in out):
        raise RuntimeError("Hermes did not complete the provider/tool smoke. Inspect answers.json and host.log.")


def setup_profile(work):
    plugins = work / "hermes" / "plugins"
    fixture = plugins / "sase-fixture"
    fixture.mkdir(parents=True)
    shutil.copy2(__file__, fixture / "__init__.py")
    (fixture / "plugin.yaml").write_text("name: sase-fixture\nversion: 1.0.0\n")
    shutil.copytree(ROOT / "plugins/hermes", plugins / "sase")
    (plugins.parent / "config.yaml").write_text(json.dumps({
        "plugins": {"enabled": ["sase", "sase-fixture"]},
        "tools": {"tool_search": {"enabled": "off", "defer": []}},
    }))


def launch(work, db, base_url, model):
    from sase.core import Core

    url = urlsplit(base_url)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1") or not url.port
            or url.username or url.password or url.query or url.fragment or url.path.rstrip("/") != "/v1"):
        raise ValueError("Use the explicit HTTP loopback host, port and /v1 path of the isolated model.")
    with closing(Core(str(db))) as core:
        version = core.handle(dict(v=1, op="import", workspace=WORKSPACE,
            content=(ROOT / "examples/paginate/SKILL.md").read_text()))["skill_version"]
        core.handle(dict(v=1, op="approve", workspace=WORKSPACE, skill_version=version))
    env = {"PATH": os.defpath, "PYTHONPATH": str(ROOT), "HERMES_HOME": str(work / "hermes"),
           "XDG_CONFIG_HOME": str(work / "config"), "XDG_CACHE_HOME": str(work / "cache"),
           "SASE_DB": str(db), "SASE_WORKSPACE": WORKSPACE, "SASE_FIXTURE_URL": base_url,
           "SASE_FIXTURE_MODEL": model}
    return subprocess.run([os.environ["SASE_HERMES_PYTHON"], __file__, "--host"], cwd=work,
                          env=env, capture_output=True, text=True, timeout=360)


@unittest.skipUnless(os.getenv("SASE_HERMES_PYTHON"), "set SASE_HERMES_PYTHON for pinned Hermes integration")
class HermesHostTest(unittest.TestCase):
    def test_plugin_with_loopback_provider(self):
        from sase.cli import doctor
        from sase.core import Core
        from sase.evaluation import cases

        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            setup_profile(work)
            db = work / "sase.sqlite3"
            task = next(t for t in cases(8147) if t["task_type"] == "all-more")
            pi = subprocess.run(["node", "scripts/eval-runner.mjs"], cwd=ROOT, capture_output=True,
                                check=True, text=True, timeout=40, input=json.dumps(dict(
                                    fixture=True, case=task, arm="gated", workspace=WORKSPACE, db=str(db),
                                    timeoutMs=20000)))
            pi_trial = json.loads(pi.stdout)
            self.assertIsNone(pi_trial["error"], pi_trial)
            self.assertEqual(pi_trial["tool_pages"], [1, 2])
            pi_ids = {d["decision_id"] for d in pi_trial["decisions"]}
            self.assertTrue(pi_ids)
            with closing(Core(str(db))) as core:
                before = [d for d in core.handle(dict(v=1, op="inspect", workspace=WORKSPACE))["decisions"]
                          if d["decision_id"] in pi_ids]
            self.assertTrue(any(r["location"] == "request_payload" for d in before for r in d["receipts"]))
            server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureProvider)
            server.requests = []
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                child = launch(work, db, f"http://127.0.0.1:{server.server_port}/v1", "fixture")
                self.assertEqual(child.returncode, 0, child.stdout[-3000:] + child.stderr[-6000:])
                with closing(Core(str(db))) as core:
                    records = core.handle(dict(v=1, op="inspect", workspace=WORKSPACE))["decisions"]
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
            outcomes = json.loads((work / "answers.json").read_text())
            self.assertTrue(all(r["answer_correct"] and r["completed"] for r in outcomes), outcomes)
            self.assertEqual([r["page_requests"] for r in outcomes], [[1, 2], [1], [1]])
            self.assertEqual([r["tools"] for r in server.requests], [["sase_page"]] * 7)
            self.assertEqual([r["patch_count"] for r in server.requests], [0, 1, 0, 0, 0, 0, 0])
            self.assertEqual([d for d in records if d["decision_id"] in pi_ids], before)
            session_ids = {sha256(("hermes-fixture-" + r["scenario"]).encode()).hexdigest() for r in outcomes}
            hermes = [d for d in records if d["branch"] == "hermes-root" and d["session"] in session_ids]
            self.assertTrue(pi_ids.isdisjoint(d["decision_id"] for d in hermes))
            self.assertEqual([d["reason"] for d in hermes],
                             ["unknown_state", "continue_pagination", "last_page", "unknown_state", "last_page",
                              "unknown_state", "first_page_only"])
            injected = [d for d in hermes if d["assignment"] == "inject"]
            self.assertEqual(len(injected), 1)
            self.assertEqual({r["location"] for r in injected[0]["receipts"]}, {"context", "request_payload"})
            hosts = {(h["name"], h["version"]) for h in doctor(db, WORKSPACE)["recorded_hosts"]}
            self.assertTrue({("hermes-agent", "0.23.5"), ("pi", "1.6.0")} <= hosts)


if __name__ == "__main__":
    if sys.argv[1:] == ["--host"]:
        # 只允许合成服务的本机连接。 / This integration can only connect to its loopback fixture.
        def local_connections(event, args):
            if event == "socket.connect" and isinstance(args[1], tuple) and args[1][0] not in ("127.0.0.1", "::1"):
                raise OSError("Hermes fixture forbids external connections")
            if event == "socket.getaddrinfo" and args[0] not in ("127.0.0.1", "::1", "localhost", None):
                raise OSError("Hermes fixture forbids external name resolution")
        sys.addaudithook(local_connections)
        run_host()
    elif sys.argv[1:2] == ["--live"]:
        parser = argparse.ArgumentParser(description="Run three synthetic paging tasks against a local model.")
        parser.add_argument("--live", action="store_true")
        parser.add_argument("--base-url", required=True)
        parser.add_argument("--model", required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        archive = args.output.resolve()
        archive.mkdir(mode=0o700, parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            setup_profile(work)
            db = work / "ledger.sqlite3"
            child = launch(work, db, args.base_url, args.model)
            (archive / "host.log").write_text(child.stdout + child.stderr)
            (archive / "exit-code.txt").write_text(str(child.returncode) + "\n")
            shutil.copy2(db, archive / db.name)
            for result in work.glob("answers.json"):
                shutil.copy2(result, archive / result.name)
            tracked = [ROOT / name for name in ("plugins/hermes/__init__.py", "plugins/hermes/plugin.yaml",
                        "examples/paginate/SKILL.md", "sase/core.py")] + [Path(__file__)]
            (archive / "manifest.json").write_text(json.dumps(dict(host="Hermes Agent v0.23.5",
                model=args.model, base_url=args.base_url, trials=3, max_iterations=4, max_output_tokens=512,
                files={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked}), indent=2))
            raise SystemExit(child.returncode)
    else:
        unittest.main()
