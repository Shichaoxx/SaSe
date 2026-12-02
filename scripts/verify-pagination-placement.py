"""Run the real Pi and Hermes plugins against a local provider and retain unchanged request bodies."""

import argparse
from contextlib import closing
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sase.core import Core, parse_skill
from sase.evaluate import write_json
from sase.evaluation import cases, score


def digest(raw):
    return sha256(raw if isinstance(raw, bytes) else raw.encode()).hexdigest()


def run_trial(folder, service, host, task):
    folder.mkdir()
    workspace = f"placement-{host}-{task['task_id']}"
    wire = []
    opener = build_opener(ProxyHandler({}))
    base = service["endpoint"].rstrip("/")
    origin = base[:-3]

    class Recorder(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def relay(self, req, event=None):
            try:
                response = opener.open(req, timeout=480)
            except HTTPError as exc:
                response = exc
            with response:
                data = response.read()
                if event is not None:
                    event["status"] = response.status
                self.send_response(response.status)
                self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def do_GET(self):
            if self.path in {"/v1/models", "/props", "/v1/props"}:
                self.relay(Request(origin + self.path))
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            path = folder / f"request-{len(wire) + 1}.json"
            path.write_bytes(raw)
            event = dict(file=path.name, sha256=digest(raw))
            wire.append(event)
            # 逐字节转发；不经 JSON 编解码或角色调整。 / Forward exactly the captured bytes.
            self.relay(Request(base + "/chat/completions", data=raw, headers={"Content-Type": "application/json"}), event)

    with tempfile.TemporaryDirectory(prefix="sase-plugin-live-") as tmp:
        db = Path(tmp) / "ledger.sqlite3"
        with HTTPServer(("127.0.0.1", 0), Recorder) as recorder:
            worker = Thread(target=recorder.serve_forever, daemon=True)
            worker.start()
            cfg = dict(arm="catalog_dynamic", injectionPlacement="system", model=service["model"], case=task,
                       baseUrl=f"http://127.0.0.1:{recorder.server_port}/v1", db=str(db), workspace=workspace,
                       timeoutMs=540000, coreTimeoutMs=2000, maxModelCalls=6, maxTokens=768, contextWindow=65536)
            cmd = (["node", "scripts/eval-runner.mjs"] if host == "pi"
                   else [os.environ["SASE_HERMES_PYTHON"], "scripts/hermes-eval.py"])
            try:
                result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, input=json.dumps(cfg), timeout=570)
            finally:
                recorder.shutdown()
                worker.join()
        (folder / "host.stderr").write_text(result.stderr)
        (folder / "host.stdout").write_text(result.stdout)
        result.check_returncode()
        row = json.loads(result.stdout)
        write_json(folder / "wire.json", wire)
        with closing(sqlite3.connect(db)) as src, closing(sqlite3.connect(folder / "ledger.sqlite3")) as dest:
            src.backup(dest)
        with closing(Core(str(db))) as core:
            decisions = core.handle(dict(v=1, op="inspect", workspace=workspace))["decisions"]
        if row["error"] or len(wire) != row["model_calls"] or any(e.get("status") != 200 for e in wire):
            raise RuntimeError(f"Unverified host/provider trial: {folder}")
        chosen, = [d for d in decisions if d["assignment"] == "inject"]
        skill = chosen["state"]["selected_skill"]
        doc = (ROOT / "examples/catalog" / skill / "SKILL.md").read_text()
        name, approved_body = parse_skill(doc)
        expected_version = name + "@" + digest(doc)
        with closing(sqlite3.connect(db)) as conn:
            active, = conn.execute("SELECT version FROM active WHERE workspace=? AND name=?", (workspace, name)).fetchone()
        if not (active == chosen["skill_version"] == expected_version and chosen["patch"] ==
                f"[SaSe {chosen['decision_id']} {active}]\n{approved_body}"):
            raise RuntimeError("Decision and approved skill do not match")
        patch = chosen["patch"]
        observed = []
        for i, event in enumerate(wire, 1):
            body = json.loads((folder / event["file"]).read_bytes())
            msgs = body["messages"]
            roles = [m["role"] for m in msgs]
            if roles[0] != "system" or roles.count("system") != 1:
                raise RuntimeError("Missing unique system message")
            count = json.dumps(body, ensure_ascii=False).count(chosen["decision_id"])
            present = msgs[0]["content"].endswith("\n\n" + patch)
            if count != int(i == 2) or present != (i == 2):
                raise RuntimeError(f"Unexpected skill placement or lifetime on request {i}")
            observed.append(dict(**event, roles=roles, patch_role="system" if present else None))
        receipts = chosen["receipts"]
        locations = {r["location"] for r in receipts if r.get("role") == "system" and r.get("patch_sha256") == digest(patch)}
        if locations != {"context", "request_payload"}:
            raise RuntimeError("Host receipts do not corroborate the wire trace")
        record = dict(host=host, task=task, row=row, strict=score(task, row)["success"], selected=skill,
                      decision_id=chosen["decision_id"], skill_version=active, body_sha256=digest(approved_body),
                      patch_sha256=digest(patch), wire=observed, receipts=receipts)
        write_json(folder / "verified.json", record)
        print(host, task["task_type"], row["first_page_next_action"], record["strict"], flush=True)
        return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--service", type=Path, required=True, help="ready.json from the local model provider")
    p.add_argument("--output", type=Path, required=True, help="new verification directory")
    p.add_argument("--seed", type=int, default=120248)
    args = p.parse_args()
    service = json.loads(args.service.read_text())
    url = urlsplit(service["endpoint"])
    if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"} or not url.port
            or url.username or url.password or url.query or url.fragment or url.path.rstrip("/") != "/v1"):
        p.error("Expected an explicit local HTTP /v1 service")
    out = args.output.resolve()
    out.mkdir(parents=True)
    tasks = [t for t in cases(args.seed) if t["task_type"] in ("all-more", "first-more")]
    sources = ["plugins/pi/index.ts", "plugins/pi/client.mjs", "plugins/pi/first-page.mjs", "plugins/hermes/__init__.py",
               "plugins/hermes/plugin.yaml", "sase/core.py", "scripts/eval-runner.mjs", "scripts/eval-page.ts",
               "scripts/hermes-eval.py", "scripts/answer-diagnostics.mjs", "sase/evaluation.py", "package-lock.json",
               "scripts/verify-pagination-placement.py", *[f"examples/catalog/paginate-{s}/SKILL.md" for s in ("stop", "continue")]]
    for path in sources:
        target = out / "source" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    write_json(out / "plan.json", dict(tasks=tasks, seed=args.seed, arm="catalog_dynamic", placement="system",
              hosts=["pi", "hermes"], max_calls=6, service=service, source={p:digest((out/"source"/p).read_bytes()) for p in sources}))
    results = [run_trial(out / f"{h}-{t['task_type']}", service, h, t) for h in ("pi", "hermes") for t in tasks]
    lines = ["# Pi 与 Hermes 原生系统技能投递复验", "", f"{service['model']}，任务 seed {args.seed}。"
             "两宿主使用同一对首页数据，预算每题六次调用。被动回环代理把原始请求逐字节转发给推理服务。", "",
             "| 宿主 | 任务 | 已选择技能 | 首页后动作 | 严格成功 | 实际系统投递调用 |", "|---|---|---|---|---|---|"]
    for r in results:
        calls = len(r["wire"])
        lines.append(f"| {r['host']} | {r['task']['task_type']} | {r['selected']} | {r['row']['first_page_next_action']} | "
                     f"{int(r['strict'])} | 第 2 次（共 {calls} 次） |")
    lines.extend(["", "每个逐题目录含原始出站请求、账本与 verified.json。后者记录服务响应码、请求和完整技能的 SHA-256。"
                  "这些观测验证插件入口与技能生命周期；每个宿主仅两道题。", ""])
    (out / "report.md").write_text("\n".join(lines))
    write_json(out / "completed.json", dict(trials=len(results), strict_success=sum(r["strict"] for r in results),
               verified_exposures=len(results), http_200=sum(len(r["wire"]) for r in results)))


if __name__ == "__main__":
    main()
