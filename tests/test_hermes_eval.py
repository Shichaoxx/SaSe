"""Observe all four arms, per-request tool batches and budget boundaries in a real optional Hermes runtime."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest

from sase.evaluation import cases


ROOT = Path(__file__).resolve().parents[1]


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(req)
        history = req["messages"]
        prompt = next(m["content"] for m in history if m["role"] == "user")
        records = [json.loads(m["content"]) for m in history if m["role"] == "tool"]
        pages = []
        if not records:
            pages = [1, 2] if self.server.parallel_prompt == prompt else [1]
        elif records[-1]["next_cursor"] and "sase.goal=all" in prompt:
            pages = [records[-1]["next_cursor"]]
        msg = {"role": "assistant", "content": ""}
        if pages:
            msg["tool_calls"] = [{"id": f"call-{p}", "type": "function", "function": {"name": "sase_page",
                                 "arguments": json.dumps({"page": p})}} for p in pages]
        else:
            msg["content"] = json.dumps({"ids": [i for page in records for i in page["ids"]]})
        finish = "tool_calls" if pages else "stop"
        base = dict(id="eval", model="fixture", created=1)
        if req.get("stream"):
            for i, call in enumerate(msg.get("tool_calls", [])):
                call["index"] = i
            data = "".join("data: " + json.dumps({**base, "object": "chat.completion.chunk", "choices":
                         [{"index": 0, "delta": d, "finish_reason": f}]}) + "\n\n"
                         for d, f in ((msg, None), ({}, finish))) + "data: [DONE]\n\n"
            mime = "text/event-stream"
        else:
            data = json.dumps({**base, "object": "chat.completion", "choices":
                              [{"index": 0, "message": msg, "finish_reason": finish}],
                               "usage": {"prompt_tokens": 33, "completion_tokens": 4, "total_tokens": 37}})
            mime = "application/json"
        data = data.encode()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@unittest.skipUnless(os.getenv("SASE_HERMES_PYTHON"), "set SASE_HERMES_PYTHON to run real Hermes")
class HermesEvaluation(unittest.TestCase):
    def test_matched_catalog_arms_and_budget(self):
        tasks = {t["task_type"]: t for t in cases(127)}
        parallel = {**tasks["all-more"], "prompt": tasks["all-more"]["prompt"] + "\nParallel fixture."}
        server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        server.requests, server.parallel_prompt = [], parallel["prompt"]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfgs = []
                for arm, task, budget in [
                    ("native", tasks["all-more"], 6), ("catalog_fixed", tasks["first-more"], 6),
                    ("catalog_static", tasks["all-last"], 6), ("catalog_dynamic", tasks["all-last"], 6),
                    ("catalog_dynamic", parallel, 6), ("native", tasks["all-more"], 1)]:
                    cfgs.append(dict(case=task, arm=arm, workspace="trial-" + str(len(cfgs)), db=tmp + "/ledger.sqlite3",
                                     model="fixture", baseUrl=f"http://127.0.0.1:{server.server_port}/v1",
                                     maxModelCalls=budget, timeoutMs=90000))
                cfgs[0]["model"] = cfgs[3]["model"] = "mistral-fixture"
                cfgs[3]["injectionPlacement"] = "system"
                completed = subprocess.run([os.environ["SASE_HERMES_PYTHON"], "scripts/hermes-eval.py", "--jsonl"],
                    cwd=ROOT, check=True, input="".join(json.dumps(cfg) + "\n" for cfg in cfgs), text=True,
                    capture_output=True, timeout=180)
                rows = [json.loads(line) for line in completed.stdout.splitlines()]
                self.assertEqual([r["error"] for r in rows], [None] * 6, completed.stderr[-5000:])
                self.assertEqual([r["model_calls"] for r in rows], [3, 2, 2, 2, 2, 1])
                self.assertEqual([r["tool_pages"] for r in rows], [[1, 2], [1], [1], [1], [1, 2], []])
                self.assertEqual([r["first_page_next_action"] for r in rows],
                                 ["next_page", "stop", "stop", "stop", "unknown", "unknown"])
                self.assertEqual(rows[-1]["termination_reason"], "model_call_budget")
                self.assertIsNone(rows[-1]["final_ids"])
                self.assertEqual(rows[4]["parallel_tool_batches"], [{"model_call": 1, "size": 2}])
                self.assertFalse(any(d["assignment"] == "inject" for d in rows[4]["decisions"]))
                self.assertTrue(all(r["answer_diagnostics"]["format"] == "strict_json" for r in rows[:-1]))
                self.assertEqual([r["decisions"] for r in [rows[0], rows[-1]]], [[], []])
                selected = [next(d for d in row["decisions"] if d["assignment"] == "inject") for row in rows[1:4]]
                self.assertEqual([d["selected_skill"] for d in selected],
                                 ["paginate-continue", "paginate-continue", "paginate-stop"])
                self.assertTrue(all(d["receipt_locations"] == ["context", "request_payload"] for d in selected))
                self.assertEqual(selected[2]["next_action"], "stop")
                self.assertEqual(len(server.requests), sum(r["model_calls"] for r in rows))
                offset = 0
                for cfg, row in zip(cfgs, rows):
                    requests = server.requests[offset:offset + row["model_calls"]]
                    offset += row["model_calls"]
                    for number, req in enumerate(requests, start=1):
                        system = req["messages"][0]
                        base = "Use the supplied tool to answer the user's data request. Follow the requested scope and output format."
                        if cfg.get("injectionPlacement") == "system" and number == 2:
                            self.assertTrue(system["content"].startswith(base + "\n\n[SaSe "))
                            self.assertIn("paginate-stop@", system["content"])
                            self.assertEqual(sum(m["role"] == "user" for m in req["messages"]), 1)
                        else:
                            self.assertEqual(system, {"role": "system", "content": base})
                        self.assertEqual(req["messages"][1]["content"], cfg["case"]["prompt"])
                        self.assertEqual([f["function"]["name"] for f in req["tools"]], ["sase_page"])
                        self.assertEqual(req["temperature"], 0)
                        for m in req["messages"]:
                            if m["role"] == "tool":
                                self.assertEqual(set(json.loads(m["content"])), {"page", "ids", "next_cursor"})
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
