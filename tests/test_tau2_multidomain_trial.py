"""离线验证宿主边界与官方三个领域复评。 / Check channel isolation and official offline scoring."""

from copy import deepcopy
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tau2_multidomain_trial as trial  # noqa: E402
from tau2_multidomain_policy import approved_catalog, Policy, TAG  # noqa: E402


class User(Obj):
    pass


class Batch(Obj):
    pass


def tool(id, name, arguments):
    return Obj(id=id, name=name, arguments=arguments)


class DriverBoundary(unittest.TestCase):
    def test_agent_tool_ids_actor_and_results(self):
        policy = Mock()
        audit = trial.AgentAudit(policy)
        audit.begin(User(content="Please check.", tool_calls=[]), User, Batch)
        audit.answer(
            Obj(
                content=None,
                tool_calls=[
                    tool("a", "inspect", {"x": 1}),
                    tool("b", "inspect", {"x": 2}),
                ],
            )
        )
        batch = [
            Obj(id="b", error=False, content="two", requestor="assistant"),
            Obj(id="a", error=True, content="one", requestor="assistant"),
        ]
        audit.begin(Batch(tool_messages=batch), User, Batch)
        facts = policy.tools.call_args.args[0]
        self.assertEqual(
            [(f.id, f.arguments, f.error) for f in facts],
            [("b", {"x": 2}, False), ("a", {"x": 1}, True)],
        )
        self.assertEqual(
            audit.events[-1]["tools"][0]["content_sha256"], trial.digest("two")
        )
        for rows in (
            [batch[1], batch[1]],
            batch[:1],
            [Obj(**{**vars(batch[0]), "requestor": "user"}), batch[1]],
        ):
            with self.assertRaises(ValueError):
                trial.tool_outcome(rows, audit.last_calls)
        with self.assertRaises(ValueError):
            audit.begin(
                User(content="customer's tool", tool_calls=[tool("c", "x", {})]),
                User,
                Batch,
            )
        audit.answer(Obj(content="finished", tool_calls=None))
        with self.assertRaises(ValueError):
            audit.begin(Batch(tool_messages=batch), User, Batch)

    def test_http_edits_are_request_local_and_preserve_customer(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = approved_catalog("telecom", Path(tmp) / "test.sqlite3", "trial")
            audit = trial.AgentAudit(
                Policy("telecom", "step_dynamic", catalog, run_id="trial")
            )
            audit.begin(
                User(content="Please check my account.", tool_calls=None), User, Batch
            )
            body = dict(
                model="test",
                messages=[
                    dict(role="system", content="official policy"),
                    dict(role="user", content="Please check my account."),
                ],
            )
            body["tools"] = []
            audit.official_tool_contract = trial.tool_contract([])
            before = deepcopy(body)
            forwarded, record = audit.prepare(body)
            messages = json.loads(forwarded)["messages"]
            self.assertEqual(before, body)
            self.assertEqual(before["messages"][1:], messages[1:])
            self.assertIn(TAG, messages[0]["content"])
            self.assertTrue(record["agent_channel"])
            self.assertEqual(
                record["original_system_sha256"], record["full_native_system_sha256"]
            )
            self.assertEqual(
                record["sent_system_sha256"], trial.digest(messages[0]["content"])
            )
            retry, rec = audit.prepare(body)
            self.assertEqual(json.loads(retry), before)
            self.assertTrue(rec["retry"])
            audit.policy = Mock()
            bad = deepcopy(body)
            bad["messages"][1]["content"] = "modified"
            audit.policy.prepare.return_value = (json.dumps(bad).encode(), {})
            with self.assertRaisesRegex(ValueError, "non-system"):
                audit.prepare(body)

    def test_wire_refuses_to_send_changed_schemas(self):
        official = {
            "type": "function",
            "function": {
                "name": "status",
                "description": "Check flight status.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {"type": "string", "description": "Flight date."}
                    },
                    "required": ["date"],
                },
            },
        }
        audit = trial.AgentAudit(Mock())
        audit.official_tool_contract = trial.tool_contract([official])
        nested = {
            "type": "function",
            "function": {
                "name": "status",
                **deepcopy(official),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
        changed_desc = deepcopy(official)
        changed_desc["function"]["parameters"]["properties"]["date"]["description"] = (
            "Different input."
        )
        changed_required = deepcopy(official)
        changed_required["function"]["parameters"]["required"] = []
        for bad in (nested, changed_desc, changed_required):
            with self.assertRaisesRegex(ValueError, "tool schema"):
                audit.prepare({"messages": [], "tools": [bad]})
        audit.policy.prepare.assert_not_called()

    def test_model_service_contract_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "ready.json"
            for url in (
                "https://127.0.0.1:8080/v1",
                "http://remote:12/v1",
                "http://x@127.0.0.1:12/v1",
            ):
                trial.save(dest, dict(model="local", endpoint=url))
                with self.assertRaises(ValueError):
                    trial.endpoint(dest)
            trial.save(dest, dict(model="local", endpoint="http://127.0.0.1:1212/v1"))
            self.assertEqual(trial.endpoint(dest)["model"], "local")


def official_offline(source, private):
    """Exercise the real scorer, with sockets forbidden, against explicit synthetic channel fixtures."""
    trial.environment(source, private, True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise AssertionError("scoring process can see CUDA")
    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.message import (
        AssistantMessage,
        UserMessage,
        ToolMessage,
        MultiToolMessage,
    )
    from tau2.evaluator.evaluator import evaluate_simulation, EvaluationType
    from tau2.run import load_tasks
    from unittest.mock import patch

    for domain in trial.DOMAINS:
        task = load_tasks(domain)[0]
        out = Path(private) / domain
        out.mkdir()
        config = dict(
            tau2_commit=trial.COMMIT,
            protocol=trial.PROTOCOL,
            evaluator=trial.EVALUATOR,
            domain=domain,
            task_id=task.id,
            run_id="frozen-offline-synthetic",
            arm="native",
            seed=15,
            agent_model={"model": "synthetic-agent"},
            user_model={"model": "synthetic-user"},
            history_sha256=None,
            task_set_sha256=trial.file_sha(
                source / "data/tau2/domains" / domain / "tasks.json"
            ),
        )
        key = trial.credit_id(config)
        catalog = approved_catalog(domain, out / "skills.sqlite3", key)
        policy = Policy(domain, "native", catalog, run_id=key)
        audit = trial.AgentAudit(policy)
        from tau2.registry import registry

        schemas = [
            t.openai_schema for t in registry.get_env_constructor(domain)().get_tools()
        ]
        audit.official_tool_contract = trial.tool_contract(schemas)
        question = UserMessage(role="user", content="Can you help me?")
        answer = AssistantMessage(
            role="assistant", content="Please describe the issue."
        )
        messages = [
            AssistantMessage(role="assistant", content="Hello."),
            question,
            answer,
            UserMessage(role="user", content="###STOP###"),
        ]
        audit.begin(question, UserMessage, MultiToolMessage)
        request, rec = audit.prepare(
            {
                "tools": schemas,
                "messages": [
                    dict(role="system", content="policy"),
                    dict(role="user", content=question.content),
                ],
            }
        )
        from tau2_policy import wire_reply

        rec.update(
            status=200,
            wire_reply=wire_reply(
                json.dumps(
                    {"choices": [{"message": {"content": answer.content}}]}
                ).encode()
            ),
        )
        audit.answer(answer)
        sim = SimulationRun(
            id="synthetic-fixture",
            task_id=task.id,
            start_time="a",
            end_time="b",
            duration=1,
            termination_reason="user_stop",
            seed=15,
            messages=messages,
        )
        with patch(
            "tau2.evaluator.evaluator.NLAssertionsEvaluator.calculate_reward",
            side_effect=AssertionError("external judge"),
        ):
            sim.reward_info = evaluate_simulation(
                sim, task, EvaluationType.ALL, False, domain
            )
            if sim.reward_info.nl_assertions is not None:
                raise AssertionError("unexpected NL assertions")
            runtime = {
                "version": "0.23.5",
                "commit": trial.HERMES_COMMIT,
                "agent_source": "synthetic-fixture",
                "cuda_visible_devices": "",
            }
            trial.save(out / "host-runtime.json", runtime)
            evidence = {
                "host_runtime": runtime,
                "official_tool_contract": audit.official_tool_contract,
                "wire_tool_sets": audit.wire_tool_sets,
                **policy.result(),
                "agent_events": audit.events,
                "host_api": [],
                "input_history": None,
            }
            trial.save(out / "config.json", config)
            trial.save(out / "receipt.json", evidence)
            trial.save(out / "simulation.pending.json", sim.model_dump(mode="json"))
            first = trial.rescore(out, source)
            second = trial.rescore(out, source)
            if first != second or (out / "simulation.pending.json").exists():
                raise AssertionError("broken pending recovery or independent replay")
            if (
                not (out / "simulation.json").exists()
                or first["official_rescore"] != sim.reward_info.reward
            ):
                raise AssertionError("official score differs")
            if first["trajectory_sha256"] != trial.file_sha(out / "simulation.json"):
                raise AssertionError("unbound artifact")
            altered = deepcopy(evidence)
            altered["requests"][0]["normalized_system_sha256"] = "0" * 64
            trial.save(out / "receipt.json", altered)
            try:
                trial.rescore(out, source)
            except ValueError as e:
                if "prompt digests" not in str(e):
                    raise
            else:
                raise AssertionError("fabricated normalized system hash accepted")
            trial.save(out / "receipt.json", evidence)
            if domain == "telecom":
                customer = UserMessage(
                    role="user",
                    content=None,
                    tool_calls=[dict(id="c1", name="user_device", arguments={})],
                )
                result = ToolMessage(
                    role="tool", id="c1", requestor="user", content="ready"
                )
                sim.messages[1:1] = [customer, result]
                trial.verify_agent_channel(evidence, sim)
                if (
                    trial.counts(sim.model_dump(mode="json")["messages"])["user"][
                        "returned"
                    ]
                    != 1
                ):
                    raise AssertionError("customer tool incorrectly counted")


@contextmanager
def local_provider(role, model):
    """Only the two fresh fixture endpoints can receive requests; no inference process is used."""
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data, mime="application/json"):
            body = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/v1/models", "/models"):
                self.reply(
                    {"object": "list", "data": [{"id": model, "context_length": 65536}]}
                )
            elif self.path == "/props":
                self.reply(
                    {"default_generation_settings": {"n_ctx": 65536}, "total_slots": 1}
                )
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(req)
            msg = {"role": "assistant", "content": ""}
            reason = "stop"
            if role == "user":
                msg["content"] = (
                    "What is the status of HAT001 on 2024-05-01?"
                    if len(requests) == 1
                    else "###STOP###"
                )
            elif not any(i["role"] == "tool" for i in req["messages"]):
                reason = "tool_calls"
                msg["tool_calls"] = [
                    {
                        "id": "fixture-call",
                        "type": "function",
                        "function": {
                            "name": "get_flight_status",
                            "arguments": json.dumps(
                                {"flight_number": "HAT001", "date": "2024-05-01"}
                            ),
                        },
                    }
                ]
            else:
                msg["content"] = "The flight has landed."
            common = dict(id="local-fixture", model=model, created=1)
            usage = dict(prompt_tokens=30, completion_tokens=8, total_tokens=38)
            if req.get("stream"):
                for call in msg.get("tool_calls", []):
                    call["index"] = 0
                chunks = [
                    dict(
                        **common,
                        object="chat.completion.chunk",
                        choices=[dict(index=0, delta=delta, finish_reason=r)],
                    )
                    for delta, r in [(msg, None), ({}, reason)]
                ]
                chunks.append(
                    dict(
                        **common,
                        object="chat.completion.chunk",
                        choices=[],
                        usage=usage,
                    )
                )
                data = (
                    "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
                    + "data: [DONE]\n\n"
                ).encode()
                self.reply(data, "text/event-stream")
            else:
                self.reply(
                    dict(
                        **common,
                        object="chat.completion",
                        choices=[dict(index=0, message=msg, finish_reason=reason)],
                        usage=usage,
                    )
                )

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield (
                dict(endpoint=f"http://127.0.0.1:{server.server_port}/v1", model=model),
                requests,
            )
        finally:
            server.shutdown()
            thread.join()


@unittest.skipUnless(
    os.getenv("SASE_TAU2_TEST_ROOT") and os.getenv("SASE_HERMES_PYTHON"),
    "set SASE_TAU2_TEST_ROOT and SASE_HERMES_PYTHON to run the real host with CPU stubs",
)
class RealWorker(unittest.TestCase):
    def test_official_airline_tool_roundtrip(self):
        alias = "qwen3.5-27b-q4_k_m"
        with (
            tempfile.TemporaryDirectory() as tmp,
            local_provider("agent", alias) as (agent, agent_requests),
            local_provider("user", alias) as (user, user_requests),
        ):
            work = Path(tmp)
            for role, ready in (("agent", agent), ("user", user)):
                trial.save(work / (role + ".json"), ready)
            out = work / "output"
            cmd = [
                sys.executable,
                "-B",
                str(ROOT / "scripts/tau2_multidomain_trial.py"),
                "--tau-root",
                os.environ["SASE_TAU2_TEST_ROOT"],
                "--domain",
                "airline",
                "--task",
                "0",
                "--arm",
                "step_dynamic",
                "--run-id",
                "cpu-host-regression",
                "--output",
                str(out),
                "--hermes-python",
                os.environ["SASE_HERMES_PYTHON"],
                "--agent-ready",
                str(work / "agent.json"),
                "--user-ready",
                str(work / "user.json"),
            ]
            result = subprocess.run(
                cmd, cwd=work, capture_output=True, text=True, timeout=100
            )
            log = (
                (out / "hermes.log").read_text()
                if (out / "hermes.log").exists()
                else ""
            )
            self.assertEqual(result.returncode, 0, (result.stderr + "\n" + log)[-4200:])
            self.assertNotIn("ERROR", result.stderr)
            self.assertEqual(len(user_requests), 2)
            self.assertEqual(len(agent_requests), 2)
            sim = trial.read(out / "simulation.json")
            # Compare every tool to the official environment, including nested parameter schemas and docs.
            check = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--official-schemas",
                    os.environ["SASE_TAU2_TEST_ROOT"],
                    tmp,
                ],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(check.returncode, 0, check.stderr[-2000:])
            expected = trial.read(work / "official-tools.json")
            for request in agent_requests:
                self.assertEqual(
                    trial.tool_contract(request["tools"]), trial.tool_contract(expected)
                )
                received = next(
                    t["function"]
                    for t in request["tools"]
                    if t["function"]["name"] == "get_flight_status"
                )
                wanted = next(
                    t["function"]
                    for t in expected
                    if t["function"]["name"] == "get_flight_status"
                )
                self.assertEqual(received, wanted)
                self.assertEqual(
                    received["parameters"]["required"], ["flight_number", "date"]
                )
            official_tools = [m for m in sim["messages"] if m["role"] == "tool"]
            self.assertEqual(
                [(m["id"], m["requestor"], m["error"]) for m in official_tools],
                [("fixture-call", "assistant", False)],
            )
            chosen = next(
                m["tool_calls"][0]
                for m in sim["messages"]
                if m["role"] == "assistant" and m.get("tool_calls")
            )
            self.assertEqual(
                chosen["arguments"], {"flight_number": "HAT001", "date": "2024-05-01"}
            )
            self.assertIn("landed", official_tools[0]["content"])
            consumed = next(
                m for m in agent_requests[1]["messages"] if m["role"] == "tool"
            )
            self.assertEqual(consumed["content"], official_tools[0]["content"])
            self.assertIn(
                "The flight has landed.",
                [m.get("content") for m in sim["messages"] if m["role"] == "assistant"],
            )
            self.assertEqual(
                [m["cost"] for m in sim["messages"] if m["role"] == "user"], [0.0, 0.0]
            )
            self.assertTrue(
                all(
                    m["usage"]["prompt_tokens"] > 0
                    for m in sim["messages"]
                    if m["role"] == "user"
                )
            )
            scored = trial.read(out / "rescore.json")
            self.assertEqual(scored["official_rescore"], sim["reward_info"]["reward"])
            self.assertTrue(any(m["exposed"] for m in scored["local"]))
            self.assertEqual(
                trial.read(out / "host-runtime.json")["commit"], trial.HERMES_COMMIT
            )


class OfficialReplay(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("SASE_TAU2_TEST_ROOT"),
        "set SASE_TAU2_TEST_ROOT and use its pinned Python",
    )
    def test_three_domains_with_network_forbidden(self):
        source = Path(os.environ["SASE_TAU2_TEST_ROOT"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    __file__,
                    "--official-fixture",
                    str(source),
                    tmp,
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(res.returncode, 0, (res.stdout + res.stderr)[-4500:])

            # 独立快照，从工作区以外的目录复评。 / Rescore from the frozen source layout and unrelated cwd.
            snap = Path(tmp) / "sources"
            domain = "retail"
            for item in [
                *list((ROOT / "sase").glob("*.py")),
                *list((ROOT / "scripts" / "tau2-skills").glob(domain + "-*.md")),
                *(
                    ROOT / "scripts" / name
                    for name in (
                        "tau2_multidomain_trial.py",
                        "tau2_multidomain_policy.py",
                        "tau2_system_prompt.py",
                        "tau2_policy.py",
                    )
                ),
            ]:
                dst = snap / item.relative_to(ROOT)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, dst)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(snap / "scripts/tau2_multidomain_trial.py"),
                    "--tau-root",
                    str(source),
                    "--rescore",
                    str(Path(tmp) / domain),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(proc.returncode, 0, (proc.stdout + proc.stderr)[-3500:])
            self.assertIn('"official_rescore"', proc.stdout)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--official-schemas":
        source, work = Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
        trial.environment(source, str(work), True)
        from tau2.registry import registry

        trial.save(
            work / "official-tools.json",
            [
                t.openai_schema
                for t in registry.get_env_constructor("airline")().get_tools()
            ],
        )
    elif len(sys.argv) > 1 and sys.argv[1] == "--official-fixture":
        official_offline(Path(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
