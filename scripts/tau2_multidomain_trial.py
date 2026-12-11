"""Run or independently rescore a single matched τ² v0.1.3 trial across the three official domains."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

COMMIT = "5ba9e3e56db57c5e4114bf7f901291f09b2c5619"
PROTOCOL = "tau2-multidomain-five-arm-v1"
HOST = "hermes-0.23.5"
HERMES_COMMIT = "a428f5344f777ccafe389c79d5b09384abef1437"
EVALUATOR = "official EvaluationType.ALL"
ARMS = ("native", "task_static", "step_oneshot", "step_dynamic", "step_dynamic_evolve")
DOMAINS = ("retail", "airline", "telecom")
HERE = Path(__file__).resolve().parent
MODEL_USER = "official tau2 UserSimulator"


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def tool_contract(tools):
    """Fingerprint complete public schemas; missing and empty object constraints mean the same thing."""

    def normalize(value):
        if isinstance(value, list):
            return [normalize(v) for v in value]
        if not isinstance(value, dict):
            return value
        item = {
            k: v if k in ("default", "const", "enum", "examples") else normalize(v)
            for k, v in value.items()
        }
        # Hermes spells out these two JSON Schema defaults for llama.cpp.
        if item.get("type") == "object":
            item.setdefault("properties", {})
            item.setdefault("required", [])
        return item

    by_name = {}
    for tool in tools:
        name = tool["function"]["name"]
        if name in by_name:
            raise ValueError(f"duplicate tool {name}")
        by_name[name] = normalize(tool)
    return digest(canonical(by_name))


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    stage = path.with_name("." + path.name + "." + uuid4().hex)
    with stage.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    stage.replace(path)


def endpoint(path):
    data = read(path)
    uri = urlsplit(data["endpoint"])
    if (
        uri.scheme != "http"
        or uri.hostname != "127.0.0.1"
        or not uri.port
        or uri.path != "/v1"
        or uri.query
        or uri.fragment
        or uri.username
        or uri.password
    ):
        raise ValueError("expected a registered loopback llama-server endpoint")
    if not isinstance(data.get("model"), str) or not data["model"]:
        raise ValueError("missing service model alias")
    return {k: data[k] for k in ("model", "endpoint")}


def no_network(event, args):
    if event in (
        "socket.connect",
        "socket.bind",
        "socket.getaddrinfo",
        "socket.sendto",
        "socket.sendmsg",
    ):
        raise OSError("independent τ² scoring is offline")


def loopback(event, args):
    if (
        event in ("socket.connect", "socket.bind")
        and isinstance(args[1], tuple)
        and args[1][0] not in ("127.0.0.1", "::1")
    ):
        raise OSError("benchmark only permits loopback")
    if event == "socket.getaddrinfo" and args[0] not in (
        "127.0.0.1",
        "::1",
        "localhost",
        None,
    ):
        raise OSError("benchmark only permits loopback DNS")


def environment(source, private, offline):
    revision = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(source), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if revision != COMMIT:
        raise ValueError("incorrect τ² checkout")
    os.environ.clear()
    os.environ.update(
        HOME=private,
        PATH=os.defpath,
        TAU2_DATA_DIR=str(source / "data"),
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        LITELLM_TELEMETRY="False",
        MPLCONFIGDIR=private,
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
    )
    os.chdir(private)
    sys.addaudithook(no_network if offline else loopback)
    sys.path.insert(0, str(source / "src"))
    import tau2.run

    if not Path(tau2.run.__file__).resolve().is_relative_to(source):
        raise ValueError("τ² resolves outside the fixed checkout")


def credit_id(config):
    keys = ("run_id", "domain", "task_id", "arm", "seed")
    return "tau-" + digest(canonical([config[k] for k in keys]))


def tool_outcome(results, requested):
    """Bind by ID and actor within the same agent call batch; never infer authorship by tool name."""
    keys = [t.id for t in results]
    if (
        set(keys) != set(requested)
        or len(keys) != len(requested)
        or any(not k for k in keys)
    ):
        raise ValueError("official environment returned an unmatched tool batch")
    facts = []
    for t in results:
        if t.requestor != "assistant" or type(t.error) is not bool:
            raise ValueError("customer environment result on agent channel")
        name, args = requested[t.id]
        facts.append(
            SimpleNamespace(
                id=t.id,
                name=name,
                arguments=args,
                error=t.error,
                content=t.content,
                requestor="assistant",
            )
        )
    return facts


class AgentAudit:
    def __init__(self, policy):
        self.policy = policy
        self.events = []
        self.generation = 0
        self.last_calls = {}
        self.official_tool_contract = None
        self.wire_tool_sets = {}

    def begin(self, message, user_message_cls, multi_tool_cls):
        self.generation += 1
        self.policy.start_generation()
        if isinstance(message, user_message_cls):
            if not isinstance(message.content, str) or message.tool_calls:
                raise ValueError(
                    "only a routed, non-tool customer utterance may enter the agent"
                )
            self.policy.user(message.content)
            self.events.append(
                dict(
                    generation=self.generation,
                    kind="customer_to_agent",
                    content_sha256=digest(message.content),
                )
            )
        else:
            batch = (
                message.tool_messages
                if isinstance(message, multi_tool_cls)
                else [message]
            )
            facts = tool_outcome(batch, self.last_calls)
            self.policy.tools(facts)
            self.events.append(
                dict(
                    generation=self.generation,
                    kind="tool_to_agent",
                    tools=[
                        {
                            "id": f.id,
                            "name": f.name,
                            "arguments_sha256": digest(canonical(f.arguments)),
                            "content_sha256": digest(f.content)
                            if f.content is not None
                            else None,
                            "error": f.error,
                        }
                        for f in facts
                    ],
                )
            )

    def answer(self, answer):
        calls = answer.tool_calls or []
        if any(not c.id for c in calls) or len({c.id for c in calls}) != len(calls):
            raise ValueError("duplicate or missing agent tool-call ID")
        self.last_calls = {c.id: (c.name, c.arguments) for c in calls}
        self.events.append(
            dict(
                generation=self.generation,
                kind="agent_reply",
                content_sha256=digest(answer.content or ""),
                tools=[
                    dict(
                        id=c.id,
                        name=c.name,
                        arguments_sha256=digest(canonical(c.arguments)),
                    )
                    for c in calls
                ],
            )
        )

    def prepare(self, body):
        from tau2_system_prompt import system_prompt_hashes

        tools = body.get("tools")
        if (
            not isinstance(tools, list)
            or tool_contract(tools) != self.official_tool_contract
        ):
            raise ValueError(
                "model-facing tool schema differs from the official environment"
            )
        raw_tools_sha = digest(canonical(tools))
        self.wire_tool_sets.setdefault(raw_tools_sha, tools)
        messages = body["messages"]
        original = canonical(body)
        encoded, record = self.policy.prepare(body)
        forwarded = json.loads(encoded)
        if original != canonical(body):
            raise ValueError("policy mutated Hermes history")
        outgoing = forwarded["messages"]
        if (
            len(outgoing) != len(messages)
            or canonical(outgoing[1:]) != canonical(messages[1:])
            or {k: v for k, v in forwarded.items() if k != "messages"}
            != {k: v for k, v in body.items() if k != "messages"}
        ):
            raise ValueError(
                "procedure modified a non-system message or request setting"
            )
        valid = bool(
            messages
            and isinstance(messages[0], dict)
            and messages[0].get("role") == "system"
            and isinstance(messages[0].get("content"), str)
            and sum(m.get("role") == "system" for m in messages) == 1
        )
        if valid:
            dst = outgoing[0]
            if not isinstance(dst, dict) or {
                k: v for k, v in dst.items() if k != "content"
            } != {k: v for k, v in messages[0].items() if k != "content"}:
                raise ValueError("system message metadata changed")
            native = system_prompt_hashes(messages[0]["content"])
            sent = system_prompt_hashes(dst["content"])
        else:
            if canonical(messages) != canonical(outgoing):
                raise ValueError("unexpected injection without a unique leading system")
            native = sent = {"raw_sha256": None, "normalized_sha256": None}
        record.update(
            agent_channel=True,
            tools_sha256=raw_tools_sha,
            host_generation=self.generation,
            original_system_sha256=native["raw_sha256"],
            normalized_system_sha256=native["normalized_sha256"],
            sent_system_sha256=sent["raw_sha256"],
            normalized_sent_system_sha256=sent["normalized_sha256"],
            non_system_messages_sha256=digest(canonical(messages[1:])),
        )
        return encoded, record


def make_host(python, model, output, private, audit, config):
    from tau2.agent.llm_agent import LLMAgent
    from tau2.data_model.message import MultiToolMessage, UserMessage
    from tau2_hermes import host_agent

    original = host_agent(python, model, output, private)

    class OfficialHermes(original):
        def __init__(self, **kwargs):
            LLMAgent.__init__(self, **kwargs)
            self.started = False
            cls = type(self)
            cls.log = (output / "hermes.log").open("w")
            cls.process = subprocess.Popen(
                [str(python), "-B", str(HERE / "tau2_multidomain_hermes.py")],
                cwd=private,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=cls.log,
                text=True,
                bufsize=1,
                env={
                    "PATH": os.defpath,
                    "HOME": private,
                    "CUDA_VISIBLE_DEVICES": "",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "HERMES_HOME": str(Path(private) / "hermes"),
                    "XDG_CONFIG_HOME": str(Path(private) / "config"),
                    "XDG_CACHE_HOME": str(Path(private) / "cache"),
                },
            )
            schemas = [t.openai_schema for t in self.tools]
            audit.official_tool_contract = tool_contract(schemas)
            self.write(
                dict(
                    endpoint=model,
                    policy=self.system_prompt,
                    schemas=schemas,
                    seed=config["seed"],
                    max_steps=config["max_steps"],
                    max_tokens=config["max_tokens"],
                    host_api_log=str(output / "host-api.jsonl"),
                    runtime_log=str(output / "host-runtime.json"),
                    expected_commit=HERMES_COMMIT,
                )
            )

        def generate_next_message(self, message, state):
            audit.begin(message, UserMessage, MultiToolMessage)
            answer, state = super().generate_next_message(message, state)
            audit.answer(answer)
            return answer, state

    return OfficialHermes


def task_for(domain, task_id):
    from tau2.run import load_tasks

    task = next((t for t in load_tasks(domain) if t.id == task_id), None)
    if task is None:
        raise ValueError(f"unknown official {domain} task {task_id}")
    if any(b == "NL_ASSERTION" for b in task.evaluation_criteria.reward_basis):
        raise ValueError("an external NL judge would be required")
    return task


def counts(messages):
    rows = {role: dict(calls=0, returned=0, errors=0) for role in ("assistant", "user")}
    for m in messages:
        role = m["role"]
        if role in rows:
            rows[role]["calls"] += len(m.get("tool_calls") or [])
        elif role == "tool":
            actor = m["requestor"]
            rows[actor]["returned"] += 1
            rows[actor]["errors"] += int(m["error"])
    return rows


def tuple_key(config):
    return {
        k: config[k]
        for k in (
            "domain",
            "task_id",
            "arm",
            "run_id",
            "seed",
            "agent_model",
            "user_model",
        )
    }


def host_responses(out):
    path = out / "host-api.jsonl"
    return (
        [json.loads(row) for row in path.read_text().splitlines() if row]
        if path.is_file()
        else []
    )


def summarize(config, data, evidence, local, out, trajectory):
    messages = data["messages"]
    infra = dict(
        agent_http_failures=sum(r.get("status") != 200 for r in evidence["requests"]),
        agent_length_responses=sum(
            r.get("finish_reason") == "length" for r in evidence["host_api"]
        ),
        user_length_responses=sum(
            (m.get("raw_data") or {}).get("finish_reason") == "length"
            for m in messages
            if m["role"] == "user"
        ),
        termination_reason=data["termination_reason"],
    )
    return {
        **tuple_key(config),
        "agent": HOST,
        "model": config["agent_model"]["model"],
        "credit_run_id": credit_id(config),
        "reward": data["reward_info"]["reward"],
        "breakdown": data["reward_info"].get("reward_breakdown"),
        "termination_reason": data["termination_reason"],
        "duration_seconds": data["duration"],
        "tool_counts": counts(messages),
        "messages": len(messages),
        "local": local,
        "infrastructure": infra,
        "trajectory_sha256": file_sha(trajectory),
        "receipt_sha256": file_sha(out / "receipt.json"),
    }


def verify_catalog(db, domain, evidence):
    from sase.core import parse_skill

    skills = evidence["catalog"]
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            """SELECT s.name,s.version,s.content,s.body FROM active a JOIN skills s
            ON s.workspace=a.workspace AND s.name=a.name AND s.version=a.version WHERE a.workspace=?""",
            (evidence["run_id"],),
        ).fetchall()
    catalog = {}
    for name, version, source, body in rows:
        if not name.startswith(domain + "-") or name != Path(name).name:
            raise ValueError("cross-domain or invalid skill")
        frozen = (HERE / "tau2-skills" / (name + ".md")).read_text()
        if (
            source != frozen
            or parse_skill(frozen) != (name, body)
            or version != name + "@" + digest(source)
        ):
            raise ValueError("approved skill differs from frozen source")
        catalog[name] = dict(body=body, version=version, sha256=digest(body))
    if catalog != skills or len(rows) != len(skills) or len(rows) != 3:
        raise ValueError("trial catalog differs from approvals")


def verify_agent_channel(evidence, sim):
    """Replay the inputs routed to Hermes; customer-side telecom tools retain their own channel."""
    from tau2.data_model.message import (
        AssistantMessage,
        ToolMessage,
        UserMessage,
        MultiToolMessage,
    )
    from tau2_multidomain_policy import Policy
    from tau2_system_prompt import system_prompt_hashes

    from tau2.registry import registry

    tools = registry.get_env_constructor(evidence["domain"])().get_tools()
    official = tool_contract([t.openai_schema for t in tools])
    snapshots = evidence["wire_tool_sets"]
    if (
        official != evidence["official_tool_contract"]
        or set(snapshots) != {r["tools_sha256"] for r in evidence["requests"]}
        or any(
            digest(canonical(tools)) != key or tool_contract(tools) != official
            for key, tools in snapshots.items()
        )
    ):
        raise ValueError(
            "model-facing tool evidence differs from the official environment"
        )

    policy = Policy(
        evidence["domain"],
        evidence["arm"],
        evidence["catalog"],
        run_id=evidence["run_id"],
        history=evidence["input_history"],
    )
    audit = AgentAudit(policy)
    for i, message in enumerate(sim.messages):
        if i == 0 or not isinstance(message, AssistantMessage):
            continue
        previous = sim.messages[i - 1]
        if isinstance(previous, ToolMessage):
            start = i - 1
            while start and isinstance(sim.messages[start - 1], ToolMessage):
                start -= 1
            previous = MultiToolMessage(
                role="tool", tool_messages=sim.messages[start:i]
            )
        if not isinstance(previous, (UserMessage, MultiToolMessage)):
            raise ValueError("official agent response has no routed input")
        audit.begin(previous, UserMessage, MultiToolMessage)
        audit.answer(message)
    if (
        audit.events != evidence["agent_events"]
        or policy.decisions != evidence["decisions"]
    ):
        raise ValueError(
            "agent events or policy decisions differ from official routed messages"
        )
    for request in evidence["requests"]:
        if (
            request.get("agent_channel") is not True
            or request["host_generation"] != request["generation"]
            or not 1 <= request["generation"] <= audit.generation
        ):
            raise ValueError("unbound wire request on agent channel")
        if not request["unique_leading_system"]:
            if any(
                request[k] is not None
                for k in (
                    "original_system_sha256",
                    "normalized_system_sha256",
                    "sent_system_sha256",
                    "normalized_sent_system_sha256",
                )
            ):
                raise ValueError("unexpected system digest on malformed request")
            continue
        native = system_prompt_hashes(request["native_system"])
        sent = system_prompt_hashes(request["outbound_system"])
        if (
            request["original_system_sha256"] != native["raw_sha256"]
            or request["normalized_system_sha256"] != native["normalized_sha256"]
            or request["sent_system_sha256"] != sent["raw_sha256"]
            or request["normalized_sent_system_sha256"] != sent["normalized_sha256"]
            or request["non_system_messages_sha256"] != request["other_messages_before"]
        ):
            raise ValueError("wire prompt digests disagree")


def rescore(out, source):
    from tau2.data_model.simulation import SimulationRun
    from tau2.evaluator.evaluator import evaluate_simulation, EvaluationType
    from tau2_multidomain_policy import local_metrics

    config, evidence = read(out / "config.json"), read(out / "receipt.json")
    if (
        config["tau2_commit"] != COMMIT
        or config["protocol"] != PROTOCOL
        or config["evaluator"] != EVALUATOR
    ):
        raise ValueError("unregistered experiment protocol")
    if (
        evidence["arm"] != config["arm"]
        or evidence["domain"] != config["domain"]
        or evidence["run_id"] != credit_id(config)
    ):
        raise ValueError("receipt differs from registered trial identity")
    history = evidence.get("input_history")
    if config["history_sha256"] != (
        digest(canonical(history)) if history is not None else None
    ):
        raise ValueError("changed estimator history")
    runtime = read(out / "host-runtime.json")
    if (
        runtime != evidence.get("host_runtime")
        or runtime["commit"] != HERMES_COMMIT
        or runtime["version"] != HOST.removeprefix("hermes-")
        or runtime["cuda_visible_devices"] != ""
    ):
        raise ValueError("unexpected Hermes runtime")
    if evidence["host_api"] != host_responses(out):
        raise ValueError("changed Hermes response audit")
    task = task_for(config["domain"], config["task_id"])
    if config["task_set_sha256"] != file_sha(
        source / "data/tau2/domains" / config["domain"] / "tasks.json"
    ):
        raise ValueError("changed official task set")
    published = out / "simulation.json"
    trajectory = published if published.exists() else out / "simulation.pending.json"
    data = read(trajectory)
    if data["task_id"] != task.id or data["seed"] != config["seed"]:
        raise ValueError("official simulation has different task or seed")
    verify_catalog(out / "skills.sqlite3", config["domain"], evidence)
    sim = SimulationRun.model_validate(data)
    verify_agent_channel(evidence, sim)
    check = evaluate_simulation(
        sim, task, EvaluationType.ALL, solo_mode=False, domain=config["domain"]
    )
    scored = check.model_dump(mode="json")
    for key in (
        "reward",
        "reward_breakdown",
        "reward_basis",
        "db_check",
        "communicate_checks",
        "env_assertions",
        "action_checks",
        "nl_assertions",
    ):
        if scored.get(key) != data["reward_info"].get(key):
            raise ValueError("official replay disagreed on " + key)
    local = local_metrics(evidence, data)
    summary = summarize(config, data, evidence, local, out, trajectory)
    if trajectory != published and not (out / "summary.json").exists():
        save(out / "summary.json", summary)
    if read(out / "summary.json") != summary:
        raise ValueError(
            "summary differs from official trajectory or exposure evidence"
        )
    result = {**summary, "official_rescore": scored["reward"], "evaluator": EVALUATOR}
    save(out / "rescore.json", result)
    if trajectory != published:
        trajectory.replace(published)
    return result


def register_local_pricing(*aliases):
    """Local llama-server requests incur zero external API charges; token usage stays measured."""
    import litellm

    prices = {
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "litellm_provider": "openai",
        "mode": "chat",
    }
    litellm.register_model({alias: dict(prices) for alias in set(aliases)})


def run_trial(args, source, private):
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.registry import registry
    from tau2.run import run_task
    from tau2_multidomain_policy import approved_catalog, Policy
    from tau2_wire import agent_wire

    task = task_for(args.domain, args.task)
    history = read(args.history) if args.history else None
    if history is not None and history.get("domain") != args.domain:
        raise ValueError("evolution history belongs to another domain")
    out = args.output
    agent, user = endpoint(args.agent_ready), endpoint(args.user_ready)
    register_local_pricing(agent["model"], user["model"])
    config = dict(
        protocol=PROTOCOL,
        tau2_commit=COMMIT,
        host=HOST,
        agent=HOST,
        evaluator=EVALUATOR,
        user_implementation=MODEL_USER,
        domain=args.domain,
        task_id=task.id,
        arm=args.arm,
        run_id=args.run_id,
        seed=args.seed,
        agent_model=agent,
        user_model=user,
        max_steps=args.max_steps,
        max_errors=args.max_errors,
        max_tokens=args.max_tokens,
        temperature=0,
        history_sha256=digest(canonical(history)) if history is not None else None,
        task_set_sha256=file_sha(
            source / "data/tau2/domains" / args.domain / "tasks.json"
        ),
    )
    if out.is_dir() and any(
        (out / p).exists() for p in ("simulation.json", "simulation.pending.json")
    ):
        if read(out / "config.json") != config:
            raise ValueError("existing trial has a different configuration")
        no_more_network()
        return rescore(out, source)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "config.json", config)
    catalog = approved_catalog(args.domain, out / "skills.sqlite3", credit_id(config))
    policy = Policy(
        args.domain, args.arm, catalog, run_id=credit_id(config), history=history
    )
    audit = AgentAudit(policy)
    host = None
    try:
        with agent_wire(agent, audit) as local_agent:
            host = make_host(
                args.hermes_python, local_agent, out, private, audit, config
            )
            registry.register_agent(host, "hermes_sase_multidomain")
            sampling = dict(
                temperature=0,
                max_tokens=args.max_tokens,
                timeout=180,
                num_retries=0,
                api_key="loopback-fixture",
            )
            try:
                simulation = run_task(
                    domain=args.domain,
                    task=task,
                    agent="hermes_sase_multidomain",
                    user="user_simulator",
                    llm_agent="openai/" + agent["model"],
                    llm_args_agent={**sampling, "api_base": agent["endpoint"]},
                    llm_user="openai/" + user["model"],
                    llm_args_user={**sampling, "api_base": user["endpoint"]},
                    max_steps=args.max_steps,
                    max_errors=args.max_errors,
                    evaluation_type=EvaluationType.ALL,
                    seed=args.seed,
                )
            finally:
                host.shutdown()
        no_more_network()
        data = simulation.model_dump(mode="json")
        evidence = {
            **policy.result(),
            "input_history": history,
            "host_runtime": read(out / "host-runtime.json"),
            "agent_events": audit.events,
            "official_tool_contract": audit.official_tool_contract,
            "wire_tool_sets": audit.wire_tool_sets,
            "host_api": host_responses(out),
        }
        save(out / "receipt.json", evidence)
        save(out / "simulation.pending.json", data)
        return rescore(out, source)
    except Exception as exc:
        import traceback

        names = [frame.filename for frame in traceback.extract_tb(exc.__traceback__)]
        cause = (
            "user_error"
            if any("/user/user_simulator" in n for n in names)
            else (
                "agent_error"
                if any(
                    n.endswith(("tau2_hermes.py", "tau2_multidomain_hermes.py"))
                    for n in names
                )
                or (host and host.process and host.process.returncode not in (None, 0))
                else "trial_error"
            )
        )
        save(
            out / "failure.json",
            {
                **tuple_key(config),
                "type": cause,
                "exception": type(exc).__name__,
                "message": str(exc)[:1500],
                "agent_events": audit.events,
                "host_api": host_responses(out),
            },
        )
        raise


def no_more_network():
    sys.addaudithook(no_network)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tau-root", required=True, type=Path)
    parser.add_argument("--rescore", type=Path)
    for name in ("hermes-python", "agent-ready", "user-ready", "output", "history"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--domain", choices=DOMAINS)
    parser.add_argument("--task")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--run-id")
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--max-errors", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=768)
    args = parser.parse_args()
    for key, val in vars(args).items():
        if isinstance(val, Path):
            setattr(
                args, key, val.absolute()
            )  # Keep the virtualenv identity of its interpreter symlink.
    required = (
        "hermes_python",
        "agent_ready",
        "user_ready",
        "domain",
        "task",
        "arm",
        "run_id",
        "output",
    )
    if args.rescore is None and (
        not all(getattr(args, k) for k in required)
        or min(args.max_steps, args.max_errors, args.max_tokens) < 1
    ):
        parser.error(
            "supply all trial identity, provider and output arguments and positive budgets"
        )
    sys.path.insert(0, str(HERE.parent))
    with tempfile.TemporaryDirectory(dir="/tmp") as private:
        environment(args.tau_root, private, args.rescore is not None)
        result = (
            rescore(args.rescore, args.tau_root)
            if args.rescore
            else run_trial(args, args.tau_root, private)
        )
        print(
            json.dumps(
                {k: result[k] for k in ("domain", "task_id", "arm", "official_rescore")}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
