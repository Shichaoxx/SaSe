"""Run one serial, preregistered retail trial with the official tau2 v0.1.3 simulator and evaluator."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit


COMMIT = "5ba9e3e56db57c5e4114bf7f901291f09b2c5619"
TASKS = ("0", "24", "48", "72")
SEED = 300


def endpoint(path):
    metadata = json.loads(path.read_text())
    url = urlsplit(metadata["endpoint"])
    if url.scheme != "http" or url.hostname != "127.0.0.1" or url.path != "/v1" or not url.port:
        raise ValueError("Expected the local llama-server from its ready.json")
    return {key: metadata[key] for key in ("model", "endpoint")}


def loopback_only(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple) and args[1][0] not in ("127.0.0.1", "::1"):
        raise OSError("tau2 retail only allows the local model endpoints")
    if event == "socket.getaddrinfo" and args[0] not in ("127.0.0.1", "::1", "localhost", None):
        raise OSError("tau2 retail only allows loopback DNS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tau-root", required=True, type=Path)
    parser.add_argument("--agent-ready", required=True, type=Path)
    parser.add_argument("--user-ready", required=True, type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hermes-python", type=Path, help="Run the actual Hermes native tool loop as the retail agent.")
    parser.add_argument("--arm", choices=("native", "static", "dynamic"), help="Opt into the matched retail ablation.")
    args = parser.parse_args()
    if args.arm and not args.hermes_python:
        parser.error("the three-arm ablation requires the real Hermes host")
    hermes_python = args.hermes_python.absolute() if args.hermes_python else None
    tau = args.tau_root.resolve()
    if subprocess.check_output(["git", "-C", str(tau), "rev-parse", "HEAD"], text=True).strip() != COMMIT:
        parser.error("Unexpected tau2 checkout")
    model, user = endpoint(args.agent_ready), endpoint(args.user_ready)
    if user["model"] != "qwen3.5-27b-q4_k_m":
        parser.error("User simulator must stay fixed across agent models")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(tau2_commit=COMMIT, domain="retail", preregistered_task_ids=TASKS if args.task in TASKS else (args.task,),
        task_id=args.task, seed=SEED, max_steps=60, max_errors=10, max_tokens=768, temperature=0,
        agent="hermes-0.23.5-native" if args.hermes_python else "tau2-native-llm_agent", agent_model=model,
        user_implementation="official tau2 UserSimulator", user_model=user, evaluator="official EvaluationType.ALL")
    if args.arm:
        manifest.update(arm=args.arm, protocol="tau2-retail-first-customer-after-tool-v1")
    (out / "config.json").write_text(json.dumps(manifest, indent=2))
    with tempfile.TemporaryDirectory() as private, ExitStack() as stack:
        os.environ.clear()
        os.environ.update(HOME=private, PATH=os.defpath, TAU2_DATA_DIR=str(tau / "data"),
            LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_TELEMETRY="False", MPLCONFIGDIR=private)
        os.chdir(private)
        sys.addaudithook(loopback_only)
        sys.path.insert(0, str(tau / "src"))
        from tau2.evaluator.evaluator import EvaluationType
        from tau2.run import load_tasks, run_task
        from tau2.registry import registry
        import tau2.run
        if not Path(tau2.run.__file__).resolve().is_relative_to(tau):
            raise RuntimeError("Wrong tau2 import")
        task = next(t for t in load_tasks("retail") if t.id == args.task)
        params = dict(temperature=0, max_tokens=768, timeout=180, num_retries=0, api_key="loopback-fixture")
        host, tracker = None, None
        host_endpoint = model
        try:
            if args.hermes_python:
                from tau2_hermes import host_agent
                if args.arm:
                    from tau2_policy import approved_catalog, Opportunity
                    from tau2_wire import agent_wire
                    import uuid
                    tracker = Opportunity(args.arm, approved_catalog(out/"skills.sqlite3", "retail-"+uuid.uuid4().hex))
                    host_endpoint = stack.enter_context(agent_wire(model, tracker))
                host = host_agent(hermes_python, host_endpoint, out, private, tracker)
                registry.register_agent(host, "hermes_native")
            kwargs = dict(domain="retail", task=task, agent="hermes_native" if host else "llm_agent",
                user="user_simulator", llm_agent="openai/" + model["model"], llm_user="openai/" + user["model"],
                llm_args_agent={**params, "api_base": model["endpoint"]}, llm_args_user={**params, "api_base": user["endpoint"]},
                max_steps=60, max_errors=10, evaluation_type=EvaluationType.ALL, seed=SEED)
            simulation = run_task(**kwargs)
            (out / "simulation.json").write_text(simulation.model_dump_json(indent=2))
            roles = [m.role for m in simulation.messages]
            summary = dict(task_id=task.id, agent=manifest["agent"], model=model["model"],
                reward=simulation.reward_info.reward, breakdown=simulation.reward_info.reward_breakdown,
                termination_reason=simulation.termination_reason, messages=len(roles),
                assistant_messages=roles.count("assistant"), user_messages=roles.count("user"), tools=roles.count("tool"))
            if tracker:
                from tau2_policy import local_metrics
                evidence = tracker.result()
                (out / "receipt.json").write_text(json.dumps(evidence, indent=2))
                summary.update(arm=args.arm, local=local_metrics(evidence, json.loads(simulation.model_dump_json())))
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps(summary))
        finally:
            if host:
                host.shutdown()


if __name__ == "__main__":
    main()
