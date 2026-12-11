"""Run the genuine Hermes loop with only the current official τ² agent tools installed."""

import json
import os
from pathlib import Path
import sys
import subprocess
from uuid import uuid4

import tau2_hermes as bridge
from tau2_multidomain_trial import tool_contract


# run_agent discovers plugins during import and expects this entry point to exist.
config = {}
responses = []


def after(assistant_message, usage, finish_reason=None, **kwargs):
    responses.append(
        {"finish_reason": finish_reason, "usage": bridge.usage_info(usage)}
    )
    with Path(config["host_api_log"]).open("a") as log:
        log.write(json.dumps(responses[-1]) + "\n")
    bridge.model_response(assistant_message, usage)


def register(ctx):
    def unhandled(**kwargs):
        raise RuntimeError("tool dispatched outside the official τ² environment")

    for tool in config["schemas"]:
        ctx.register_tool(
            name=tool["function"]["name"],
            toolset="tau2_official",
            handler=unhandled,
            schema=tool["function"],
        )
    ctx.register_hook("post_api_request", after)
    ctx.register_middleware("tool_execution", bridge.execute)


def run_worker():
    global config
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # 原生工具结果由 τ² 官方环境执行。 / The official environment supplies every tool response.
    bridge.wire = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    config = bridge.receive()
    bridge.batch, bridge.results = {}, {}
    profile = Path(os.environ["HERMES_HOME"])
    plugin = profile / "plugins/tau2-official"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text("from __main__ import register\n")
    (plugin / "plugin.yaml").write_text("name: tau2-official\nversion: 1.0.0\n")
    (profile / "config.yaml").write_text(
        json.dumps(
            {
                "plugins": {"enabled": ["tau2-official"], "hook_callback_timeout": 210},
                "tools": {"tool_search": {"enabled": "off", "defer": []}},
            }
        )
    )

    def audit_network(event, args):
        if (
            event == "socket.connect"
            and isinstance(args[1], tuple)
            and args[1][0] not in ("127.0.0.1", "::1")
        ):
            raise OSError("Hermes benchmark requires loopback")
        if event == "socket.getaddrinfo" and args[0] not in (
            "127.0.0.1",
            "::1",
            "localhost",
            None,
        ):
            raise OSError("Hermes benchmark requires loopback DNS")

    sys.addaudithook(audit_network)
    from hermes_cli.plugins import discover_plugins
    from hermes_cli.version_info import get_version_info
    from run_agent import AIAgent

    version = get_version_info().display_version
    if version != "0.23.5":
        raise ValueError("expected Hermes Agent 0.23.5")

    host_source = Path(sys.modules[AIAgent.__module__].__file__).resolve()
    commit = subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(host_source.parent),
            "rev-parse",
            "HEAD",
        ],
        text=True,
    ).strip()
    if commit != config["expected_commit"]:
        raise ValueError("Hermes resolves outside the pinned checkout")
    Path(config["runtime_log"]).write_text(
        json.dumps(
            {
                "commit": commit,
                "version": version,
                "agent_source": str(host_source),
                "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            }
        )
    )

    discover_plugins()
    endpoint = config["endpoint"]
    agent = AIAgent(
        base_url=endpoint["endpoint"],
        api_key=endpoint["api_key"],
        provider="custom",
        api_mode="chat_completions",
        model=endpoint["model"],
        platform="cli",
        session_id="tau2-" + uuid4().hex,
        enabled_toolsets=["tau2_official"],
        max_iterations=config["max_steps"] + 1,
        max_tokens=config["max_tokens"],
        request_overrides={"temperature": 0, "seed": config["seed"]},
        skip_context_files=True,
        skip_memory=True,
        skip_background_review=True,
        quiet_mode=True,
        save_trajectories=False,
    )
    if tool_contract(agent.tools) != tool_contract(config["schemas"]):
        raise RuntimeError("Hermes changed the official tool schemas")
    history = []
    while True:
        turn = bridge.receive()
        history = history or turn["history"]
        responses.clear()
        answer = agent.run_conversation(
            turn["user"], conversation_history=history, system_message=config["policy"]
        )
        if (
            answer.get("failed")
            or answer.get("interrupted")
            or not answer.get("completed")
        ):
            bridge.send({"error": "Hermes agent turn failed or interrupted"})
            return
        history = answer["messages"]
        last = responses[-1] if responses else {}
        bridge.send(
            dict(
                role="assistant",
                content=answer["final_response"],
                usage=last.get("usage"),
            )
        )


if __name__ == "__main__":
    try:
        run_worker()
    except EOFError:
        pass
