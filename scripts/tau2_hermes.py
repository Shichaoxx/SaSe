"""Bridge Hermes' real agent loop to tau2's authoritative retail environment over private pipes."""

import json
import os
from pathlib import Path
import select
import subprocess
import sys
from uuid import uuid4


def host_agent(python, model, output, private, tracker=None):
    from tau2.agent.llm_agent import LLMAgent
    from tau2.data_model.message import AssistantMessage, MultiToolMessage, UserMessage
    from tau2.utils.llm_utils import to_litellm_messages

    class RetailHermes(LLMAgent):
        process = None
        log = None

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.started = False
            cls = type(self)
            cls.log = (output / "hermes.log").open("w")
            cls.process = subprocess.Popen([str(python), str(Path(__file__).resolve())], cwd=private,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=cls.log, text=True, bufsize=1,
                env={"PATH": os.defpath, "HOME": private, "HERMES_HOME": str(Path(private) / "hermes"),
                     "XDG_CONFIG_HOME": str(Path(private) / "config"), "XDG_CACHE_HOME": str(Path(private) / "cache")})
            self.write(dict(endpoint=model, policy=self.system_prompt, schemas=[tool.openai_schema for tool in self.tools]))

        def write(self, payload):
            self.process.stdin.write(json.dumps(payload) + "\n")
            self.process.stdin.flush()

        def generate_next_message(self, message, state):
            if tracker:
                tracker.start_generation()
            if isinstance(message, UserMessage):
                if tracker:
                    tracker.user(message.content)
                history = [] if self.started else to_litellm_messages(state.messages)
                self.write(dict(user=message.content, history=history))
                self.started = True
            else:
                tools = message.tool_messages if isinstance(message, MultiToolMessage) else [message]
                if tracker:
                    tracker.tools(tools)
                self.write(dict(results={t.id: t.content for t in tools}))
            if not select.select([self.process.stdout], [], [], 210)[0]:
                raise TimeoutError("Hermes retail turn timed out")
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("Hermes retail worker exited; see hermes.log")
            payload = json.loads(line)
            if "error" in payload:
                raise RuntimeError("Hermes retail worker: " + payload["error"])
            answer = AssistantMessage.model_validate(payload)
            state.messages.extend(message.tool_messages if isinstance(message, MultiToolMessage) else [message])
            state.messages.append(answer)
            return answer, state

        @classmethod
        def shutdown(cls):
            if cls.process:
                try:
                    cls.process.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    cls.process.wait(3)
                except subprocess.TimeoutExpired:
                    cls.process.terminate()
                    cls.process.wait(10)
                cls.process.stdout.close()
            if cls.log:
                cls.log.close()
    return RetailHermes


def receive():
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return json.loads(line)


def send(data):
    wire.write(json.dumps(data) + "\n")
    wire.flush()


def model_response(assistant_message, usage, **kwargs):
    global batch, results
    calls = getattr(assistant_message, "tool_calls", None) or []
    if not calls:
        return
    batch = {c.id: (c.function.name, json.loads(c.function.arguments)) for c in calls}
    if len(batch) != len(calls):
        send({"error": "Duplicate tool IDs in the same Hermes batch"})
        return
    send(dict(role="assistant", content=assistant_message.content, usage=usage_info(usage),
        tool_calls=[dict(id=k, name=n, arguments=a) for k, (n, a) in batch.items()]))
    # 由官方 Orchestrator 执行工具；回复按原始调用 ID 回到同一轮 Hermes。 / Await authoritative tool results.
    results = receive()["results"]
    if set(results) != set(batch):
        send({"error": "tau2 returned a different tool-call batch"})


def usage_info(usage):
    if not usage:
        return None
    return dict(completion_tokens=usage.get("output_tokens", 0), prompt_tokens=usage.get("prompt_tokens", 0))


def execute(tool_name, args, tool_call_id, **kwargs):
    if tool_call_id in results and batch[tool_call_id] == (tool_name, args):
        return results.pop(tool_call_id)
    # Hermes 可规范化供应商 ID。只有唯一且参数相同的调用才允许匹配。 / Match rewritten IDs only on a unique call.
    matched = [key for key in results if batch[key] == (tool_name, args)]
    if len(matched) == 1:
        return results.pop(matched[0])
    send({"error": "Hermes dispatch did not match the authoritative tool result"})
    raise RuntimeError("Unmatched retail tool")


def register(ctx):
    def unreachable(args, **kwargs):
        send({"error": "Hermes dispatched a retail tool outside the environment bridge"})
        raise RuntimeError("No independent retail tool implementation")
    for tool in config["schemas"]:
        fn = tool["function"]
        ctx.register_tool(name=fn["name"], toolset="tau2_retail", handler=unreachable, schema=fn)
    ctx.register_hook("post_api_request", model_response)
    ctx.register_middleware("tool_execution", execute)


def run():
    global config, wire, batch, results
    wire = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    config = receive()
    batch, results = {}, {}
    # 只允许本地模型连接。 / Isolate the benchmark from outbound services and personal profiles.
    def local_only(event, args):
        if event == "socket.connect" and isinstance(args[1], tuple) and args[1][0] not in ("127.0.0.1", "::1"):
            raise OSError("Only loopback retail models are allowed")
        if event == "socket.getaddrinfo" and args[0] not in ("127.0.0.1", "::1", "localhost", None):
            raise OSError("Only loopback retail models are allowed")
    sys.addaudithook(local_only)
    profile = Path(os.environ["HERMES_HOME"])
    plugin = profile / "plugins" / "tau2-retail"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text("from __main__ import register\n")
    (plugin / "plugin.yaml").write_text("name: tau2-retail\nversion: 1.0.0\n")
    (profile / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["tau2-retail"], "hook_callback_timeout": 60},
        "tools": {"tool_search": {"enabled": "off", "defer": []}}}))
    from hermes_cli.plugins import discover_plugins
    from hermes_cli.version_info import get_version_info
    from run_agent import AIAgent
    if get_version_info().display_version != "0.23.5":
        raise RuntimeError("Expected Hermes Agent 0.23.5")
    discover_plugins()
    endpoint = config["endpoint"]
    agent = AIAgent(base_url=endpoint["endpoint"], api_key=endpoint.get("api_key", "loopback-fixture"), provider="custom",
        api_mode="chat_completions", model=endpoint["model"], platform="cli", session_id="tau2-" + uuid4().hex,
        enabled_toolsets=["tau2_retail"], max_iterations=61, max_tokens=768,
        request_overrides={"temperature": 0, "seed": 300}, skip_context_files=True, skip_memory=True,
        skip_background_review=True, quiet_mode=True, save_trajectories=False)
    if {t["function"]["name"] for t in agent.tools} != {t["function"]["name"] for t in config["schemas"]}:
        raise RuntimeError("Unexpected Hermes retail tool inventory")
    history = []
    while True:
        turn = receive()
        history = history or turn["history"]
        result = agent.run_conversation(turn["user"], conversation_history=history, system_message=config["policy"])
        if result.get("failed") or result.get("interrupted") or not result.get("completed"):
            send({"error": "Hermes turn failed or was interrupted"})
            return
        history = result["messages"]
        send(dict(role="assistant", content=result["final_response"]))


if __name__ == "__main__":
    try:
        run()
    except EOFError:
        pass
