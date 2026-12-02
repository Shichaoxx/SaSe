"""Request-local SaSe adapter for Hermes Agent's chat_completions transport."""

from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from threading import RLock
from uuid import uuid4

from sase.core import Core


CAPABILITIES = dict(observeTools=True, observeModelRequests=True, injectContext=True,
                    confirmExposure=True, nativeSkillEvolution=False)
CATALOG_POLICIES = ("catalog_fixed", "catalog_static", "catalog_dynamic")


def _digest(value):
    return sha256(value.encode()).hexdigest()


def page_feedback(messages):
    """Join the last model-facing tool batch to its assistant-declared tool calls."""
    end = len(messages)
    start = end
    while start and messages[start - 1].get("role") == "tool":
        start -= 1
    if start == end or not start or messages[start - 1].get("role") != "assistant":
        return []
    calls = messages[start - 1].get("tool_calls")
    if not isinstance(calls, list):
        return []
    functions = {call["id"]: call["function"] for call in calls
             if isinstance(call, dict) and isinstance(call.get("id"), str) and isinstance(call.get("function"), dict)}
    results = messages[start:]
    ids = [item.get("tool_call_id") for item in results]
    if (len(functions) != len(calls) or len(results) != len(functions)
            or any(not isinstance(i, str) for i in ids) or set(ids) != set(functions)):
        return []
    feedback = []
    for tool_id, item in zip(ids, results):
        value = "unknown"
        position = None
        content = item.get("content")
        fn = functions[tool_id]
        if fn.get("name") == "sase_page" and isinstance(content, str) and len(content) <= 1_048_576:
            try:
                page = json.loads(content)
            except (ValueError, RecursionError):
                page = None
            if isinstance(page, dict) and not page.get("error") and page.get("success") is not False:
                reported = page.get("page")
                value = page.get("has_next") if type(page.get("has_next")) is bool else "unknown"
                # Pi 工具公开游标，不向模型暴露私有 has_next。 / Infer continuation from the shared tool contract.
                if "next_cursor" in page and type(reported) is int and reported > 0:
                    cursor = page["next_cursor"]
                    inferred = (cursor is not None) if (cursor is None or
                               type(cursor) is int and cursor == reported + 1) else "unknown"
                    value = inferred if "has_next" not in page or value == inferred else "unknown"
                try:
                    args = json.loads(fn.get("arguments", ""))
                except (ValueError, TypeError, RecursionError):
                    args = None
                if (isinstance(args, dict) and type(args.get("page")) is int and
                        type(reported) is int and reported == args["page"] and reported > 0):
                    position = reported
        feedback.append((_digest(tool_id), value, position))
    return feedback


@dataclass
class Turn:
    scope: dict
    last: tuple[str, dict] | None = None


class HermesAdapter:
    def __init__(self, db, workspace, version, evaluation_policy=None, placement="user"):
        if placement not in ("user", "system"):
            raise ValueError("Unsupported SaSe injection placement")
        self.db = db
        self.workspace = workspace
        self.version = version
        self.evaluation_policy = evaluation_policy
        self.placement = placement
        self.turns = OrderedDict()
        self.lock = RLock()

    def begin(self, session_id, task_id, turn_id, user_message, parent_session_id="", **kwargs):
        if parent_session_id or not all(isinstance(key, str) and key for key in (session_id, task_id, turn_id)):
            return
        key = (session_id, task_id, turn_id)
        scope = dict(workspace=self.workspace, session=_digest(session_id), run=_digest(turn_id),
                     branch="hermes-root")
        line = user_message.partition("\n")[0].strip() if isinstance(user_message, str) else ""
        goal = {"sase.goal=all": "all", "sase.goal=first": "first"}.get(line, "unknown")
        with closing(Core(str(self.db))) as core:
            core.handle(dict(v=1, op="event", **scope, seq=0, event_id="goal", kind="goal", value=goal))
        with self.lock:
            self.turns[key] = Turn(scope)
            self.turns.move_to_end(key)
            # 异常中止可能缺少结束回调。 / Bound unfinished turns after cancellation.
            if len(self.turns) > 256:
                self.turns.popitem(last=False)

    def end(self, session_id, task_id, turn_id, **kwargs):
        with self.lock:
            self.turns.pop((session_id, task_id, turn_id), None)

    def request(self, request, session_id, task_id, turn_id, api_request_id, api_call_count, api_mode, **kwargs):
        key = (session_id, task_id, turn_id)
        with self.lock:
            turn = self.turns.get(key)
        messages = request.get("messages") if isinstance(request, dict) else None
        if turn and self.placement == "system" and api_mode != "chat_completions":
            logging.getLogger(__name__).warning("System placement requires Hermes chat_completions")
        if (not turn or api_mode != "chat_completions" or not isinstance(messages, list)
                or not all(isinstance(m, dict) for m in messages)
                or type(api_call_count) is not int or api_call_count < 1 or not isinstance(api_request_id, str)):
            return
        call = _digest(api_request_id)
        scope = turn.scope
        with closing(Core(str(self.db))) as core:
            last = turn.last
            if last and last[0] == call:
                decision = last[1]
            else:
                # 首次请求可能带入上一轮的消息。 / Disregard prior-turn tools on the first call.
                feedback = page_feedback(messages) if api_call_count > 1 else []
                for tool, value, position in feedback:
                    core.handle(dict(v=1, op="event", **scope, seq=api_call_count,
                                     event_id=f"{call}.{tool}", kind="page", tool_call_id=tool, value=value))
                    if self.evaluation_policy and len(feedback) == 1 and position and type(value) is bool:
                        core.handle(dict(v=1, op="event", **scope, seq=api_call_count, kind="first_page",
                                         tool_call_id=tool, event_id=f"{call}.{tool}.position",
                                         value=api_call_count == 2 and position == 1))
                selectors = {}
                if self.evaluation_policy:
                    selectors["evaluation_policy"] = self.evaluation_policy
                if len(feedback) <= 1:
                    selectors["tool_call_id"] = feedback[0][0] if feedback else f"missing-{call}"
                decision = core.handle(dict(v=1, op="decide", **scope, as_of_seq=api_call_count,
                                            call_id=call, episode_id=call, capabilities=CAPABILITIES,
                                            host=dict(name="hermes-agent", version=self.version), **selectors))
                turn.last = (call, decision)
            with self.lock:
                if self.turns.get(key) is not turn:
                    return
            patch = decision["patch"]
            if decision["assignment"] != "inject" or not patch:
                return
            if self.placement == "system":
                if not self._leading_system(messages):
                    logging.getLogger(__name__).warning("System placement requires one leading text system message")
                    return
                # 仅从本次 Core 决定读取正文。 / Only the current approved Core decision supplies the suffix.
                content = messages[0]["content"]
                suffix = "\n\n" + patch
                modified = [{**messages[0], "content": content if content.endswith(suffix) else content + suffix},
                            *messages[1:]]
            else:
                modified = messages if self._contains(messages, patch) else [
                    *messages, {"role": "user", "content": patch}]
            attempt = uuid4().hex
            core.handle(dict(v=1, op="receipt", **scope, decision_id=decision["decision_id"],
                             receipt_id="context-" + attempt, attempt_id=attempt, kind="delivered", location="context",
                             **self._receipt_fields(patch)))
        # 回执关联由 Hermes 回传，跨重试复用调用 ID。 / Trace attempts independently of the frozen call.
        return {"request": {**request, "messages": modified}, "source": "sase",
                "name": decision["decision_id"], "reason": attempt}

    @staticmethod
    def _leading_system(messages):
        return (isinstance(messages, list) and len(messages) > 0 and isinstance(messages[0], dict)
                and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str)
                and all(isinstance(m, dict) and m.get("role") not in ("system", "developer") for m in messages[1:]))

    def _receipt_fields(self, patch):
        return {"role": "system", "patch_sha256": _digest(patch)} if self.placement == "system" else {}

    def _contains(self, messages, patch):
        if self.placement == "system":
            return self._leading_system(messages) and messages[0]["content"].endswith("\n\n" + patch)
        return isinstance(messages, list) and any(isinstance(m, dict) and m.get("role") == "user"
                                                  and m.get("content") == patch for m in messages)

    def observe(self, session_id, task_id, turn_id, api_request_id, request_messages, middleware_trace, **kwargs):
        with self.lock:
            turn = self.turns.get((session_id, task_id, turn_id))
        if not turn or not isinstance(middleware_trace, list):
            return
        scope = turn.scope
        traces = [item for item in middleware_trace if isinstance(item, dict) and item.get("source") == "sase"]
        if len(traces) != 1:
            return
        trace = traces[0]
        with closing(Core(str(self.db))) as core:
            found = core.handle(dict(v=1, op="inspect", **scope, decision_id=trace["name"]))["decisions"]
            if not found:
                return
            decision = found[0]
            if (all(decision[k] == v for k, v in scope.items()) and decision["call_id"] == _digest(api_request_id)
                    and decision["patch"] and self._contains(request_messages, decision["patch"])):
                attempt = trace["reason"]
                core.handle(dict(v=1, op="receipt", **scope, decision_id=trace["name"], receipt_id="payload-" + attempt,
                                 attempt_id=attempt, kind="observed", location="request_payload",
                                 **self._receipt_fields(decision["patch"])))


def register(ctx):
    from hermes_cli.version_info import get_version_info

    if not all(callable(getattr(ctx, name, None)) for name in ("register_hook", "register_middleware")):
        logging.getLogger(__name__).warning("SaSe requires Hermes request middleware and lifecycle hooks")
        return
    version = get_version_info().display_version
    db = Path(os.environ.get("SASE_DB", "~/.sase/sase.sqlite3")).expanduser()
    db.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    workspace = os.environ.get("SASE_WORKSPACE") or _digest(str(Path.cwd().resolve()))[:24]
    policy = os.environ.get("SASE_EVAL_POLICY")
    placement = os.environ.get("SASE_INJECTION_PLACEMENT", "user")
    if placement not in ("user", "system"):
        logging.getLogger(__name__).warning("Unsupported Hermes SaSe injection placement")
        return
    if policy is not None and policy not in CATALOG_POLICIES:
        logging.getLogger(__name__).warning("Unsupported Hermes SaSe evaluation policy")
        return
    adapter = HermesAdapter(db, workspace, version, policy, placement)
    ctx.register_hook("pre_llm_call", adapter.begin)
    ctx.register_middleware("llm_request", adapter.request)
    ctx.register_hook("pre_api_request", adapter.observe)
    ctx.register_hook("post_llm_call", adapter.end)
