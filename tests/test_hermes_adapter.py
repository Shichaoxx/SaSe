"""Replay the portable adapter cases through Hermes' request and observation hooks."""

from contextlib import closing
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from sase.core import Core


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("sase_hermes", ROOT / "plugins/hermes/__init__.py")
PLUGIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PLUGIN)


class HermesContract(unittest.TestCase):
    def test_shared_pagination_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ledger.sqlite3"
            workspace = "adapter-contract"
            with closing(Core(str(path))) as core:
                version = core.handle(dict(v=1, op="import", workspace=workspace,
                    content=(ROOT / "examples/paginate/SKILL.md").read_text()))["skill_version"]
                core.handle(dict(v=1, op="approve", workspace=workspace, skill_version=version))
                adapter = PLUGIN.HermesAdapter(path, workspace, "contract")
                scenarios = json.loads((ROOT / "tests/fixtures/adapter-pagination.json").read_text())
                for scenario in scenarios:
                    goal = scenario["goal"]
                    keys = dict(session_id="session", task_id="task", turn_id="turn-" + goal)
                    adapter.begin(**keys, user_message="sase.goal=" + goal)
                    for count, call in enumerate(scenario["calls"], start=2):
                        top_level = [t for t in call["completed_tools"] if not t.get("parent_id")]
                        messages = [{"role": "assistant", "tool_calls": [
                            {"id": t["id"], "function": {"name": t["name"]}} for t in top_level]}]
                        messages.extend(dict(role="tool", tool_call_id=t["id"],
                                             content=json.dumps({"has_next": t["has_next"]})) for t in top_level)
                        request = {"messages": messages}
                        kwargs = dict(**keys, api_call_count=count, api_request_id=f"call-{count}",
                                      api_mode="chat_completions")
                        result = adapter.request(request, **kwargs)
                        expected = call["expected"]
                        self.assertEqual(result is not None, expected["assignment"] == "inject")
                        self.assertFalse(any(m["role"] == "user" for m in request["messages"]))
                        if call.get("retry"):
                            frozen = result["request"]["messages"]
                            retry = adapter.request(result["request"], **kwargs)
                            self.assertEqual(retry["request"]["messages"], frozen)
                            self.assertEqual(adapter.request(request, **kwargs)["request"]["messages"], frozen)
                            changed = [*messages[:-1], {**messages[-1], "content": '{"has_next":false}'}]
                            self.assertEqual(adapter.request({"messages": changed}, **kwargs)["request"]["messages"][-1],
                                             frozen[-1])
                            trace = [{k: result[k] for k in ("source", "name", "reason")}]
                            adapter.observe(**keys, api_request_id=kwargs["api_request_id"],
                                            request_messages=request["messages"], middleware_trace=trace)
                            adapter.observe(**keys, api_request_id=kwargs["api_request_id"],
                                            request_messages=frozen, middleware_trace=trace)
                    adapter.end(**keys)
                    self.assertIsNone(adapter.request(request, **kwargs))
                records = core.handle(dict(v=1, op="inspect", workspace=workspace))["decisions"]
                expected_rows = [call["expected"] for scenario in scenarios for call in scenario["calls"]]
                self.assertEqual([dict(has_next=r["state"]["has_next"], assignment=r["assignment"], reason=r["reason"])
                                  for r in records], expected_rows)
                self.assertEqual([r["location"] for d in records for r in d["receipts"]
                                  if r["kind"] == "observed"], ["request_payload"])

    def test_catalog_requires_successful_single_initial_page_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            db = Path(temporary) / "ledger.sqlite3"
            adapter = PLUGIN.HermesAdapter(db, "catalog", "contract", "catalog_dynamic")
            keys = dict(session_id="s", task_id="t", turn_id="r")
            adapter.begin(**keys, user_message="sase.goal=all")
            with closing(Core(str(db))) as core:
                for name in ("paginate-continue", "paginate-stop"):
                    version = core.handle(dict(v=1, op="import", workspace="catalog",
                        content=(ROOT / "examples/catalog" / name / "SKILL.md").read_text()))["skill_version"]
                    core.handle(dict(v=1, op="approve", workspace="catalog", skill_version=version))
                for count, requested in ((2, 2), (3, 1)):
                    messages = [{"role": "assistant", "tool_calls": [{"id": "c", "function":
                        {"name": "sase_page", "arguments": json.dumps({"page": requested})}}]},
                        {"role": "tool", "tool_call_id": "c", "content": '{"page":1,"ids":[],"next_cursor":2}'}]
                    self.assertIsNone(adapter.request({"messages": messages}, **keys, api_request_id=f"r{count}",
                        api_call_count=count, api_mode="chat_completions"))
                decisions = core.handle(dict(v=1, op="inspect", workspace="catalog"))["decisions"]
                self.assertEqual([d["eligibility"] for d in decisions], [False, False])
                self.assertEqual([d["state"]["is_first_page"] for d in decisions], ["unknown", False])
