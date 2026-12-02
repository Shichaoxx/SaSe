"""Frozen retail procedures, shared opportunity and per-request credit for the τ² ablation."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ("retail-check-facts", "retail-resolve-scope", "retail-confirm-action")
ARMS = ("native", "static", "dynamic")
MUTATION = re.compile(r"\b(exchange|return|refund|modify|modification|update|change|cancel|swap|replace|switch)\b", re.I)
CORRECTION = re.compile(r"\b(actually|instead|never ?mind|changed my mind|no longer|do not|don't|do not want|keep the order|mix.up|correction)\b", re.I)
CONFIRM = re.compile(r"\b(yes|confirm|please proceed|go ahead|that's correct|that sounds (good|perfect))\b", re.I)
TERMINAL = ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
TAG = "\n\n[SaSe retail procedure for the assistant]\n"


def digest(text):
    return sha256(text.encode()).hexdigest()


def approved_catalog(db, workspace):
    # 把解析限定在当前冻结源码。 / Resolve the Core and skills from the same snapshot.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sase.core import Core
    with closing(Core(db)) as core:
        entries = {}
        for name in SKILLS:
            text = (ROOT / "scripts/tau2-skills" / (name + ".md")).read_text()
            args = dict(v=1, workspace=workspace)
            version = core.handle(dict(**args, op="import", content=text))["skill_version"]
            core.handle(dict(**args, op="approve", skill_version=version))
            body, = core.db.execute("""SELECT s.body FROM active a JOIN skills s ON a.workspace=s.workspace
                AND a.version=s.version WHERE a.workspace=? AND a.name=? AND s.version=?""",
                (workspace, name, version)).fetchone()
            entries[name] = dict(version=version, body=body, sha256=digest(body))
        return entries


def select_skill(utterance, latest_errors=None):
    if CORRECTION.search(utterance):
        return SKILLS[1]
    if latest_errors is not None:
        if any(latest_errors):
            return SKILLS[0]
        if CONFIRM.search(utterance):
            return SKILLS[2]
    return SKILLS[2] if MUTATION.search(utterance) else SKILLS[0]


def wire_reply(data):
    """Reduce a complete JSON or SSE reply to its content and ordered tool calls."""
    try:
        if data.lstrip().startswith(b"data:"):
            text, tools, done = "", {}, False
            for line in data.decode().splitlines():
                if not line.startswith("data:"):
                    continue
                item = line[5:].strip()
                if item == "[DONE]":
                    done = True
                    break
                for choice in json.loads(item).get("choices", []):
                    if choice["index"] != 0:
                        return None
                    delta = choice.get("delta", {})
                    text += delta.get("content") or ""
                    for fragment in delta.get("tool_calls") or []:
                        part = tools.setdefault(fragment["index"], {"id":"", "name":"", "arguments":""})
                        part["id"] += fragment.get("id") or ""
                        for key in ("name","arguments"):
                            part[key] += fragment.get("function", {}).get(key) or ""
            if not done:
                return None
            calls = [tools[i] for i in sorted(tools)]
        else:
            choice, = json.loads(data)["choices"]
            msg = choice["message"]
            text = msg.get("content") or ""
            calls = [{**c["function"], "id":c.get("id")} for c in msg.get("tool_calls") or []]
        actions = [{"id":c["id"],"name":c["name"], "arguments":json.loads(c["arguments"])} for c in calls]
        return {"actions":actions, "text_sha256":digest(text)}
    except (ValueError, TypeError, KeyError, UnicodeError):
        return None


class Opportunity:
    def __init__(self, arm, catalog):
        if arm not in ARMS:
            raise ValueError("unknown retail arm")
        self.arm, self.catalog = arm, catalog
        self.initial, self.latest = None, []
        self.user_count = 0
        self.generation = 0
        self.boundary = None
        self.pending = None
        self.requests = []
        self.lock = Lock()

    def start_generation(self):
        self.generation += 1

    def tools(self, batch):
        self.latest = [{"id": t.id, "error": t.error} for t in batch]

    def user(self, message):
        if any(token in message for token in TERMINAL):
            return
        self.user_count += 1
        if self.initial is None:
            self.initial = message
        if self.boundary is not None or not self.latest:
            return
        static = select_skill(self.initial)
        dynamic = select_skill(message, [t["error"] for t in self.latest])
        selected = {"native": None, "static": static, "dynamic": dynamic}[self.arm]
        self.boundary = dict(user_number=self.user_count, user_sha256=digest(message),
                             initial_sha256=digest(self.initial), latest_tools=self.latest,
                             static_skill=static, dynamic_skill=dynamic, selected=selected)
        self.pending = message

    def prepare(self, body):
        with self.lock:
            record = {"call": len(self.requests)+1, "generation":self.generation, "opportunity": False, "body_sha256": None}
            messages = body.get("messages") or []
            system = messages[0] if messages and isinstance(messages[0], dict) else {}
            unique = (system.get("role") == "system" and isinstance(system.get("content"), str)
                      and sum(isinstance(m,dict) and m.get("role")=="system" for m in messages)==1)
            system_text = system.get("content") if unique else None
            record["leading_system_sha256"] = digest(system_text) if unique else None
            if unique and TAG in system_text:
                raise ValueError("previous retail procedure persisted in the native system message")
            if self.pending is not None:
                expected, self.pending = self.pending, None
                record["opportunity"] = True
                user = messages[-1] if messages and isinstance(messages[-1],dict) else {}
                text = user.get("content")
                exact = user.get("role")=="user" and isinstance(text,str) and expected in text
                record.update(customer_visible=exact, unique_leading_system=unique,
                              native_system=system_text, outbound_system=system_text,
                              customer_wire_sha256=digest(text) if isinstance(text,str) else None)
                selected = self.boundary["selected"]
                if exact and unique and selected:
                    skill = self.catalog[selected]
                    final_system = system_text + TAG + skill["body"]
                    body = {**body, "messages": [{**system, "content": final_system}, *messages[1:]]}
                    record.update(skill_version=skill["version"], outbound_system=final_system,
                                  body_sha256=digest(body["messages"][0]["content"][len(system_text+TAG):]))
                others=lambda batch: digest(json.dumps(batch[1:],sort_keys=True,ensure_ascii=False))
                record.update(other_messages_before=others(messages),other_messages_sent=others(body["messages"]))
            encoded = json.dumps(body, ensure_ascii=False).encode()
            record["outbound_sha256"] = sha256(encoded).hexdigest()
            self.requests.append(record)
            return encoded, record

    def result(self):
        return dict(arm=self.arm, boundary=self.boundary, catalog=self.catalog, requests=self.requests)


def local_metrics(evidence, simulation):
    boundary = evidence["boundary"]
    rows = [r for r in evidence["requests"] if r["opportunity"]]
    if len(rows) > 1 or (rows and boundary is None):
        raise ValueError("duplicate or unscoped opportunity receipt")
    record = rows[0] if rows else {}
    selected = (boundary or {}).get("selected")
    body_hash = record.get("body_sha256")
    if body_hash and (not selected or evidence["catalog"][selected]["sha256"] != body_hash
                      or evidence["catalog"][selected]["version"] != record.get("skill_version")):
        raise ValueError("receipt does not match approved procedure")
    if record:
        if record["other_messages_before"]!=record["other_messages_sent"]:
            raise ValueError("non-system messages changed on the wire")
        before=record["native_system"]
        if record["unique_leading_system"]:
            if digest(before)!=record["leading_system_sha256"]:
                raise ValueError("native leading system digest mismatch")
            expected=before+TAG+evidence["catalog"][selected]["body"] if body_hash else before
            if record["outbound_system"]!=expected:
                raise ValueError("outgoing system differs from the registered exact placement")
        elif body_hash or record["outbound_system"] is not None:
            raise ValueError("ambiguous leading system")
    result = dict(opportunity=bool(boundary), request=record.get("call"), exposed=bool(body_hash and record.get("status")==200),
                  selected=selected, native_system_sha256=record.get("leading_system_sha256"), action=None, tool_success=None, tool_results=[], db=(simulation["reward_info"].get("db_check") or {}).get("db_match"),
                  communicate_checks=simulation["reward_info"].get("communicate_checks"), local_reason="no_opportunity")
    if not boundary:
        return result
    messages = simulation["messages"]
    users = [(i, m) for i,m in enumerate(messages) if m["role"]=="user" and isinstance(m.get("content"),str)]
    index, user = users[boundary["user_number"]-1]
    if digest(user["content"]) != boundary["user_sha256"] or any(t in user["content"] for t in TERMINAL):
        raise ValueError("receipt does not match a nonterminal official customer turn")
    if digest(users[0][1]["content"]) != boundary["initial_sha256"]:
        raise ValueError("initial customer turn mismatch")
    recent = None
    for k in range(index - 1, -1, -1):
        if messages[k]["role"] == "tool":
            end = k + 1
            while k > 0 and messages[k-1]["role"] == "tool":
                k -= 1
            recent = [{"id":m["id"],"error":m["error"]} for m in messages[k:end]]
            break
    if recent != boundary["latest_tools"]:
        raise ValueError("official tool batch differs from decision facts")
    result["local_reason"] = "unverified_request_or_reply"
    if not record.get("customer_visible") or not record.get("unique_leading_system") or record.get("status")!=200 or not record.get("wire_reply"):
        return result
    if sum(r["generation"]==record["generation"] for r in evidence["requests"]) != 1:
        result["local_reason"]="multiple_requests_for_same_official_reply"
        return result
    if selected and not result["exposed"]:
        return result
    if index+1 >= len(messages) or messages[index+1]["role"]!="assistant":
        return result
    assistant = messages[index+1]
    calls = assistant.get("tool_calls") or []
    matching = [{"id":c["id"],"name":c["name"],"arguments":c["arguments"]} for c in calls]
    wire = record["wire_reply"]
    if wire["actions"] != matching or (not calls and wire["text_sha256"] != digest(assistant.get("content") or "")):
        return result
    result.update(action=([c["name"] for c in calls] or ["text"]), local_reason="text_reply")
    if not calls:
        return result
    expected = {c["id"] for c in calls}
    following = []
    for m in messages[index+2:]:
        if m["role"] != "tool":
            break
        following.append(m)
    if len(expected)!=len(calls) or len(following)!=len(calls) or {m["id"] for m in following}!=expected:
        result["local_reason"]="incomplete_tool_batch"
        return result
    result["tool_results"]=[{"id":m["id"],"success":not m["error"]} for m in following]
    if len(calls)==1:
        result.update(tool_success=not following[0]["error"], local_reason="one_tool")
    else:
        result["local_reason"]="parallel_batch"
    return result
