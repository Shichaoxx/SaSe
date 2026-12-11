"""跨域在线检索与离线信用账本。 / Multi-domain online retrieval and post-replay credit."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import sys
from threading import Lock

from tau2_policy import CONFIRM, CORRECTION, TERMINAL, digest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ARMS = ("native", "task_static", "step_oneshot", "step_dynamic", "step_dynamic_evolve")
DOMAINS = ("retail", "airline", "telecom")
TAG = "\n\n[SaSe approved procedure for this assistant request]\n"
SKIP = "skip"
SKILL_SHA256 = {
    "airline-check-facts": "dd7037eef8fbfa06c724812307bc41b4526c0186f4448161dd69519f97c126c8",
    "airline-confirm-action": "d90611af69907948fba2abe4e5da0f06534dec5325ff1620fe2fa2493801bb3e",
    "airline-resolve-scope": "f605639349900cef87d6922b7b5c52e63203c93fe3b0e41dfd744e2d7ae51bb0",
    "retail-check-facts": "2efb687d3f3d768785b3a3bb59636c9d32dad27ed7167392fda533c206e313c9",
    "retail-confirm-action": "70bd0cd3c4bf23c6583f8a059501271477c66fd70df012a2bdcdcd62dce45f71",
    "retail-resolve-scope": "f353a9386dfe22826f863dcf284ef30599351c75b0b2cd3cad4c2d2fd37ef76a",
    "telecom-check-facts": "a7d4c46d8542471003282f156d843c62b27ed82825886bd52ee26111a6c96aff",
    "telecom-confirm-action": "19291700550df2ef1283e70915f0f5db8b9e6a031f61f1b8a9b3306fdb53c7a9",
    "telecom-resolve-scope": "a44a5d3ecabd9b5abff6b01138622c2b38ed9a0c2d7fb79cd796829e072ad5f2",
}
MUTATION = re.compile(r"\b(book|modify|change|cancel|exchange|return|refund|update|replace|switch|pay|activate|suspend|enable|disable|remove|add|upgrade)\b", re.I)
KNOWN_ERROR = re.compile(r"\b(fail(?:ed|ure)?|error|did not work|still not working)\b", re.I)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _pinned(domain):
    from sase.core import parse_skill
    if domain not in DOMAINS:
        raise ValueError("unsupported retail, airline or telecom domain")
    catalog = {}
    for name, fingerprint in SKILL_SHA256.items():
        if not name.startswith(domain + "-"):
            continue
        content = (ROOT / "scripts/tau2-skills" / (name + ".md")).read_bytes().decode()
        parsed, body = parse_skill(content)
        if parsed != name or digest(content) != fingerprint:
            raise ValueError(f"frozen skill differs: {name}")
        catalog[name] = (content, dict(body=body, sha256=digest(body), version=name+"@"+fingerprint))
    return catalog


def approved_catalog(domain, db, workspace):
    """实际执行 Core 的导入与批准。 / Bind each frozen entry to an active Core version."""
    from sase.core import Core
    pinned = _pinned(domain)
    with closing(Core(Path(db))) as core:
        for name, (content, skill) in pinned.items():
            req = dict(v=1, workspace=workspace)
            version = core.handle(dict(**req, op="import", content=content))["skill_version"]
            core.handle(dict(**req, op="approve", skill_version=version))
            saved = core.db.execute("""SELECT s.version,s.body FROM active a JOIN skills s USING(workspace,name,version)
                                       WHERE a.workspace=? AND a.name=?""", (workspace, name)).fetchone()
            if not saved or tuple(saved) != (skill["version"], skill["body"]):
                raise ValueError(f"approval did not activate {name}")
    return {name: data for name, (_, data) in pinned.items()}


def _frozen_catalog(domain, catalog):
    if catalog != {name: data for name, (_, data) in _pinned(domain).items()}:
        raise ValueError("catalog differs from pinned approved versions")


def _user_state(text):
    if CORRECTION.search(text):
        return "revised_scope"
    if KNOWN_ERROR.search(text):
        return "reported_problem"
    if CONFIRM.search(text):
        return "confirmation"
    if MUTATION.search(text):
        return "change_request"
    return "information_request"


def _base(domain, state):
    role = {"revised_scope": "resolve-scope", "confirmation": "confirm-action", "change_request": "confirm-action"}
    return domain + "-" + role.get(state, "check-facts")


def _tool_kind(name):
    verb = name.partition("_")[0]
    if verb in {"find", "get", "list", "search", "check", "lookup", "diagnose", "show", "calculate"}:
        return "read"
    if verb in {"add", "book", "cancel", "change", "create", "disable", "enable", "exchange", "modify",
                "pay", "remove", "reset", "return", "send", "set", "suspend", "transfer", "update"}:
        return "write"
    return "other"


def _project(domain, stage, trigger, intent, outcome, kind):
    features = dict(stage=stage, trigger=trigger, latest_user_intent=intent,
                    latest_tool_outcome=outcome, latest_tool_kind=kind)
    bucket = "/".join(features.values())
    if intent == "revised_scope" and (trigger == "user" or kind == "read" or outcome == "error"):
        choice = domain+"-resolve-scope"
    elif outcome == "error":
        choice = domain+"-check-facts"
    elif trigger == "tools" and not (intent == "confirmation" and kind == "read"):
        choice = SKIP
    else:
        choice = _base(domain, intent)
    return bucket, features, choice


def _empty(domain):
    return {"domain": domain, "revision": 0, "scores": {}}


def _choose(domain, state, primary, history):
    # 先验偏向冻结规则。每项历史任务的局部和终局证据各占一票。 / Each prior task contributes at most one vote per signal.
    alternatives = [primary, *[k for k in (*sorted(s for s in SKILL_SHA256 if s.startswith(domain+"-")), SKIP) if k != primary]]
    ranking = {}
    for action in alternatives:
        h = history["scores"].get(state, {}).get(action, {})
        signed = (2*h.get("local_sum", 0)-h.get("local_n", 0)) + (2*h.get("global_sum", 0)-h.get("global_n", 0))
        n = h.get("local_n", 0) + h.get("global_n", 0)
        ranking[action] = (float(signed) + (0.5 if action == primary else 0)) / (1 + n)
    # 未观察过的替代动作依次优先暂缓、检查事实、其他技能。 / Prefer skipping on ties among unexplored alternatives.
    priorities = [primary, SKIP, domain+"-check-facts", *alternatives]
    return max(alternatives, key=lambda a: (ranking[a], -priorities.index(a))), ranking


class Policy:
    def __init__(self, domain, arm, catalog, *, run_id, history=None):
        if arm not in ARMS or not isinstance(run_id, str) or not run_id:
            raise ValueError("invalid strategy or run identity")
        _frozen_catalog(domain, catalog)
        self.domain, self.arm, self.run_id = domain, arm, run_id
        self.catalog = deepcopy(catalog)
        self.history = deepcopy(history) if history is not None else _empty(domain)
        if self.history["domain"] != domain or not isinstance(self.history["revision"], int):
            raise ValueError("invalid history snapshot")
        if arm != "step_dynamic_evolve" and self.history != _empty(domain):
            raise ValueError("only the evolution arm may use historical credit")
        self.generation = 0
        self.initial = self.current = None
        self.intent = "unobserved"
        self.tool_outcome = self.tool_kind = "none"
        self.oneshot = False
        self.decisions, self.requests = [], []
        self._wire_lock = Lock()

    def start_generation(self):
        self.generation += 1
        self.current = None

    def user(self, text):
        if not isinstance(text, str) or not text.strip() or any(t in text for t in TERMINAL):
            return
        phase = "initial" if self.initial is None else "step"
        self.intent = _user_state(text)
        if self.initial is None:
            self.initial = _base(self.domain, self.intent)
        self._observe(phase, {"kind": "user", "sha256": digest(text)}, text=text)

    def tools(self, batch):
        if not batch:
            return
        facts = []
        for t in batch:
            if getattr(t, "requestor", None) not in (None, "assistant"):
                return
            if not isinstance(t.id, str) or not t.id or type(t.error) is not bool:
                return
            fact = {"id": t.id, "error": t.error}
            if isinstance(getattr(t, "name", None), str):
                fact["name"] = t.name
            facts.append(fact)
        if len({t["id"] for t in facts}) != len(facts):
            return
        self.tool_outcome = "error" if any(t["error"] for t in facts) else "success"
        kinds = {_tool_kind(t.get("name", "")) for t in facts}
        self.tool_kind = next(iter(kinds)) if len(kinds) == 1 else "mixed"
        self._observe("step", {"kind": "tools", "tools": facts})

    def _observe(self, phase, anchor, text=None):
        if not self.generation or self.current is not None:
            raise ValueError("one authoritative input is required per generation")
        stage = "after_tool" if self.tool_outcome != "none" else "initial" if phase == "initial" else "before_tool"
        state, features, primary = _project(self.domain, stage, anchor["kind"], self.intent,
                                            self.tool_outcome, self.tool_kind)
        base = _base(self.domain, self.intent)
        ranking = {}
        if self.arm == "native":
            choice, reason = SKIP, "native"
        elif self.arm == "task_static":
            choice, reason = self.initial or SKIP, "first_customer_selection"
        elif self.arm == "step_oneshot":
            if self.oneshot or stage != "after_tool" or anchor["kind"] != "user":
                choice, reason = SKIP, "oneshot_used" if self.oneshot else "await_first_post_tool_customer"
            else:
                choice, reason = primary, "first_post_tool_customer"
                self.oneshot = True
        else:
            choice, reason = primary, "state_gate"
            if self.arm == "step_dynamic_evolve":
                choice, ranking = _choose(self.domain, state, primary, self.history)
                if choice != primary:
                    reason = "prior_official_credit"
        identifier = digest(encode([self.run_id, self.generation, anchor]))
        event = dict(decision_id=identifier, generation=self.generation, phase=phase, state=state,
                     state_bucket=state, state_features=features, anchor=anchor,
                     opportunity=True, arm=self.arm, base_skill=base, static_skill=self.initial, base_choice=primary,
                     selected_skill=None if choice == SKIP else choice, decision="skip" if choice == SKIP else "inject",
                     reason=reason, candidates=sorted([*self.catalog, SKIP]), scores=ranking,
                     history_revision=self.history["revision"])
        self.decisions.append(event)
        self.current = (event, text)

    def prepare(self, body):
        with self._wire_lock:
            return self._prepare(body)

    def _prepare(self, body):
        messages = body.get("messages", [])
        first = messages[0] if messages else {}
        unique = (first.get("role") == "system" and isinstance(first.get("content"), str) and
                  sum(m.get("role") == "system" for m in messages) == 1)
        before = first.get("content") if unique else None
        if any(TAG in m.get("content", "") for m in messages if m.get("role") == "system" and isinstance(m.get("content"), str)):
            raise ValueError("temporary procedure persisted in input system")
        event, text = self.current if self.current else ({}, None)
        anchor = event.get("anchor", {})
        if anchor.get("kind") == "user":
            last = messages[-1] if messages else {}
            visible = last.get("role") == "user" and isinstance(last.get("content"), str) and text in last["content"]
        elif anchor.get("kind") == "tools":
            trailing = []
            for m in reversed(messages):
                if m.get("role") != "tool":
                    break
                trailing.append(m.get("tool_call_id"))
            visible = list(reversed(trailing)) == [t["id"] for t in anchor["tools"]]
        else:
            visible = False
        retry = any(r["generation"] == self.generation for r in self.requests)
        chosen = self.initial if self.arm == "task_static" else event.get("selected_skill")
        send = chosen if unique and (self.arm == "task_static" or (visible and not retry)) else None
        after = before
        outgoing = body
        if send:
            after = before + TAG + self.catalog[send]["body"]
            outgoing = {**body, "messages": [{**first, "content": after}, *messages[1:]]}
        raw = json.dumps(outgoing, ensure_ascii=False).encode()
        rec = dict(call=len(self.requests)+1, generation=self.generation, decision_id=event.get("decision_id"),
                   anchor_visible=visible, retry=retry, unique_leading_system=unique, native_system=before,
                   outbound_system=after, full_native_system_sha256=digest(before) if unique else None,
                   outbound_system_sha256=digest(after) if unique else None,
                   other_messages_before=digest(encode(messages[1:] if unique else messages)),
                   other_messages_sent=digest(encode(outgoing["messages"][1:] if unique else outgoing["messages"])),
                   outbound_sha256=sha256(raw).hexdigest(), selected_skill=chosen, sent_skill=send,
                   body_sha256=self.catalog[send]["sha256"] if send else None,
                   skill_version=self.catalog[send]["version"] if send else None)
        self.requests.append(rec)
        return raw, rec

    def result(self):
        with self._wire_lock:
            return deepcopy(dict(domain=self.domain, arm=self.arm, run_id=self.run_id, catalog=self.catalog,
                                 history_revision=self.history["revision"], history_sha256=digest(encode(self.history)),
                                 decisions=self.decisions, requests=self.requests))


def _agent_message(message, role):
    return message.get("role") == role and message.get("requestor") in (None, "assistant")


def _anchor_ends(messages, anchor):
    if anchor["kind"] == "user":
        return [i for i, m in enumerate(messages) if m.get("role") == "user" and not m.get("tool_calls")
                and isinstance(m.get("content"), str) and digest(m["content"]) == anchor["sha256"]]
    facts = [(t["id"], t["error"]) for t in anchor["tools"]]
    matches = []
    for i in range(len(messages)-len(facts)+1):
        batch = messages[i:i+len(facts)]
        if all(_agent_message(t, "tool") for t in batch):
            if [(t.get("id"), t.get("error")) for t in batch] != facts:
                continue
            previous = messages[i-1] if i else {}
            called = previous.get("tool_calls") or []
            if _agent_message(previous, "assistant") and {c["id"] for c in called} == {k for k, _ in facts} and len(called) == len(facts):
                matches.append(i+len(facts)-1)
    return matches


def _validate_request(r, catalog):
    before, after = r["native_system"], r["outbound_system"]
    if r["other_messages_before"] != r["other_messages_sent"]:
        raise ValueError("non-system messages changed")
    chosen = r["sent_skill"]
    if not r["unique_leading_system"]:
        if before is not None or after is not None or chosen:
            raise ValueError("unverified system placement")
    else:
        if not isinstance(before, str) or TAG in before or digest(before) != r["full_native_system_sha256"]:
            raise ValueError("native system does not match receipt")
        expected = before
        if chosen:
            if chosen != r["selected_skill"] or chosen not in catalog:
                raise ValueError("unapproved skill in request")
            skill = catalog[chosen]
            if skill["version"] != r["skill_version"] or skill["sha256"] != r["body_sha256"]:
                raise ValueError("skill fingerprint mismatch")
            expected += TAG + skill["body"]
        if after != expected or digest(after) != r["outbound_system_sha256"]:
            raise ValueError("temporary system does not match approved body")
    if not chosen and (r["body_sha256"] is not None or r["skill_version"] is not None):
        raise ValueError("unexpected body for skip")


def _next(row, anchor, requests, messages):
    if len(requests) != 1:
        return "multiple_requests" if requests else "no_request"
    r = requests[0]
    if not r["anchor_visible"] or not r["unique_leading_system"] or r.get("status") != 200 or not r.get("wire_reply"):
        return "unverified_request_or_reply"
    if row["selected_skill"] and not row["exposed"]:
        return "unverified_delivery"
    ends = _anchor_ends(messages, anchor)
    if len(ends) != 1:
        return "ambiguous_or_missing_official_anchor"
    i = ends[0]+1
    if i >= len(messages) or not _agent_message(messages[i], "assistant"):
        return "missing_official_reply"
    reply = messages[i]
    calls = reply.get("tool_calls") or []
    if not all(c.get("requestor") in (None, "assistant") for c in calls):
        return "wrong_tool_requestor"
    ordered = [{k: c.get(k) for k in ("id", "name", "arguments")} for c in calls]
    wire = r["wire_reply"]
    if wire["actions"] != ordered or (not calls and wire["text_sha256"] != digest(reply.get("content") or "")):
        return "wire_reply_mismatch"
    row.update(next_action=[c["name"] for c in calls] or ["text"], next_reply_matched=True)
    if not calls:
        return "text_reply"
    linked = {}
    for msg in messages[i+1:]:
        if not _agent_message(msg, "tool"):
            break
        if msg.get("id") in linked or type(msg.get("error")) is not bool:
            return "incomplete_tool_batch"
        linked[msg.get("id")] = not msg["error"]
    ids = [c["id"] for c in calls]
    if None in ids or len(set(ids)) != len(ids) or set(ids) != set(linked):
        return "incomplete_tool_batch"
    row["tool_results"] = [{"id": cid, "success": linked[cid]} for cid in ids]
    if len(ids) > 1:
        return "parallel_batch"
    row["tool_success"] = linked[ids[0]]
    row["local_credit"] = float(linked[ids[0]])
    return "one_tool"


def local_metrics(evidence, simulation):
    """逐机会核对官方消息与实际 HTTP 回执。 / Match official turns to complete provider replies, with explicit unknowns."""
    domain, arm = evidence["domain"], evidence["arm"]
    if arm not in ARMS:
        raise ValueError("unregistered arm")
    catalog = evidence["catalog"]
    _frozen_catalog(domain, catalog)
    decisions = {}
    for event in evidence["decisions"]:
        did = event["decision_id"]
        if did in decisions or did != digest(encode([evidence["run_id"], event["generation"], event["anchor"]])):
            raise ValueError("invalid/duplicate decision identity")
        if event["arm"] != arm or event["history_revision"] != evidence["history_revision"]:
            raise ValueError("different arm or knowledge revision")
        if event["selected_skill"] not in (None, *catalog) or (arm == "native" and event["selected_skill"]):
            raise ValueError("decision not supported by frozen catalog/arm")
        decisions[did] = event
    grouped = defaultdict(list)
    calls_by_gen = defaultdict(int)
    for index, r in enumerate(evidence["requests"], 1):
        _validate_request(r, catalog)
        g, did = r["generation"], r["decision_id"]
        if r["call"] != index or r["retry"] != bool(calls_by_gen[g]):
            raise ValueError("request order or retry flag differs")
        calls_by_gen[g] += 1
        if did is None:
            if r.get("sent_skill") and arm != "task_static":
                raise ValueError("unscoped injection")
            continue
        if did not in decisions or decisions[did]["generation"] != g or decisions[did]["selected_skill"] != r["selected_skill"]:
            raise ValueError("request outside its decision scope")
        grouped[did].append(r)
    rows = []
    for did, d in decisions.items():
        reqs = grouped[did]
        sent = [r for r in reqs if r.get("sent_skill")]
        received = [r for r in sent if r.get("status") == 200]
        row = {k: d[k] for k in ("decision_id", "generation", "phase", "state", "state_bucket", "state_features",
                                  "arm", "opportunity", "selected_skill", "decision", "reason")}
        row.update(attempted_sha256=sent[0]["body_sha256"] if sent else None,
                   received_sha256=received[0]["body_sha256"] if received else None,
                   exposed=bool(received), request_count=len(reqs), received_requests=len(received),
                   next_reply_matched=False, next_action=None, tool_success=None, tool_results=[], local_credit=None)
        row["local_reason"] = _next(row, d["anchor"], reqs, simulation["messages"])
        # 暂缓也要有唯一成功且可归属的原始出站请求。 / A skip enters learning only with a unique, matched exchange.
        row["credit_eligible"] = row["next_reply_matched"] and (row["exposed"] or d["decision"] == "skip")
        rows.append(row)
    return rows


_SCHEMA = """
CREATE TABLE IF NOT EXISTS completed (
 domain TEXT NOT NULL, task_id TEXT NOT NULL, run_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
 revision INTEGER NOT NULL, event_count INTEGER NOT NULL, PRIMARY KEY(domain,task_id), UNIQUE(domain,run_id),
 UNIQUE(domain,revision));
CREATE TABLE IF NOT EXISTS credit_events (
 domain TEXT NOT NULL, revision INTEGER NOT NULL, decision_id TEXT NOT NULL,
 state TEXT NOT NULL, choice TEXT NOT NULL, exposed INTEGER NOT NULL, credit_eligible INTEGER NOT NULL,
 local_credit REAL, global_credit REAL, local_reason TEXT NOT NULL, PRIMARY KEY(domain,decision_id));
CREATE TABLE IF NOT EXISTS scores (
 domain TEXT NOT NULL, state TEXT NOT NULL, choice TEXT NOT NULL, exposures INTEGER NOT NULL,
 local_n INTEGER NOT NULL, local_sum REAL NOT NULL, global_n INTEGER NOT NULL, global_sum REAL NOT NULL,
 PRIMARY KEY(domain,state,choice));
"""


def _snapshot(db, domain):
    revision, = db.execute("SELECT COALESCE(MAX(revision),0) FROM completed WHERE domain=?", (domain,)).fetchone()
    scores = {}
    for state, choice, *values in db.execute("""SELECT state,choice,exposures,local_n,local_sum,global_n,global_sum
                                                FROM scores WHERE domain=? ORDER BY state,choice""", (domain,)):
        scores.setdefault(state,{})[choice] = dict(zip(("exposures","local_n","local_sum","global_n","global_sum"), values))
    return {"domain":domain, "revision":revision, "scores":scores}


def history_snapshot(db, domain):
    if domain not in DOMAINS:
        raise ValueError("unsupported credit domain")
    path = Path(db)
    if not path.exists():
        return _empty(domain)
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True, timeout=30)) as con:
        con.execute("BEGIN")
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='completed'").fetchone():
            return _empty(domain)
        return _snapshot(con, domain)


def apply_official_credit(db, verified_row, trial_dir):
    """仅由官方复评分调度器调用。 / Consume a verified result atomically after, never during, its trial."""
    directory = Path(trial_dir)
    raw_sim = (directory/"simulation.json").read_bytes()
    raw_evidence = (directory/"receipt.json").read_bytes()
    sim, evidence = json.loads(raw_sim), json.loads(raw_evidence)
    domain, task = verified_row["domain"], str(verified_row["task_id"])
    run = verified_row.get("credit_run_id", verified_row["run_id"])
    score = verified_row["official_rescore"]
    if (verified_row["arm"] != evidence["arm"] or evidence["arm"] != "step_dynamic_evolve" or
            evidence["domain"] != domain or evidence["run_id"] != run or str(sim["task_id"]) != task or
            type(score) not in (int, float) or not 0 <= score <= 1 or score != sim["reward_info"]["reward"] or
            sha256(raw_sim).hexdigest() != verified_row["trajectory_sha256"] or
            sha256(raw_evidence).hexdigest() != verified_row["receipt_sha256"]):
        raise ValueError("official replay row does not match the archived trial")
    rows = local_metrics(evidence, sim)
    fingerprint = digest(encode([domain, task, run, score, verified_row["trajectory_sha256"], verified_row["receipt_sha256"]]))
    with closing(sqlite3.connect(db, timeout=30)) as con:
        con.executescript(_SCHEMA)
        con.execute("BEGIN IMMEDIATE")
        existing = con.execute("""SELECT task_id,run_id,fingerprint,revision,event_count FROM completed
                                  WHERE domain=? AND (task_id=? OR run_id=?)""", (domain,task,run)).fetchall()
        if existing:
            if len(existing) != 1 or existing[0][:3] != (task,run,fingerprint):
                raise ValueError("different replay already consumed this task or run")
            return dict(domain=domain, task_id=task, revision=existing[0][3], events=existing[0][4], applied=False)
        prior = _snapshot(con,domain)
        if prior["revision"] != evidence["history_revision"] or digest(encode(prior)) != evidence["history_sha256"]:
            raise ValueError("trial began under another knowledge revision")
        revision = prior["revision"]+1
        grouped = defaultdict(list)
        for row in rows:
            choice = row["selected_skill"] or SKIP
            eligible = row["credit_eligible"]
            local = row["local_credit"] if eligible else None
            con.execute("INSERT INTO credit_events VALUES(?,?,?,?,?,?,?,?,?,?)", (
                domain,revision,row["decision_id"],row["state"],choice,int(row["exposed"]),int(eligible),
                local,score if eligible else None,row["local_reason"]))
            if eligible:
                grouped[row["state"],choice].append(row)
        for (state, choice), records in grouped.items():
            # 每题每一类决策最多贡献一次终局分；局部按该类可判决策的均值。 / Do not overweight a long trajectory.
            known = [r["local_credit"] for r in records if r["local_credit"] is not None]
            delta = (sum(r["exposed"] for r in records), bool(known), sum(known)/len(known) if known else 0, 1, score)
            con.execute("""INSERT INTO scores VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(domain,state,choice) DO UPDATE SET
                           exposures=exposures+excluded.exposures, local_n=local_n+excluded.local_n,
                           local_sum=local_sum+excluded.local_sum, global_n=global_n+excluded.global_n,
                           global_sum=global_sum+excluded.global_sum""", (domain,state,choice,*delta))
        con.execute("INSERT INTO completed VALUES(?,?,?,?,?,?)", (domain,task,run,fingerprint,revision,len(rows)))
        con.commit()
    return dict(domain=domain,task_id=task,revision=revision,events=len(rows),applied=True)
