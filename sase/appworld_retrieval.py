"""One approved procedure at the first completed AppWorld tool round."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from .core import Core, encode, identifier


SKILL_ROOT = Path(__file__).resolve().parents[1] / "examples" / "appworld"
INSPECT = "appworld-inspect-parameters"
REPAIR = "appworld-repair-call"
VERIFY = "appworld-verify-result"
SKILLS = (INSPECT, REPAIR, VERIFY)
ARMS = ("native", "catalog_fixed", "catalog_static", "catalog_dynamic")
STATE_CHANGE = "catalog_state_change"


def _intent(instruction):
    if not instruction.strip():
        return "unknown"
    if re.search(r"\b(fix|repair|correct|debug|troubleshoot|failed|failure|mistake)\b", instruction, re.I):
        return "repair"
    if re.search(r"\b(verify|confirm|create|add|send|transfer|remove|delete|change|update|"
                 r"schedule|move|rename|mark|pay|buy|order|cancel|set|save|share|post)\b", instruction, re.I):
        return "verify"
    return "inspect"


def _feedback(operation, app_present, api_present, ok):
    if operation == "unknown" or ok is None:
        return "unknown"
    if not ok:
        return "repair"
    if operation == "list":
        return "inspect"
    if not (app_present and api_present):
        return "unknown"
    return "inspect" if operation == "describe" else "verify"


class AppWorldRetrieval:
    def __init__(self, db: Path, workspace: str, arm: str, instruction: str):
        self.db = Path(db)
        self.workspace = identifier({"workspace": workspace}, "workspace")
        if arm not in (*ARMS, STATE_CHANGE):
            raise ValueError("unknown AppWorld arm")
        self.arm = arm
        intent = _intent(instruction)
        versions = {}
        core = Core(self.db)
        try:
            if arm != "native":
                for name in SKILLS:
                    candidate = core.handle(dict(v=1, op="import", workspace=workspace,
                                                 content=(SKILL_ROOT / name / "SKILL.md").read_text()))
                    version = candidate["skill_version"]
                    if version.partition("@")[0] != name:
                        raise ValueError("unexpected AppWorld skill name")
                    versions[name] = version
            with core.db:
                core.db.execute("BEGIN IMMEDIATE")
                core.db.execute("""CREATE TABLE IF NOT EXISTS appworld_trials (
                    workspace TEXT PRIMARY KEY, arm TEXT NOT NULL, intent TEXT NOT NULL,
                    candidates TEXT NOT NULL, decision TEXT)""")
                core.db.execute("""CREATE TABLE IF NOT EXISTS appworld_feedback (
                    id INTEGER PRIMARY KEY, workspace TEXT NOT NULL, operation TEXT NOT NULL,
                    app_present INTEGER NOT NULL, api_present INTEGER NOT NULL, ok INTEGER,
                    state TEXT NOT NULL)""")
                core.db.execute("""CREATE INDEX IF NOT EXISTS appworld_feedback_workspace
                    ON appworld_feedback(workspace, id)""")
                if arm == STATE_CHANGE:
                    core.db.execute("""CREATE TABLE IF NOT EXISTS appworld_change_facts (
                        event_id INTEGER PRIMARY KEY, source_call INTEGER NOT NULL)""")
                    core.db.execute("""CREATE TABLE IF NOT EXISTS appworld_change_rounds (
                        workspace TEXT NOT NULL, source_call INTEGER NOT NULL, state TEXT NOT NULL,
                        feedback_ids TEXT NOT NULL, PRIMARY KEY(workspace,source_call))""")
                trial = (arm, intent, encode(versions))
                prior = core.db.execute("SELECT arm,intent,candidates FROM appworld_trials WHERE workspace=?",
                                        (workspace,)).fetchone()
                if prior and tuple(prior) != trial:
                    raise ValueError("AppWorld workspace has a different frozen trial")
                if not prior:
                    # 审批和登记在同一事务完成。 / Approve and register the frozen catalog atomically.
                    for version in versions.values():
                        core._approve({"skill_version": version}, workspace)
                    core.db.execute("INSERT INTO appworld_trials VALUES(?,?,?,?,NULL)", (workspace, *trial))
        finally:
            core.close()

    def observe(self, tool: str, app: str | None, api: str | None, ok: bool, *, source_call=None):
        operation = tool if tool in ("list", "describe", "call") else "unknown"
        app_present = isinstance(app, str) and bool(app.strip())
        api_present = isinstance(api, str) and bool(api.strip())
        ok = ok if type(ok) is bool else None
        state = _feedback(operation, app_present, api_present, ok)
        with closing(sqlite3.connect(self.db)) as conn, conn:
            event = conn.execute("""INSERT INTO appworld_feedback
                (workspace,operation,app_present,api_present,ok,state) VALUES(?,?,?,?,?,?)""",
                         (self.workspace, operation, app_present, api_present, ok, state))
            if self.arm == STATE_CHANGE:
                if type(source_call) is not int or source_call < 1:
                    raise ValueError("state-change feedback requires its source model call")
                conn.execute("INSERT INTO appworld_change_facts VALUES(?,?)", (event.lastrowid, source_call))

    def next_hint(self, *, request_call=None) -> str | None:
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            arm, intent, frozen, prior = conn.execute(
                "SELECT arm,intent,candidates,decision FROM appworld_trials WHERE workspace=?",
                (self.workspace,)).fetchone()
            if prior:
                return None
            facts_query = "SELECT id,state FROM appworld_feedback WHERE workspace=?"
            params = [self.workspace]
            if arm == STATE_CHANGE:
                if type(request_call) is not int or request_call < 1:
                    raise ValueError("state-change requests require a model call number")
                # 仅当前请求的紧邻工具轮有资格。 / Only the immediately preceding completed tool batch qualifies.
                facts_query += " AND id IN (SELECT event_id FROM appworld_change_facts WHERE source_call=?)"
                params.append(request_call - 1)
            facts = conn.execute(facts_query + " ORDER BY id", params).fetchall()
            if not facts:
                return None
            states = {state for _, state in facts}
            feedback = states.pop() if len(states) == 1 else "mixed"
            boundary = dict(first_round_feedback=feedback)
            if arm == STATE_CHANGE:
                latest, = conn.execute("SELECT MAX(source_call) FROM appworld_change_rounds WHERE workspace=?",
                                       (self.workspace,)).fetchone()
                if latest is not None and request_call - 1 <= latest:
                    return None
                initial = conn.execute("""SELECT source_call,state FROM appworld_change_rounds
                    WHERE workspace=? AND source_call<? AND state IN ('inspect','verify','repair')
                    ORDER BY source_call LIMIT 1""", (self.workspace, request_call - 1)).fetchone()
                conn.execute("INSERT INTO appworld_change_rounds VALUES(?,?,?,?)",
                    (self.workspace, request_call - 1, feedback, encode([i for i, _ in facts])))
                if not initial or feedback in ("unknown", "mixed", initial[1]):
                    return None
                boundary = dict(initial_tool_call=initial[0], initial_feedback=initial[1],
                                trigger_tool_call=request_call - 1, trigger_feedback=feedback, request_call=request_call)
            eligible = feedback not in ("unknown", "mixed") and intent != "unknown"
            selected = version = hint = None
            if not eligible:
                reason = "missing_instruction" if intent == "unknown" else f"{feedback}_feedback"
            elif arm == "native":
                reason = "native"
            else:
                key = {"catalog_fixed": "inspect", "catalog_static": intent,
                       "catalog_dynamic": feedback, STATE_CHANGE: feedback}[arm]
                selected = {"inspect": INSPECT, "repair": REPAIR, "verify": VERIFY}[key]
                candidates = json.loads(frozen)
                rows = conn.execute("""SELECT s.name,s.version,s.body FROM active a JOIN skills s
                    ON s.workspace=a.workspace AND s.version=a.version
                    WHERE a.workspace=? AND a.name IN (?,?,?)""", (self.workspace, *SKILLS))
                approved = {name: (version, body) for name, version, body in rows}
                if any(approved.get(name, (None,))[0] != candidates[name] for name in SKILLS):
                    reason, selected = "approved_catalog_changed", None
                else:
                    reason = "selected"
                    version, hint = approved[selected]
            policy = "appworld-first-change-v1" if arm == STATE_CHANGE else "appworld-first-round-v1/"+arm
            decision = dict(decision_id=uuid4().hex, policy_version=policy,
                            eligibility=eligible, assignment="inject" if hint else "skip", reason=reason,
                            **boundary, feedback_ids=[i for i, _ in facts],
                            selected_skill=selected, skill_version=version,
                            body_sha256=sha256(hint.encode()).hexdigest() if hint else None)
            conn.execute("UPDATE appworld_trials SET decision=? WHERE workspace=?", (encode(decision), self.workspace))
            return hint

    def report(self) -> dict:
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("BEGIN")
            arm, intent, frozen, decision = conn.execute(
                "SELECT arm,intent,candidates,decision FROM appworld_trials WHERE workspace=?",
                (self.workspace,)).fetchone()
            events = [dict(id=i, operation=op, app_present=bool(app), api_present=bool(api),
                           ok=None if ok is None else bool(ok), feedback=state)
                      for i, op, app, api, ok, state in conn.execute("""SELECT id,operation,app_present,
                          api_present,ok,state FROM appworld_feedback WHERE workspace=? ORDER BY id""",
                                                                    (self.workspace,))]
            extra = {}
            if arm == STATE_CHANGE:
                rounds = conn.execute("""SELECT source_call,state,feedback_ids FROM appworld_change_rounds
                    WHERE workspace=? ORDER BY source_call""", (self.workspace,))
                extra["rounds"] = [dict(source_call=n, state=s, feedback_ids=json.loads(ids)) for n, s, ids in rounds]
        status = "decided" if decision else ("awaiting_model_request" if events else "no_tool_feedback")
        return dict(workspace=self.workspace, arm=arm, intent=intent, candidates=json.loads(frozen),
                    status=status, events=events, decision=json.loads(decision) if decision else None, **extra)
