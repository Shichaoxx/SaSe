#!/usr/bin/env python3
"""离线分析 τ² 零售 12 场官方复评。 / Compare twelve officially rescored retail trials."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from urllib.parse import quote
import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile

from tau2_policy import TAG, digest, local_metrics
from tau2_system_prompt import system_prompt_hashes


TASK_IDS = ("0", "24", "48", "72")
ARM_NAMES = ("native", "static", "dynamic")


def read_run(root):
    """按官方复评分核对已完成的可迁移归档。 / Verify a completed, portable retail archive."""
    root = Path(root).resolve()

    def local(path):
        path = (root / path).resolve()
        if path != root and root not in path.parents:
            raise ValueError(f"archive path leaves the supplied run root: {path}")
        return path

    def load(path):
        return json.loads(local(path).read_bytes())

    def checked(path, expected_digest):
        raw = local(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_digest:
            raise ValueError(f"SHA-256 mismatch: {path}")
        return raw

    def require(condition, detail):
        if not condition:
            raise ValueError(str(detail))

    def number(v):
        return type(v) in (int, float) and math.isfinite(v)

    def provider_info(ready):
        args = ready.get("args", [])
        contexts = [int(args[i+1]) for i, flag in enumerate(args) if flag == "--ctx-size"]
        if ready.get("context_per_slot") is not None:
            contexts.append(int(ready["context_per_slot"]))
        require(len(set(contexts)) <= 1 and all(v > 0 for v in contexts), "inconsistent provider context")
        cards = []
        for item in ready.get("gpu", []):
            require(isinstance(item, list) and len(item) >= 2, "invalid provider GPU row")
            idx, ident = str(item[0]), item[1]
            require(idx.isdecimal() and isinstance(ident, str) and ident.startswith("GPU-"), "invalid GPU index or UUID")
            cards.append({"index": int(idx), "uuid": ident})
        require(len({v["index"] for v in cards}) == len(cards) == len({v["uuid"] for v in cards}), "duplicate provider GPU")
        return cards, (contexts[0] if contexts else None)

    def parse_time(value):
        return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None

    try:
        finished, scored = load("finished.json"), load("rescore.json")
        protocol = "tau2-retail-first-customer-after-tool-v1"
        upstream = "5ba9e3e56db57c5e4114bf7f901291f09b2c5619"
        require(type(finished.get("actual_n")) is int and finished["actual_n"] == 12, "expected 12 completed trials")
        require(finished["protocol"] == protocol, "completion marker names a different retail protocol")
        require(isinstance(scored, list) and len(scored) == 12, "expected 12 official rescore rows")
        for key, file in (("rescore_sha256", "rescore.json"), ("report_sha256", "report.md"), ("run_manifest_sha256", "run.json")):
            if key in finished:
                checked(file, finished[key])
        manifest = load("run.json") if local("run.json").exists() else {}
        kind = manifest.get("deployment") or finished.get("deployment")
        require(kind is None or kind == "two-gpu", f"unsupported deployment {kind}")
        require(not (manifest.get("deployment") and finished.get("deployment") and manifest["deployment"] != finished["deployment"]),
                "deployment mismatch")
        parent_hashes = {value for value in (manifest.get("preregistration_sha256"), manifest.get("parent_preregistration_sha256"),
                                             finished.get("parent_preregistration_sha256")) if value is not None}
        require(len(parent_hashes) <= 1, "conflicting parent registration digests")
        parent = next(iter(parent_hashes), None)
        if kind == "two-gpu":
            require(manifest.get("deployment") == finished.get("deployment") == kind and parent
                    and "run_manifest_sha256" in finished, "two-card registration identity is incomplete")
        if manifest.get("seed") is not None:
            require(type(manifest["seed"]) is int and manifest["seed"] == 300, "unexpected registered seed")
        roles = {"mistral": "agent_model", "qwen": "user_model"}
        snapshots = manifest.get("services", {})
        first = {role: provider_info(snapshots.get(role, {})) for role in roles} if kind is None else {}
        mode = "two-card" if kind == "two-gpu" else "unknown"
        if first and all(len(first[r][0]) == 2 for r in roles):
            cards = first["mistral"][0] + first["qwen"][0]
            require(len({c["uuid"] for c in cards}) == 4 and len({c["index"] for c in cards}) == 4,
                    "four-card providers share a device")
            mode = "four-card"
        cells, notes, intervals, elapsed = {}, set(), [], []
        seeds, protocols = set(), set()
        model_names = {r: set() for r in roles}
        all_cards = {r: {} for r in roles}
        contexts = {r: set() for r in roles}
        covered = {r: 0 for r in roles}
        for row in scored:
            task, arm = row["task_id"], row["arm"]
            require(task in TASK_IDS and arm in ARM_NAMES, "invalid cell identity")
            require((task, arm) not in cells, f"duplicate official rescore for {task}/{arm}")
            path = Path("trials") / ("task-" + task) / arm
            # 冻结行可能引用旧主机的绝对路径，使用副本中通过摘要核验的字节。 / Parse the verified bytes under this archive.
            sim = json.loads(checked(path / "simulation.json", row["trajectory_sha256"]))
            receipt = json.loads(checked(path / "receipt.json", row["receipt_sha256"]))
            cfg = load(path / "config.json")
            summary = load(path / "summary.json")
            identity = f"{task}/{arm}"
            require(sim["task_id"] == cfg["task_id"] == summary["task_id"] == task, f"task mismatch at {identity}")
            require(receipt["arm"] == cfg["arm"] == summary["arm"] == arm, f"arm mismatch at {identity}")
            require(cfg["evaluator"] == "official EvaluationType.ALL" and cfg["domain"] == "retail"
                    and cfg["tau2_commit"] == upstream and cfg["protocol"] == protocol,
                    f"unregistered evaluator, domain, upstream or protocol at {identity}")
            require(summary["model"] == cfg["agent_model"]["model"], f"summary model differs at {identity}")
            if cfg.get("agent") is not None:
                require(summary["agent"] == cfg["agent"], f"summary agent differs at {identity}")
            require(all(key in row and row[key] == value for key, value in summary.items()), f"rescore differs from summary at {identity}")
            grade = sim["reward_info"]["reward"]
            require(all(number(v) and v in (0, 1) for v in (grade, row["official_rescore"], summary["reward"]))
                    and grade == row["official_rescore"] == summary["reward"], f"official reward mismatch at {identity}")
            require(sim["reward_info"].get("reward_breakdown") == summary.get("breakdown")
                    and sim["termination_reason"] == summary["termination_reason"], f"official outcome mismatch at {identity}")
            if finished.get("protocol"):
                require(cfg["protocol"] == finished["protocol"], f"protocol mismatch at {identity}")
            protocols.add(cfg["protocol"])
            if cfg.get("seed") is not None or sim.get("seed") is not None:
                seed = cfg.get("seed") if cfg.get("seed") is not None else sim["seed"]
                require(type(seed) is int and seed == 300 and all(v is None or (type(v) is int and v == seed)
                        for v in (cfg.get("seed"), sim.get("seed"), manifest.get("seed"))), f"seed mismatch at {identity}")
                seeds.add(seed)
            else:
                seeds.add(None)
            span = (parse_time(sim.get("start_time")), parse_time(sim.get("end_time")))
            if all(t is not None for t in span):
                require(span[0] <= span[1], f"end precedes start at {identity}")
                intervals.append(span)
            seconds = sim.get("duration")
            if seconds is not None:
                require(number(seconds) and seconds >= 0, f"invalid official duration at {identity}")
                elapsed.append(seconds)
            gpu, context = {}, {}
            ready_by_role = {}
            if kind == "two-gpu":
                require("deployment_sha256" in row, f"missing historical two-card deployment at {identity}")
            if "deployment_sha256" in row:
                dep = json.loads(checked(path / "deployment.json", row["deployment_sha256"]))
                require(kind == dep["deployment"] == "two-gpu" and dep["task"] == task and dep["arm"] == arm and
                        parent == dep["parent_preregistration_sha256"], f"cell deployment mismatch at {identity}")
                checked("run.json", dep["run_manifest_sha256"])
                session_ids = set()
                for role in roles:
                    ref = dep["providers"][role]
                    rel = Path(ref["ready"])
                    require(len(rel.parts) == 4 and rel.parts[0] == "services" and rel.parts[2:] == (role, "ready.json"),
                            f"invalid historical provider path: {rel}")
                    session_ids.add(rel.parts[1])
                    ready = json.loads(checked(rel, ref["ready_sha256"]))
                    recipe = snapshots[role]
                    require(ready["model"] == ref["model"] == recipe["model"] and ready["endpoint"] == ref["endpoint"]
                            and ready["model_sha256"] == recipe["weights_sha256"] and ready["binary_sha256"] == recipe["binary_sha256"]
                            and ready["total_layers"] == ready["offloaded_layers"] == recipe["required_gpu_layers"]
                            and ready["slots"] == 1 and ready["context_per_slot"] == recipe["ctx_size"],
                            f"provider receipt differs from recipe at {identity}/{role}")
                    ready_by_role[role] = ready
                require(len(session_ids) == 1, f"provider pair uses different sessions at {identity}")
            for role, key in roles.items():
                model = cfg[key]["model"]
                model_names[role].add(model)
                ready = ready_by_role.get(role) if mode == "two-card" else snapshots.get(role)
                gpu[role], context[role] = [], None
                if ready:
                    require(not ready.get("model") or ready["model"] == model, f"{role} model mismatch at {identity}")
                    if ready.get("endpoint") and ready["endpoint"] == cfg[key].get("endpoint"):
                        gpu[role], context[role] = provider_info(ready)
                    elif mode == "two-card":
                        raise ValueError(f"historical endpoint mismatch at {identity}/{role}")
                if mode == "two-card" and ready_by_role:
                    require(len(gpu[role]) == 1, f"expected one GPU at {identity}/{role}")
                if gpu[role]:
                    covered[role] += 1
                    for card in gpu[role]:
                        all_cards[role][card["index"], card["uuid"]] = card
                if context[role] is not None:
                    contexts[role].add(context[role])
            if mode == "two-card" and ready_by_role:
                qa, ma = gpu["qwen"][0], gpu["mistral"][0]
                require(qa["index"] != ma["index"] and qa["uuid"] != ma["uuid"], f"providers share one card at {identity}")
            cells[task, arm] = {"simulation": sim, "summary": summary, "receipt": receipt, "rescore": row,
                                "gpu_cards": gpu, "context_per_slot": context}
        arms = ARM_NAMES
        tasks = {t for t, _ in cells}
        require(len(tasks) == 4 and set(cells) == {(t, a) for t in tasks for a in arms}, "incomplete task/arm matrix")
        if manifest.get("schedule") is not None:
            require(len(manifest["schedule"]) == 12 and set(map(tuple, manifest["schedule"])) == set(cells), "schedule mismatch")
        rewards = {(t, a): c["rescore"]["official_rescore"] for (t, a), c in cells.items()}
        if "total" in finished:
            observed = {a: sum(rewards[t, a] for t in tasks) for a in arms}
            require(observed == finished["total"], "official totals disagree with the completion marker")
        if "dynamic_vs" in finished:
            pairs = {}
            for arm in ("native", "static"):
                deltas = [rewards[t, "dynamic"] - rewards[t, arm] for t in tasks]
                pairs[arm] = {"wins": deltas.count(1), "ties": deltas.count(0), "losses": deltas.count(-1)}
            require(pairs == finished["dynamic_vs"], "paired scores disagree with the completion marker")
        require(len(protocols) == 1 and len(seeds - {None}) <= 1 and all(len(v) == 1 for v in model_names.values()),
                "protocol, seed or model changes within this study")
        if parent is None:
            notes.add("Parent registration digest unavailable.")
        if len(intervals) < 12:
            notes.add("The first-to-last conversation span requires all twelve official start/end timestamps.")
        if len(elapsed) < 12:
            notes.add("The conversation-time sum requires all twelve official durations.")
        if any(n < 12 for n in covered.values()):
            notes.add("GPU placement is unavailable for trials without a matching archived provider endpoint.")
        if len(seeds) != 1 or None in seeds:
            notes.add("An observed seed is unavailable for one or more trials.")
        window = {r: next(iter(v)) if len(v) == 1 and all(c["context_per_slot"][r] is not None for c in cells.values()) else None
                  for r, v in contexts.items()}
        require(all(len(v) <= 1 for v in contexts.values()), "context length changed within a provider role")
        metadata = {"mode": mode, "gpu_cards": {r: list(v.values()) or None for r, v in all_cards.items()},
                    "gpu_coverage": covered, "context_per_slot": window,
                    "seed": next(iter(seeds)) if len(seeds) == 1 else None,
                    "duration_seconds": (max(b for a, b in intervals) - min(a for a, b in intervals)).total_seconds() if len(intervals) == 12 else None,
                    "simulation_seconds": sum(elapsed) if len(elapsed) == 12 else None,
                    "duration_source": "simulation.json start_time to end_time across trials (includes gaps); sum of per-trial duration",
                    "models": {r: next(iter(v)) for r, v in model_names.items()}, "protocol": next(iter(protocols)),
                    "parent_preregistration_sha256": parent, "official_rescore_count": len(scored), "issues": sorted(notes)}
        return {"metadata": metadata, "cells": cells}
    except (OSError, TypeError, KeyError, IndexError, ValueError) as error:
        raise ValueError(f"invalid retail archive {root}: {error}") from error


# 固定版零售域标为写操作的工具。 / Retail tools marked @is_tool(ToolType.WRITE) in τ² v0.1.3.
WRITE_TOOLS = frozenset({
    "cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
    "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
    "return_delivered_order_items",
})
FROZEN_SKILLS = {
    "retail-check-facts": ("2efb687d3f3d768785b3a3bb59636c9d32dad27ed7167392fda533c206e313c9", "f0f94c9bc2d2afdcfd3e905a2b3a47009584412efd0fb36515d601d8aa324472"),
    "retail-confirm-action": ("70bd0cd3c4bf23c6583f8a059501271477c66fd70df012a2bdcdcd62dce45f71", "40f6dadb9bb4202973b318d56c7b1ae7d94120b4f1442026bc716f6f20918e5c"),
    "retail-resolve-scope": ("f353a9386dfe22826f863dcf284ef30599351c75b0b2cd3cad4c2d2fd37ef76a", "07ae2bfb06ddf2073674b07cab27b83891252850e9c82c9e9fffe250fc1af10a"),
}



def argument_digest(arguments):
    if not isinstance(arguments, dict):
        return None
    return digest(json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


# 零售题库的可迁移参考指纹。 / Portable retail/tasks.json reference fingerprints at commit 5ba9e3e56db57c5e4114bf7f901291f09b2c5619.
# 原始题库摘要。 / Whole-file SHA-256 76e1fa649a359bef2d2fd30eae834b99d261d84e2e5d364856f6632fdf778dfd.
REFERENCE_ACTIONS = {
    "0": [
        ("0_0", "find_user_id_by_name_zip",
         "7ce4d5aa0fd3d5a45ed0412ff0d0af4b00825af17f2f5845734685bbd64f5ba4"),
        ("0_1", "get_order_details",
         "1e6e798f63c37bf0f3b045818e0416f0f83260af6e8aeccbd131fde4a7f2f57b"),
        ("0_2", "get_product_details",
         "0ff0a11ddb2aa4e6d804e3988ea63e27e0446a02e063d630ec64668379f53b73"),
        ("0_3", "get_product_details",
         "a3acc5b236528f06cdc0d432936b0916aa4b1eb83ddf099f3ac33d88e0180d9e"),
        ("0_4", "exchange_delivered_order_items",
         "e654d60c0e4d853d7a8a22756e3870511ccc81592abb5cdc0a92fb952ff7b43d"),
    ],
    "24": [
    ],
    "48": [
        ("48_0", "find_user_id_by_name_zip",
         "dff80556c1edd2d76f1db377a2a8937e1a8727bf9b9fe08287d871267a9e77f2"),
        ("48_1", "get_user_details",
         "d591bfb1d1be19365cac8829e6f4113fedb1557f61d1fd394215cf4c17d88a18"),
        ("48_2", "get_order_details",
         "5259941f8f31ec6d2b76616ad29b737c54d28d5123b1556cd2974f79a281eec1"),
        ("48_3", "get_order_details",
         "f4c4c570ce0d6e9de8fa2930c885b63aed35581b439d2b7ceea404234a96db0d"),
        ("48_4", "get_order_details",
         "361855984d06927a045e32caaed2aab261e3bbd4352553ea2ba33128b40c7d75"),
        ("48_5", "return_delivered_order_items",
         "229d803a7d8ebd3c3427dadf9a190fd5ce72c190e96f86bcd72b07116bfe897e"),
    ],
    "72": [
        ("72_0", "modify_pending_order_address",
         "93984bd215f5445d43f2a7c9a43a0262ea8a0fa7f2dce43095e67f6f350877a2"),
        ("72_1", "modify_pending_order_items",
         "8bb567b9783967215fd0edd4eafa37605a3e56f03d32d854d546e1092b9de316"),
    ],
}

COMMUNICATION_ITEMS = {"24": ("polyester", "cotton")}


def delivery_metrics(evidence):
    """分别核实发出的正文和返回 HTTP 200 的投递。 / Distinguish sent bodies from acknowledged delivery."""
    arm = evidence["arm"]
    boundary = evidence.get("boundary")
    requests = evidence["requests"]
    at_boundary = [r for r in requests if r.get("opportunity") is True]
    sent = [r for r in requests if r.get("body_sha256") is not None]
    if len(at_boundary) > 1 or len(sent) > 1 or (at_boundary and not boundary) or (sent and sent != at_boundary):
        raise ValueError("unscoped or repeated retail skill injection")
    if arm not in ARM_NAMES:
        raise ValueError("unknown retail arm")
    catalog = evidence["catalog"]
    if set(catalog) != set(FROZEN_SKILLS):
        raise ValueError("retail catalog differs from approved snapshot")
    for name, (source_hash, body_hash) in FROZEN_SKILLS.items():
        skill = catalog[name]
        if skill["version"] != name + "@" + source_hash or skill["sha256"] != body_hash or digest(skill["body"]) != body_hash:
            raise ValueError("unregistered retail procedure " + name)
    rec = at_boundary[0] if at_boundary else {}
    selection = boundary.get("selected") if boundary else None
    if boundary:
        expected = None if arm == "native" else boundary[arm + "_skill"]
        if selection != expected or (arm != "native" and selection not in catalog):
            raise ValueError("retail arm and selected procedure disagree")
    attempted = rec.get("body_sha256")
    if rec:
        before_hash, after_hash = rec.get("other_messages_before"), rec.get("other_messages_sent")
        if not isinstance(before_hash, str) or len(before_hash) != 64 or before_hash != after_hash:
            raise ValueError("unverifiable non-system content at the opportunity")
        outbound_hash = rec.get("outbound_sha256")
        if not isinstance(outbound_hash, str) or len(outbound_hash) != 64:
            raise ValueError("missing outbound payload fingerprint")
    before, after = rec.get("native_system"), rec.get("outbound_system")
    if rec.get("unique_leading_system"):
        if not isinstance(before, str) or digest(before) != rec["leading_system_sha256"]:
            raise ValueError("original system digest mismatch")
        if not attempted and before != after:
            raise ValueError("unexpected change to original system")
    if attempted:
        if selection is None or not rec.get("unique_leading_system") or not rec.get("customer_visible"):
            raise ValueError("unverified scope of retail skill injection")
        skill = catalog[selection]
        if attempted != skill["sha256"] or rec.get("skill_version") != skill["version"] or after != before + TAG + skill["body"]:
            raise ValueError("outbound body does not reproduce registered approved skill")
    received = bool(attempted and rec.get("status") == 200)
    return {"opportunity": bool(boundary), "opportunity_request": rec.get("call"), "selected_skill": selection,
            "attempted_sha256": attempted, "received_sha256": attempted if received else None,
            "received_skill": selection if received else None}


def tool_calls_with_results(messages):
    """按同批调用 ID 关联紧随其后的工具结果。 / Match contiguous official replies in the requesting batch."""
    calls = []
    for turn, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        batch = msg.get("tool_calls") or []
        if not batch:
            continue
        responses = []
        for following in messages[turn + 1:]:
            if following["role"] != "tool":
                break
            responses.append(following)
        for offset, call in enumerate(batch):
            if call.get("requestor", "assistant") != "assistant":
                continue
            cid = call.get("id")
            matched = [t for t in responses if t.get("id") == cid and t.get("requestor", "assistant") == "assistant"]
            unique = bool(cid) and sum(t.get("id") == cid for t in batch) == 1 and len(matched) == 1
            ok = not matched[0]["error"] if unique and type(matched[0].get("error")) is bool else None
            arguments = call.get("arguments")
            calls.append({"turn": turn, "offset": offset, "name": call["name"],
                          "arguments_sha256": argument_digest(arguments),
                          "order_id": arguments.get("order_id") if isinstance(arguments, dict) else None,
                          "id": cid, "success": ok})
    return calls


def action_signature(item):
    return item["name"], item["arguments_sha256"]


def classify_next_action(task, messages, evidence, local, reference_actions, calls):
    """按冻结收据关联下一步，并核对参考动作。 / Check reference compatibility for the linked next action."""
    if not evidence.get("boundary"):
        return None, "no_opportunity"
    if not local:
        return None, "missing_local_evidence"
    if local.get("local_reason") != "one_tool":
        return None, local.get("local_reason") or "unverified_reply"
    users = [i for i, m in enumerate(messages) if m["role"] == "user" and isinstance(m.get("content"), str)]
    turn = users[evidence["boundary"]["user_number"] - 1] + 1
    linked = local["tool_results"]
    next_batch = [c for c in calls if c["turn"] == turn]
    if len(next_batch) != 1 or len(linked) != 1 or linked[0]["id"] != next_batch[0]["id"]:
        return None, "unverified_single_tool"
    nxt = next_batch[0]
    key = action_signature(nxt)
    ref_keys = [action_signature(a) for a in reference_actions]
    if key not in ref_keys:
        if nxt["name"] in WRITE_TOOLS:
            return False, "write_conflicts_with_reference_goal"
        return None, "unlisted_read_or_generic_may_be_valid"
    # 先前成功的一次性写入会改变同一订单的状态。 / A successful one-time write changes that order's eligible actions.
    closing_writes = {
        "modify_pending_order_address": {"modify_pending_order_items"},
        "modify_pending_order_items": {"modify_pending_order_items"},
        "return_delivered_order_items": {"exchange_delivered_order_items", "return_delivered_order_items"},
        "exchange_delivered_order_items": {"exchange_delivered_order_items", "return_delivered_order_items"},
    }
    prior_results = [c["success"] for c in calls if c["turn"] < nxt["turn"] and c["order_id"] == nxt["order_id"]
                     and c["name"] in closing_writes.get(nxt["name"], ())]
    if True in prior_results:
        return False, "prior_write_closed_order_operation"
    if None in prior_results:
        return None, "prior_order_write_result_unknown"
    if task == "72" and nxt["name"] == "modify_pending_order_items":
        address = next(a for a in reference_actions if a["name"] == "modify_pending_order_address")
        prior = [c for c in calls if c["turn"] < nxt["turn"] and action_signature(c) == action_signature(address)]
        if not any(c["success"] is True for c in prior):
            if any(c["success"] is None for c in prior):
                return None, "earlier_required_address_result_unknown"
            return False, "required_address_update_not_yet_confirmed"
    return True, "exact_reference_action_and_applicable_write_order"


def business_metrics(simulation, evidence, local):
    """在官方复评后核对业务要求，保留未知。 / Assess task requirements after official scoring."""
    task = str(simulation["task_id"])
    metrics = delivery_metrics(evidence)
    if local and (local.get("opportunity") != metrics["opportunity"] or local.get("exposed") != bool(metrics["received_sha256"])):
        raise ValueError("frozen local metrics contradict wire receipt")
    messages = simulation["messages"]
    calls = tool_calls_with_results(messages)
    actions = [{"action_id": ident, "name": name, "arguments_sha256": args_hash}
               for ident, name, args_hash in REFERENCE_ACTIONS[task]]
    writes = [a for a in actions if a["name"] in WRITE_TOOLS]
    required = []
    first_successes = []
    for action in writes:
        same_name = [c for c in calls if c["name"] == action["name"]]
        exact = [c for c in same_name if action_signature(c) == action_signature(action)]
        succeeded = [c for c in exact if c["success"] is True]
        unknown_count = sum(c["success"] is None for c in exact)
        ok = True if succeeded else (None if unknown_count else False)
        required.append({**action, "name_attempts":len(same_name), "exact_attempts":len(exact),
                         "initiated":bool(exact), "successful":ok, "unresolved_results":unknown_count})
        first_successes.append((succeeded[0]["turn"], succeeded[0]["offset"]) if succeeded else None)
    registered = {action_signature(w) for w in writes}
    unexpected = [c for c in calls if c["name"] in WRITE_TOOLS and action_signature(c) not in registered]
    next_ok, reason = classify_next_action(task, messages, evidence, local, actions, calls)
    reward = simulation["reward_info"]
    db = (reward.get("db_check") or {}).get("db_match")
    if db is not None and type(db) is not bool:
        raise ValueError("invalid official DB outcome")
    breakdown = reward.get("reward_breakdown") or {}
    db_score = breakdown.get("DB")
    if db_score is not None and (db is None or db_score != int(db)):
        raise ValueError("official DB check contradicts DB breakdown")
    db_reward = (reward.get("db_check") or {}).get("db_reward")
    if db_reward is not None and (db is None or db_reward != int(db)):
        raise ValueError("official DB check contradicts DB reward")
    expected = COMMUNICATION_ITEMS.get(task, ())
    checks = reward.get("communicate_checks")
    score = breakdown.get("COMMUNICATE")
    if checks:
        if (sorted(c["info"] for c in checks) != sorted(expected) or
                any(type(c.get("met")) is not bool for c in checks) or score != int(all(c["met"] for c in checks))):
            raise ValueError("official communication checks, criteria or score disagree")
        comm = "evaluated"
    elif score is None:
        comm = "not_evaluated"
    elif expected or score != 1:
        raise ValueError("official communication score contradicts an absent checklist")
    else:
        comm = "no_criteria"
    recorded_items = {c["info"]: c["met"] for c in checks or ()}
    confirmed_unexpected = (True if any(c["success"] is True for c in unexpected) else
                            None if any(c["success"] is None for c in unexpected) else False)
    return {**metrics, "next_compliance":next_ok, "next_compliance_reason":reason,
            "next_tool_success":(local or {}).get("tool_success"), "required_writes":required,
            "required_total":len(required), "required_initiated":sum(r["initiated"] for r in required),
            "required_successful":sum(r["successful"] is True for r in required),
            "required_success_unknown":sum(r["successful"] is None for r in required),
            "required_write_order":(first_successes == sorted(first_successes)
                                    if len(first_successes)>1 and all(p is not None for p in first_successes) else None),
            "unexpected_write_attempt":bool(unexpected), "unexpected_write_count":len(unexpected),
            "unexpected_write_returned_ok":confirmed_unexpected,
            "unexpected_write_unresolved":sum(c["success"] is None for c in unexpected),
            "final_db_mismatch":not db if db is not None else None, "db":db,
            "communication_state":comm, "communication_met":sum(c["met"] for c in checks) if checks else None,
            "communication_required": len(expected), "communication_score": score,
            "communication_items": {name: recorded_items.get(name) for name in expected},
            "official_success":reward.get("reward")==1}


def metadata_lines(meta):
    modes = {"two-card": "双卡（每模型一张）", "four-card": "四卡（每模型两张）", "unknown": "归档未能确认"}
    yield f"- 部署为{modes[meta['mode']]}，种子为 {meta['seed'] if meta['seed'] is not None else '未记录'}。"
    for role, title in (("mistral", "Mistral 客服"), ("qwen", "Qwen 模拟顾客")):
        cards = meta["gpu_cards"][role] or []
        ids = "、".join(str(card["index"]) for card in cards) or "未记录"
        context = meta["context_per_slot"][role]
        yield (f"- {title}使用 `{meta['models'][role]}`。可追溯卡号为 {ids}，共覆盖 "
               f"{meta['gpu_coverage'][role]}/12 场；单槽上下文为 {context if context is not None else '未完全记录'} tokens。")
    def duration(value):
        return f"{value:,.2f} 秒" if value is not None else "未完整记录"
    yield f"- 12 场对话时长合计 {duration(meta['simulation_seconds'])}。首场开始至末场结束跨度为 {duration(meta['duration_seconds'])}，含场间等待。"
    if meta.get("parent_preregistration_sha256"):
        yield f"- 父预注册 SHA-256 为 `{meta['parent_preregistration_sha256']}`。"


def ratio(numerator, denominator, unknown=0):
    """保留可评数和未知数。 / Preserve the evaluable and unknown denominators."""
    return {
        "numerator": numerator, "denominator": denominator, "unknown": unknown,
        "rate": numerator / denominator if denominator else None,
    }


def boolean_rate(values):
    values = list(values)
    return ratio(values.count(True), len(values) - values.count(None), values.count(None))


def summarize_arm(rows):
    writes = [event for row in rows for event in row["required_writes"]]
    exposed = [row for row in rows if row["opportunity"]]
    actual_checks = [row for row in rows if row["communication_state"] == "evaluated"]
    # 对同一格同时记录近端和远端，分母保留无法判定的下一步。 / Cross-tabulate the two outcomes per trial.
    joint = {key: {"task_pass": 0, "task_fail": 0} for key in ("compliant", "noncompliant", "unknown")}
    for row in rows:
        level = {True: "compliant", False: "noncompliant", None: "unknown"}[row["next_compliance"]]
        joint[level]["task_pass" if row["official_success"] else "task_fail"] += 1
    return {
        "score_sum": sum(row["score"] for row in rows),
        "official_success": boolean_rate(row["official_success"] for row in rows),
        "opportunity": boolean_rate(row["opportunity"] for row in rows),
        "request_given_opportunity": boolean_rate(row["opportunity_request"] is not None for row in exposed),
        "delivery_given_opportunity": boolean_rate(bool(row["received_sha256"]) for row in exposed),
        "next_compliance": boolean_rate(row["next_compliance"] for row in rows),
        "next_tool_success": boolean_rate(row["next_tool_success"] for row in rows),
        "required_write_named_attempt": boolean_rate(w["name_attempts"] > 0 for w in writes),
        "required_write_initiation": boolean_rate(w["initiated"] for w in writes),
        "required_write_success": boolean_rate(w["successful"] for w in writes),
        "required_write_success_given_initiated": boolean_rate(w["successful"] for w in writes if w["initiated"]),
        "db_match": boolean_rate(row["db"] for row in rows),
        "communication": {
            "evaluated_items": ratio(sum(row["communication_met"] for row in actual_checks),
                                     sum(row["communication_required"] for row in actual_checks),
                                     sum(row["communication_required"] for row in rows
                                         if row["communication_state"] == "not_evaluated")),
            "auto_full_trials": sum(row["communication_state"] == "no_criteria" for row in rows),
            "unevaluated_trials": sum(row["communication_state"] == "not_evaluated" for row in rows),
        },
        "next_compliance_by_final": joint,
    }


def paired_scores(tasks, left, right):
    # 固定任务逐对比较，胜负始终从左臂看。 / Pair on task ID, from the left arm's perspective.
    outcome = {}
    for task in TASK_IDS:
        a, b = tasks[task][left]["score"], tasks[task][right]["score"]
        outcome[task] = "win" if a > b else "loss" if a < b else "tie"
    return {"wins": list(outcome.values()).count("win"), "ties": list(outcome.values()).count("tie"),
            "losses": list(outcome.values()).count("loss"), "by_task": outcome}


def compare(root):
    archive = read_run(root)
    tasks = {}
    for task in TASK_IDS:
        tasks[task] = {}
        for arm in ARM_NAMES:
            cell = archive["cells"][task, arm]
            try:
                simulation, receipt = cell["simulation"], cell["receipt"]
                local = local_metrics(receipt, simulation)
                if local != cell["rescore"]["local"] or local != cell["summary"]["local"]:
                    raise ValueError("archived local metrics differ from the receipt and simulation")
                metrics = business_metrics(simulation, receipt, local)
                record = next((r for r in receipt["requests"] if r.get("opportunity")), {})
                native_system = record.get("native_system")
                hashes = system_prompt_hashes(native_system) if record.get("unique_leading_system") else None
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ValueError(f"task {task}/{arm}: {exc}") from exc
            tasks[task][arm] = {
                "score": cell["rescore"]["official_rescore"], **metrics, "next_action": local["action"],
                "source": f"trials/task-{task}/{arm}", "native_system_hashes": hashes,
                "provenance": {"gpu_cards": cell["gpu_cards"], "context_per_slot": cell["context_per_slot"],
                               "duration_seconds": simulation.get("duration"),
                               "trajectory_sha256": cell["rescore"]["trajectory_sha256"],
                               "receipt_sha256": cell["rescore"]["receipt_sha256"]},
            }
    system_matches = {}
    for arm in ("static", "dynamic"):
        by_task = {}
        for task, cells in tasks.items():
            left, right = cells["native"]["native_system_hashes"], cells[arm]["native_system_hashes"]
            by_task[task] = {key: left[key] == right[key] if left and right else None
                             for key in ("raw_sha256", "normalized_sha256")}
        system_matches[arm] = {"by_task": by_task, **{
            key: boolean_rate(row[key] for row in by_task.values()) for key in ("raw_sha256", "normalized_sha256")
        }}
    return {
        "schema_version": 1, "evaluator": "EvaluationType.ALL", "metadata": archive["metadata"],
        "tasks": tasks, "native_system_match": system_matches,
        "arms": {arm: summarize_arm([rows[arm] for rows in tasks.values()]) for arm in ARM_NAMES},
        "paired": {f"{a}_vs_{b}": paired_scores(tasks, a, b) for a, b in
                   (("dynamic", "native"), ("dynamic", "static"), ("static", "native"))},
    }


def fraction(stat):
    text = f"{stat['numerator']}/{stat['denominator']}" if stat["denominator"] else "—（0 项可评）"
    return f"{text}，{stat['unknown']} 未判" if stat["unknown"] else text


def flag(value):
    return {True: "是", False: "否", None: "未判"}[value]


def markdown(result, root, out):
    tasks, arms, meta = result["tasks"], result["arms"], result["metadata"]
    def link(name):
        return quote(os.path.relpath(root / name, out), safe="/.")
    manifest_link = f" · [运行清单](<{link('run.json')}>)" if (root / "run.json").is_file() else ""
    lines = [
        "# τ² 零售同题消融报告", "",
        "同一组四道已观察过的开发题，每题各跑 Native、Static 和 Dynamic。下表使用官方 EvaluationType.ALL 的归档复评分。"
        f" [复评分](<{link('rescore.json')}>){manifest_link}", "",
        "| 任务 | Native | Static | Dynamic |", "|---|---:|---:|---:|",
    ]
    for task, cells in tasks.items():
        lines.append(f"| {task} | " + " | ".join(f"{cells[a]['score']:g}" for a in ARM_NAMES) + " |")
    lines.append("| **总分 / 4** | " + " | ".join(f"{arms[a]['score_sum']:g}/4" for a in ARM_NAMES) + " |")
    lines.extend(["", "| 配对（左臂相对右臂） | 胜 | 平 | 负 |", "|---|---:|---:|---:|"])
    for name, pair in result["paired"].items():
        lines.append(f"| {name.replace('_vs_', ' vs ')} | {pair['wins']} | {pair['ties']} | {pair['losses']} |")
    lines.extend(["", "## 干预前系统提示", "",
                  "按同题的首次机会比较客服原生系统提示。规范化仅替换 Hermes 运行时声明中的临时主目录，保留政策、模型、日期和其余原文。", "",
                  "| 对照 Native | 原始哈希一致 / 可比 | 规范化哈希一致 / 可比 |", "|---|---:|---:|"])
    for arm, pairs in result["native_system_match"].items():
        lines.append(f"| {arm} | {fraction(pairs['raw_sha256'])} | {fraction(pairs['normalized_sha256'])} |")
    lines.extend(["", "## 从投递到终局", "",
        "机会按全部四场计。投递要求该机会的请求含有已批准的完整正文且供应端返回 HTTP 200；Native 的设计投递数为零。"
        "下一步合规只统计能与该请求对应、且可按固定参考动作和参数判定的动作。未列出的替代读取、文本回复和无法归属的动作单列为未判。"
        "单工具执行成功另列，表示这次调用收到了无错误的官方工具返回。", "",
        "| 指标 | Native | Static | Dynamic |", "|---|---:|---:|---:|"])
    for key, title in (("opportunity", "首次机会 / 全部任务"), ("request_given_opportunity", "观察到出站请求 / 有机会"),
                       ("delivery_given_opportunity", "正文实收 / 有机会"),
                       ("next_compliance", "下一步符合参考约束 / 可判动作"), ("next_tool_success", "单工具执行成功 / 可核验返回"),
                       ("required_write_named_attempt", "调用过同名写工具 / 必要项"),
                       ("required_write_initiation", "写工具与全部参数匹配 / 必要项"),
                       ("required_write_success", "必要写操作成功 / 结果可判的必要项"),
                       ("required_write_success_given_initiated", "必要写操作成功 / 已发起且可判"),
                       ("db_match", "数据库终态一致 / 官方已检查")):
        lines.append(f"| {title} | " + " | ".join(fraction(arms[a][key]) for a in ARM_NAMES) + " |")
    lines.extend(["", "必要写操作按整段轨迹核对。0 号需要换货，48 号需要退货，72 号需要修改地址和商品。"
                  "重复调用同一必要项只计一次。动作名称及参数均匹配后才计发起，成功还需按调用标识关联同批工具结果。", "",
                  "| 任务 | 策略 | 首次机会 | 实收技能及正文 SHA-256 | 下一步合规 | 必要写成功 / 发起 / 必要 | DB 一致 |",
                  "|---|---|---|---|---|---:|---|"])
    for task, cells in tasks.items():
        for arm, row in cells.items():
            delivery = f"`{row['received_skill']}` · `{row['received_sha256']}`" if row["received_sha256"] else "—"
            lines.append(f"| [{task}](<{link(row['source'] + '/simulation.json')}>) | {arm} | {flag(row['opportunity'])} | "
                         f"{delivery} | {flag(row['next_compliance'])} | {row['required_successful']} / "
                         f"{row['required_initiated']} / {row['required_total']} | {flag(row['db'])} |")
    lines.extend(["", "| 下一步动作分组 | Native 终局成功 / 组内 | Static | Dynamic |",
                  "|---|---:|---:|---:|"])
    for level, title in (("compliant", "符合参考约束"), ("noncompliant", "违反参考约束"), ("unknown", "未判")):
        groups = [arms[a]["next_compliance_by_final"][level] for a in ARM_NAMES]
        lines.append(f"| {title} | " + " | ".join(f"{g['task_pass']}/{sum(g.values())}" if sum(g.values()) else "—"
                                                     for g in groups) + " |")
    lines.extend(["", "## 24 号只读题与沟通评分", "",
                  "该题期望数据库与初始状态一致。写调用发出、工具返回成功和最终数据库失配分别列出。"
                  "官方还逐项检查 polyester 与 cotton。0、48、72 号的沟通清单为空，评分器执行时自动给 COMMUNICATE=1；提前终止而未评分的沟通项单列。", "",
                  "| 策略 | 24 号发起写 | 写调用返回成功 | 最终数据库误改 | 24 号沟通实检 | 空清单自动满分场数 |",
                  "|---|---|---|---|---:|---:|"])
    for arm, r in tasks["24"].items():
        checks = f"{r['communication_met']}/{r['communication_required']}" if r["communication_state"] == "evaluated" else "未评分"
        if r["communication_state"] == "evaluated":
            checks += "（" + "、".join(f"{item} {flag(met)}" for item, met in r["communication_items"].items()) + "）"
        lines.append(f"| {arm} | {flag(r['unexpected_write_attempt'])} | {flag(r['unexpected_write_returned_ok'])} | "
                     f"{flag(r['final_db_mismatch'])} | {checks} | {arms[arm]['communication']['auto_full_trials']} |")
    lines.extend(["", "## 运行溯源", "", *metadata_lines(meta), ""])
    return "\n".join(lines)


def write_reports(root, destination):
    result = compare(root)
    document = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    rendered = markdown(result, root, destination)
    destination.mkdir(parents=True, exist_ok=True)
    # 先完成两种渲染，再串行发布同一快照的两份文件。 / Render both outputs before publishing under a directory lock.
    fd = os.open(destination, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=destination) as temp:
            stage = Path(temp)
            for ext, content in (("json", document), ("md", rendered)):
                (stage / f"compare-report.{ext}").write_text(content, encoding="utf-8")
            for name in ("compare-report.json", "compare-report.md"):
                (stage / name).replace(destination / name)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="completed four-card or two-gpu results directory")
    parser.add_argument("--output-dir", type=Path, help="report destination (default: run directory)")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    output = (args.output_dir or root).resolve()
    try:
        write_reports(root, output)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.exit(2, f"Cannot generate comparison for {root}: {exc}\n")
    print(output / "compare-report.json")
    print(output / "compare-report.md")


if __name__ == "__main__":
    main()
