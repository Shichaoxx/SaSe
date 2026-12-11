"""零售报告和冻结启动器的离线回归。 / Offline retail report and frozen launcher regressions."""

from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import unquote
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
REPORT = SCRIPTS / "tau2-compare-report.py"
sys.path.insert(0, str(SCRIPTS))
from tau2_policy import ARMS, Opportunity, approved_catalog, digest, local_metrics

TASKS = ("0", "24", "48", "72")
PROTOCOL = "tau2-retail-first-customer-after-tool-v1"
AGENT = "mistral-small-3.2-24b-instruct-2506-q4_k_m"
USER = "qwen3.5-27b-q4_k_m"
SERVICE = {key: {"model": model, "endpoint": f"http://127.0.0.1:{4300 + n}/v1"}
           for n, (key, model) in enumerate((("mistral", AGENT), ("qwen", USER)))}
# 仅复用公开题的参考写参数，对话均为合成。 / Only public reference write arguments are reused.
RETURN = {"order_id": "#W9502127", "item_ids": ["9534205511"], "payment_method_id": "paypal_2433177"}
EXCHANGE = {"order_id": "#W2378156", "item_ids": ["1151293680", "4983901480"],
            "new_item_ids": ["7706410293", "7747408585"], "payment_method_id": "credit_card_9513926"}
ADDRESS = {"order_id": "#W5270061", "address1": "159 Hickory Lane", "address2": "Suite 995",
           "city": "Charlotte", "country": "USA", "state": "NC", "zip": "28243"}
ITEMS = {"order_id": "#W5270061", "item_ids": ["2492465580"], "new_item_ids": ["5917587651"],
         "payment_method_id": "paypal_7729105"}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def call(name, args, ident="after-boundary"):
    return {"id": ident, "name": name, "arguments": args}


def synthetic_cell(root, task, arm, position):
    directory = root / "trials" / f"task-{task}" / arm
    directory.mkdir(parents=True)
    tracker = Opportunity(arm, approved_catalog(directory / "skills.sqlite3", f"fixture-{task}-{arm}"))
    initial, latest = "Please change the order.", "Actually, let's check the details."
    system = {"role": "system", "content": "Synthetic retail policy."}
    greeting = {"role": "assistant", "content": "Welcome."}
    user = {"role": "user", "content": initial}
    messages = [greeting, user]
    tracker.start_generation()
    tracker.user(initial)
    tracker.prepare({"messages": [system, user]})
    calls = []
    error = False
    if task == "0":
        messages.append({"role": "assistant", "content": "I can help."})
    else:
        lookup = call("get_order_details", {"order_id": "#fixture"}, "lookup")
        messages.extend([{"role": "assistant", "tool_calls": [lookup]},
                         {"role": "tool", "id": "lookup", "error": False},
                         {"role": "assistant", "content": "What would you like?"}])
        tracker.tools([SimpleNamespace(id="lookup", error=False)])
        tracker.start_generation()
        tracker.user(latest)
        followup = {"role": "user", "content": latest}
        messages.append(followup)
        _, receipt = tracker.prepare({"messages": [system, followup]})
        if task == "48":
            args = {**RETURN, "order_id": "#wrong"} if arm == "native" else RETURN
            calls = [call("return_delivered_order_items", args)]
            error = arm != "dynamic"
        elif task == "24" and arm != "static":
            calls = [call("cancel_pending_order", {"order_id": "#fictional", "reason": "fixture"})]
            error = arm == "native"
        elif task == "72" and arm == "dynamic":
            calls = [call("get_order_details", {"order_id": "#fixture"}, "r1"),
                     call("get_product_details", {"product_id": "fixture"}, "r2")]
        reply = {"role": "assistant", "tool_calls": calls} if calls else {"role": "assistant", "content": "Understood."}
        receipt.update(status=200, wire_reply={"actions": calls, "text_sha256": digest(reply.get("content", ""))})
        messages.append(reply)
        messages.extend({"role": "tool", "id": c["id"], "error": error} for c in calls)
        if calls:
            messages.append({"role": "assistant", "content": "I have the result."})
    messages.append({"role": "user", "content": "Thank you. ###STOP###"})
    db = (task == "24" and arm != "dynamic") or (task == "48" and arm == "dynamic")
    checks = ([{"info": "polyester", "met": True, "justification": None},
               {"info": "cotton", "met": arm != "native", "justification": None}] if task == "24" else [])
    reward = int(db and all(c["met"] for c in checks))
    breakdown = {"DB": float(db), "COMMUNICATE": float(all(c["met"] for c in checks))}
    start = datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=position * 5)
    sim = {"task_id": task, "seed": 300, "start_time": start.isoformat(),
           "end_time": (start + timedelta(seconds=2)).isoformat(), "duration": 2.0,
           "messages": messages, "termination_reason": "user_stop",
           "reward_info": {"reward": reward, "reward_breakdown": breakdown,
                           "db_check": {"db_match": db}, "communicate_checks": checks or None}}
    proof = tracker.result()
    roles = [m["role"] for m in messages]
    summary = {"task_id": task, "arm": arm, "agent": "hermes-0.23.5-native", "model": AGENT,
               "reward": reward, "breakdown": breakdown, "termination_reason": sim["termination_reason"],
               "messages": len(roles), "assistant_messages": roles.count("assistant"),
               "user_messages": roles.count("user"), "tools": roles.count("tool"), "local": local_metrics(proof, sim)}
    config = {"task_id": task, "arm": arm, "protocol": PROTOCOL, "seed": 300, "domain": "retail",
              "tau2_commit": "5ba9e3e56db57c5e4114bf7f901291f09b2c5619",
              "max_steps": 60, "max_errors": 10, "max_tokens": 768, "temperature": 0,
              "agent": summary["agent"], "evaluator": "official EvaluationType.ALL", "agent_model": SERVICE["mistral"],
              "user_model": SERVICE["qwen"], "user_implementation": "official tau2 UserSimulator"}
    for stem, obj in (("simulation", sim), ("receipt", proof), ("summary", summary), ("config", config)):
        write_json(directory / f"{stem}.json", obj)
    return {**summary, "official_rescore": reward, "trajectory_sha256": file_hash(directory / "simulation.json"),
            "receipt_sha256": file_hash(directory / "receipt.json"),
            "trajectory": f"/relocated/private/trials/task-{task}/{arm}/simulation.json",
            "receipt": f"/relocated/private/trials/task-{task}/{arm}/receipt.json"}


def synthetic_run(root):
    services = {}
    for key, indices in (("qwen", (1, 0)), ("mistral", (2, 3))):
        rows = [[i, f"GPU-00000000-0000-0000-0000-{i:012x}"] for i in indices]
        services[key] = {**SERVICE[key], "args": ["llama-server", "--ctx-size", "65536", "--parallel", "1"],
                         "gpu": rows, "model_sha256": digest(key)}
    write_json(root / "run.json", {"preregistration_sha256": digest("parent"), "services": services})
    rows = [synthetic_cell(root, task, arm, index)
            for index, (task, arm) in enumerate((t, a) for t in TASKS for a in ARMS)]
    prereg = runpy.run_path(str(SCRIPTS / "tau2-prereg.py"))
    prereg["report"](root, {"protocol": PROTOCOL}, {(r["task_id"], r["arm"]): r for r in rows})


def record_two_card_deployment(root):
    rows = json.loads((root / "rescore.json").read_text())
    recipes, providers = {}, {}
    # 用不同卡号和端口模拟恢复，必须按场读取当时的 ready。 / Resume on another pair of GPUs.
    for session in range(2):
        refs = providers[session] = {}
        for role, offset, layers in (("qwen", 0, 65), ("mistral", 1, 41)):
            idx = 2 * session + offset
            model = SERVICE[role]["model"]
            recipes[role] = {"model": model, "weights_sha256": digest(role), "binary_sha256": digest("engine"),
                             "ctx_size": 65536, "required_gpu_layers": layers}
            relative = Path("services") / f"session-{session}" / role / "ready.json"
            endpoint = f"http://127.0.0.1:{5000 + idx}/v1"
            write_json(root / relative, {"model": model, "endpoint": endpoint,
                       "gpu": [[idx, f"GPU-00000000-0000-0000-0000-{idx:012x}"]],
                       "args": ["llama-server", "--ctx-size", "65536"], "context_per_slot": 65536, "slots": 1,
                       "total_layers": layers, "offloaded_layers": layers, "model_sha256": digest(role),
                       "binary_sha256": digest("engine")})
            refs[role] = {"model": model, "endpoint": endpoint, "ready": relative.as_posix(),
                          "ready_sha256": file_hash(root / relative)}
    identity = {"deployment": "two-gpu", "parent_preregistration_sha256": digest("parent")}
    write_json(root / "run.json", {**identity, "protocol": PROTOCOL, "seed": 300, "services": recipes,
               "schedule": [[r["task_id"], r["arm"]] for r in rows]})
    manifest_sha = file_hash(root / "run.json")
    for index, row in enumerate(rows):
        directory = root / "trials" / f"task-{row['task_id']}" / row["arm"]
        refs = providers[index // 6]
        config = json.loads((directory / "config.json").read_text())
        for key, role in (("agent_model", "mistral"), ("user_model", "qwen")):
            config[key]["endpoint"] = refs[role]["endpoint"]
        write_json(directory / "config.json", config)
        write_json(directory / "deployment.json", {**identity, "task": row["task_id"], "arm": row["arm"],
                   "providers": refs, "run_manifest_sha256": manifest_sha})
        row["deployment_sha256"] = file_hash(directory / "deployment.json")
    write_json(root / "rescore.json", rows)
    marker = json.loads((root / "finished.json").read_text())
    write_json(root / "finished.json", {**marker, **identity, "rescore_sha256": file_hash(root / "rescore.json"),
               "report_sha256": file_hash(root / "report.md"), "run_manifest_sha256": manifest_sha})


def update_cell(root, task, arm, modify):
    trial = root / "trials" / f"task-{task}" / arm
    sim = json.loads((trial / "simulation.json").read_text())
    evidence = json.loads((trial / "receipt.json").read_text())
    modify(sim, evidence)
    write_json(trial / "simulation.json", sim)
    write_json(trial / "receipt.json", evidence)
    roles = [m["role"] for m in sim["messages"]]
    summary = json.loads((trial / "summary.json").read_text())
    summary.update(local=local_metrics(evidence, sim), messages=len(roles), assistant_messages=roles.count("assistant"),
                   user_messages=roles.count("user"), tools=roles.count("tool"), reward=sim["reward_info"]["reward"],
                   breakdown=sim["reward_info"]["reward_breakdown"], termination_reason=sim["termination_reason"])
    write_json(trial / "summary.json", summary)
    rows = json.loads((root / "rescore.json").read_text())
    row = next(r for r in rows if (r["task_id"], r["arm"]) == (task, arm))
    row.update(**summary, official_rescore=summary["reward"], receipt_sha256=file_hash(trial / "receipt.json"),
               trajectory_sha256=file_hash(trial / "simulation.json"))
    prereg = runpy.run_path(str(SCRIPTS / "tau2-prereg.py"))
    prereg["report"](root, {"protocol": PROTOCOL}, {(r["task_id"], r["arm"]): r for r in rows})


def compare(root, *extra):
    with patch.object(sys, "argv", [str(REPORT), str(root), *map(str, extra)]), \
            redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        try:
            runpy.run_path(str(REPORT), run_name="__main__")
        except SystemExit as e:
            if e.code not in (None, 0):
                raise


class CompareReportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "study archive"
        synthetic_run(self.root)

    def test_cli_official_pairs_communication_and_business_writes(self):
        compare(self.root)
        report = json.loads((self.root / "compare-report.json").read_text())
        self.assertEqual((report["schema_version"], report["evaluator"]), (1, "EvaluationType.ALL"))
        self.assertEqual(set(report["tasks"]), set(TASKS))
        self.assertTrue(all(set(arms) == set(ARMS) for arms in report["tasks"].values()))
        expected_pairs = {"dynamic_vs_native": (1, 3, 0), "dynamic_vs_static": (1, 2, 1),
                          "static_vs_native": (1, 3, 0)}
        for name, expected in expected_pairs.items():
            pair = report["paired"][name]
            self.assertEqual(tuple(pair[k] for k in ("wins", "ties", "losses")), expected)
        for arm, score in (("native", 0), ("static", 1), ("dynamic", 1)):
            rate = report["arms"][arm]["official_success"]
            self.assertEqual((rate["numerator"], rate["denominator"], rate["rate"]), (score, 4, score/4))
        cases = report["tasks"]
        for task in ("0", "48", "72"):
            self.assertEqual(cases[task]["dynamic"]["communication_state"], "no_criteria")
            self.assertEqual(cases[task]["dynamic"]["communication_required"], 0)
        n24 = cases["24"]["native"]
        self.assertEqual((n24["communication_met"], n24["communication_required"], n24["communication_state"]),
                         (1, 2, "evaluated"))
        self.assertTrue(n24["unexpected_write_attempt"])
        self.assertFalse(n24["unexpected_write_returned_ok"])
        self.assertFalse(n24["final_db_mismatch"])
        self.assertIs(n24["next_compliance"], False)
        self.assertTrue(cases["24"]["dynamic"]["unexpected_write_returned_ok"])
        ref48 = cases["48"]["dynamic"]
        self.assertIs(ref48["next_compliance"], True)
        self.assertEqual((ref48["required_initiated"], ref48["required_successful"], ref48["required_total"]), (1, 1, 1))
        self.assertTrue(ref48["required_writes"][0]["successful"])
        self.assertEqual(cases["48"]["static"]["required_successful"], 0)
        self.assertEqual(cases["48"]["native"]["required_initiated"], 0)
        self.assertEqual(cases["72"]["dynamic"]["required_total"], 2)
        self.assertIsNone(cases["72"]["dynamic"]["next_compliance"])
        self.assertIsNone(cases["0"]["dynamic"]["next_compliance"])
        self.assertIsNone(n24["received_sha256"])
        self.assertEqual(len(ref48["received_sha256"]), 64)
        self.assertNotEqual(cases["48"]["static"]["received_skill"], ref48["received_skill"])
        for arm in ARMS:
            self.assertEqual(report["arms"][arm]["opportunity"]["numerator"], 3)
        self.assertEqual(report["arms"]["dynamic"]["delivery_given_opportunity"]["numerator"], 3)
        self.assertEqual(report["arms"]["native"]["delivery_given_opportunity"]["numerator"], 0)
        self.assertEqual(report["arms"]["native"]["required_write_success_given_initiated"],
                         {"numerator": 0, "denominator": 0, "rate": None, "unknown": 0})
        self.assertEqual(report["arms"]["dynamic"]["next_compliance"],
                         {"numerator": 1, "denominator": 2, "rate": 0.5, "unknown": 2})
        self.assertEqual(report["arms"]["dynamic"]["next_compliance_by_final"]["compliant"],
                         {"task_pass": 1, "task_fail": 0})
        self.assertEqual(report["arms"]["native"]["communication"]["auto_full_trials"], 3)
        self.assertEqual(report["metadata"]["mode"], "four-card")
        self.assertEqual(report["metadata"]["seed"], 300)
        self.assertEqual(report["metadata"]["context_per_slot"], {"mistral": 65536, "qwen": 65536})
        self.assertEqual((report["metadata"]["duration_seconds"], report["metadata"]["simulation_seconds"]), (57, 24))
        self.assertEqual(report["metadata"]["official_rescore_count"], 12)
        md = (self.root / "compare-report.md").read_text()
        for literal in ("native", "static", "dynamic", "24", "48"):
            self.assertIn(literal, md)
        self.assertIn("|", md)

    def test_failed_delivery_retains_attempt_and_official_result(self):
        def fail_first(_sim, evidence):
            boundary = next(r for r in evidence["requests"] if r["opportunity"])
            boundary.update(status=503, wire_reply=None)
            # 重试只发原始请求，没有技能正文。 / The retry sends the original request without the skill.
            evidence["requests"].append({"generation": boundary["generation"], "call": boundary["call"] + 1,
                                         "opportunity": False, "body_sha256": None, "status": 200})
        update_cell(self.root, "48", "dynamic", fail_first)
        compare(self.root)
        report = json.loads((self.root / "compare-report.json").read_text())
        result = report["tasks"]["48"]["dynamic"]
        self.assertTrue(result["opportunity"])
        self.assertEqual(len(result["attempted_sha256"]), 64)
        self.assertIsNone(result["received_sha256"])
        self.assertIsNone(result["next_compliance"])
        self.assertEqual(result["score"], 1)
        delivery = report["arms"]["dynamic"]["delivery_given_opportunity"]
        self.assertEqual((delivery["numerator"], delivery["denominator"]), (2, 3))

    def test_task_72_write_order_and_24_unevaluated_communication(self):
        def two_writes(sim, evidence):
            writes = [call("modify_pending_order_address", ADDRESS, "address"),
                      call("modify_pending_order_items", ITEMS, "items")]
            ordered = evidence["arm"] == "dynamic"
            if not ordered:
                writes.reverse()
            messages = sim["messages"]
            latest = next(i for i, m in enumerate(messages) if m.get("content", "").startswith("Actually"))
            messages[latest + 1:-1] = [m for c in writes for m in
                    ({"role": "assistant", "tool_calls": [c]}, {"role": "tool", "id": c["id"], "error": False})]
            messages.insert(-1, {"role": "assistant", "content": "The updates have been processed."})
            receipt = next(r for r in evidence["requests"] if r["opportunity"])
            receipt["wire_reply"] = {"actions": writes[:1], "text_sha256": digest("")}
            sim["reward_info"].update(reward=int(ordered), db_check={"db_match": ordered},
                                      reward_breakdown={"DB": float(ordered), "COMMUNICATE": 1.0})

        def before_final_evaluation(sim, _evidence):
            sim["termination_reason"] = "max_steps"
            sim["reward_info"] = {"reward": 0, "reward_breakdown": None, "db_check": None, "communicate_checks": None}
        for arm in ("dynamic", "static"):
            update_cell(self.root, "72", arm, two_writes)
        update_cell(self.root, "24", "native", before_final_evaluation)
        compare(self.root)
        report = json.loads((self.root / "compare-report.json").read_text())
        for arm, ordered in (("dynamic", True), ("static", False)):
            trial = report["tasks"]["72"][arm]
            self.assertEqual((trial["required_total"], trial["required_initiated"], trial["required_successful"]), (2, 2, 2))
            self.assertIs(trial["required_write_order"], ordered)
            self.assertIs(trial["next_compliance"], ordered)
        t24 = report["tasks"]["24"]["native"]
        self.assertEqual(t24["communication_state"], "not_evaluated")
        self.assertEqual(t24["communication_required"], 2)
        self.assertIsNone(t24["communication_met"])
        self.assertIsNone(t24["final_db_mismatch"])
        self.assertTrue(report["tasks"]["24"]["dynamic"]["final_db_mismatch"])
        self.assertEqual(report["arms"]["native"]["communication"]["evaluated_items"],
                         {"numerator": 0, "denominator": 0, "unknown": 2, "rate": None})

    def test_single_use_order_writes_after_success_or_missing_result(self):
        action_pairs = {
            "0": (("exchange_delivered_order_items", EXCHANGE), ("exchange_delivered_order_items", EXCHANGE)),
            "48": (("return_delivered_order_items", RETURN), ("return_delivered_order_items", RETURN)),
            "72": (("modify_pending_order_items", ITEMS), ("modify_pending_order_address", ADDRESS)),
        }
        def prior_order_write(sim, evidence):
            # 按同一订单判断一次性写限制，即使此前选了其他商品。 / Prior writes target the same order but different items.
            previous, current = action_pairs[sim["task_id"]]
            early = call(previous[0], {**previous[1], "item_ids": ["fixture-other-item"]}, "early")
            late = call(*current, "late")
            lookup = call("get_order_details", {"order_id": current[1]["order_id"]}, "latest-read")
            initial = {"role": "user", "content": "Please update the order."}
            latest = {"role": "user", "content": "Actually, proceed with this change."}
            system = {"role": "system", "content": "Synthetic retail policy."}
            tracker = Opportunity(evidence["arm"], evidence["catalog"])
            tracker.start_generation()
            tracker.user(initial["content"])
            tracker.prepare({"messages": [system, initial]})
            sim["messages"] = [{"role": "assistant", "content": "Welcome."}, initial,
                               {"role": "assistant", "tool_calls": [early]}]
            if evidence["arm"] == "static":
                sim["messages"].append({"role": "tool", "id": "early", "error": False})
            sim["messages"].extend([{"role": "assistant", "tool_calls": [lookup]},
                                    {"role": "tool", "id": "latest-read", "error": False},
                                    {"role": "assistant", "content": "How would you like to proceed?"}, latest,
                                    {"role": "assistant", "tool_calls": [late]},
                                    {"role": "tool", "id": "late", "error": False},
                                    {"role": "assistant", "content": "The latest tool reported success."},
                                    {"role": "user", "content": "Thanks. ###STOP###"}])
            tracker.tools([SimpleNamespace(id="latest-read", error=False)])
            tracker.start_generation()
            tracker.user(latest["content"])
            _, record = tracker.prepare({"messages": [system, latest]})
            record.update(status=200, wire_reply={"actions": [late], "text_sha256": digest("")})
            evidence.update(tracker.result())

        for task in action_pairs:
            for arm in ("static", "dynamic"):
                update_cell(self.root, task, arm, prior_order_write)
        compare(self.root)
        report = json.loads((self.root / "compare-report.json").read_text())
        for task in action_pairs:
            for arm, expected in (("static", False), ("dynamic", None)):
                with self.subTest(task=task, earlier_result="success" if arm == "static" else "missing"):
                    trial = report["tasks"][task][arm]
                    self.assertTrue(trial["next_tool_success"])
                    self.assertIs(trial["next_compliance"], expected)
                    self.assertEqual(trial["score"], int(task == "48" and arm == "dynamic"))
            paired = report["paired"]["dynamic_vs_static"]["by_task"][task]
            self.assertEqual(paired, "win" if task == "48" else "tie")

    def test_relocated_two_card_archive_checks_each_session_and_ready_digest(self):
        record_two_card_deployment(self.root)
        copy = self.root.parent / "relocated study"
        shutil.copytree(self.root, copy)
        self.root.rename(self.root.parent / "original moved")
        compare(copy)
        metadata = json.loads((copy / "compare-report.json").read_text())["metadata"]
        self.assertEqual(metadata["mode"], "two-card")
        self.assertEqual(metadata["gpu_coverage"], {"qwen": 12, "mistral": 12})
        for role, expected in (("qwen", {0, 2}), ("mistral", {1, 3})):
            self.assertEqual({c["index"] for c in metadata["gpu_cards"][role]}, expected)
        ready = copy / "services/session-1/qwen/ready.json"
        data = json.loads(ready.read_text())
        data["gpu"][0][0] = 0
        write_json(ready, data)
        rejected = self.root.parent / "rejected"
        with self.assertRaises((ValueError, SystemExit)):
            compare(copy, "--output-dir", rejected)
        self.assertFalse(rejected.exists())

    def test_alternate_output_and_absent_optional_metadata(self):
        (self.root / "run.json").unlink()
        output = self.root.parent / "published comparison"
        compare(self.root, "--output-dir", output)
        self.assertFalse((self.root / "compare-report.json").exists())
        self.assertTrue((output / "compare-report.md").is_file())
        links = re.findall(r"\]\(<([^>]+)>\)", (output / "compare-report.md").read_text())
        self.assertEqual(sum(link.endswith("/simulation.json") for link in links), 12)
        for relative in links:
            self.assertFalse(Path(relative).is_absolute())
            self.assertTrue((output / unquote(relative)).is_file(), relative)
        report = json.loads((output / "compare-report.json").read_text())
        self.assertEqual(report["metadata"]["mode"], "unknown")
        self.assertEqual(report["arms"]["dynamic"]["official_success"]["denominator"], 4)

    def assert_invalid_run(self):
        with self.assertRaises((ValueError, SystemExit, FileNotFoundError)):
            compare(self.root)
        self.assertFalse((self.root / "compare-report.md").exists())
        self.assertFalse((self.root / "compare-report.json").exists())

    def test_incomplete_archive_rejected(self):
        (self.root / "trials/task-48/dynamic/receipt.json").unlink()
        self.assert_invalid_run()

    def test_duplicate_rescore_cell_rejected(self):
        index = self.root / "rescore.json"
        rows = json.loads(index.read_text())
        rows[-1] = rows[0]
        write_json(index, rows)
        self.assert_invalid_run()

    def test_trajectory_hash_and_official_score_are_independently_checked(self):
        index = self.root / "rescore.json"
        for key, different in (("trajectory_sha256", "0" * 64), ("official_rescore", 1)):
            with self.subTest(key=key):
                rows = json.loads(index.read_text())
                original = rows[0][key]
                rows[0][key] = different
                write_json(index, rows)
                self.assert_invalid_run()
                rows[0][key] = original
                write_json(index, rows)


def launcher_source(name):
    dirs = ([Path(os.environ["SASE_TAU2_LAUNCHER_DIR"])] if "SASE_TAU2_LAUNCHER_DIR" in os.environ else [])
    dirs.extend((SCRIPTS, ROOT, Path("/data/xieshichao/runs/SaSe/20261203-tau2-retail-sase-ablation")))
    return next((p / name for p in dirs if (p / name).is_file()), None)


@contextmanager
def offline_read_only():
    # 审计钩永久注册，仅在当前作用域执行限制。 / Activate this guard only inside this context.
    enabled = [True]
    def guard(event, args):
        if not enabled[0]:
            return
        if event == "open":
            path, _, flags = args
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                raise AssertionError(f"check attempted a write to {path}")
            if isinstance(path, str) and (path.endswith(".gguf") or path.startswith(("/dev/nvidia", "/proc/"))):
                raise AssertionError(f"check accessed weights, processes or devices at {path}")
        if event.startswith(("socket.", "subprocess.")) or event in {
            "os.system", "os.exec", "os.fork", "os.forkpty", "os.posix_spawn", "os.kill", "os.killpg",
            "os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.link", "os.symlink", "os.truncate",
            "os.chmod", "os.chown", "os.utime", "os.chdir", "fcntl.flock"}:
            raise AssertionError(f"unexpected check side effect {event}")
    sys.addaudithook(guard)
    try:
        yield
    finally:
        enabled[0] = False


class OfflineLauncherTests(unittest.TestCase):
    def two_card_module(self):
        source = launcher_source("launch-two.py")
        if source is None:
            self.skipTest("launch-two.py unavailable; set SASE_TAU2_LAUNCHER_DIR to the unmodified launcher directory")
        return runpy.run_path(str(source))

    @staticmethod
    def gpu_sample(module, processes, used, util):
        # 生成与 nvidia-smi -q -x 同构的记录，设备本身不会被访问。 / Supply XML without querying hardware.
        uuid = "GPU-00000000-0000-0000-0000-000000123456"
        xml = ET.Element("nvidia_smi_log")
        card = ET.SubElement(xml, "gpu")
        ET.SubElement(card, "uuid").text = uuid
        ET.SubElement(card, "product_name").text = "NVIDIA GeForce RTX 3090"
        mem = ET.SubElement(card, "fb_memory_usage")
        ET.SubElement(mem, "used").text = f"{used} MiB"
        ET.SubElement(mem, "free").text = f"{24576 - used} MiB"
        ET.SubElement(ET.SubElement(card, "utilization"), "gpu_util").text = f"{util} %"
        process_list = ET.SubElement(card, "processes")
        for pid, kind, name, mib in processes:
            process = ET.SubElement(process_list, "process_info")
            ET.SubElement(process, "pid").text = str(pid)
            if kind is not None:
                ET.SubElement(process, "type").text = kind
            ET.SubElement(process, "process_name").text = name
            ET.SubElement(process, "used_memory").text = f"{mib} MiB"
        return module["_hw_cards"](f"2, {uuid}", ET.tostring(xml))

    def test_two_card_idle_gate_uses_real_graphics_and_compute_classification(self):
        xorg = (111, "G", "/usr/lib/xorg/Xorg", 4)
        gnome = (112, "G", "/usr/bin/gnome-shell", 7)
        with patch.object(sys, "dont_write_bytecode", True), offline_read_only():
            module = self.two_card_module()
            cases = [
                ("empty process list", [], 0, 0, True),
                ("Xorg", [xorg], 4, 0, True), ("gnome-shell", [gnome], 7, 0, True),
                ("both desktop processes at the limits", [xorg, gnome], 256, 5, True),
                ("one MiB over", [xorg, gnome], 257, 5, False),
                ("one utilization point over", [xorg, gnome], 256, 6, False),
                ("small Python compute job", [(114, "C", "/usr/bin/python", 1)], 1, 0, False),
                ("small Python compute/graphics job", [(114, "C+G", "/usr/bin/python", 1)], 1, 0, False),
            ]
            for kind in ("C", "C+G", "N/A", None):
                other = (113, kind, "/usr/lib/xorg/Xorg", 1)
                cases.append((f"tiny non-graphics process {kind}", [other], 1, 0, False))
                cases.append((f"desktop plus non-graphics process {kind}", [xorg, other], 5, 0, False))
            for description, processes, used, util, allowed in cases:
                with self.subTest(description=description):
                    cards = self.gpu_sample(module, processes, used, util)
                    self.assertIs(module["_hw_idle"](cards[2]), allowed)

    def test_two_card_provider_owner_allows_graphics_and_rejects_foreign_compute(self):
        process = (400, "C", "llama-server", 18000)
        desktop = (104, "G", "/usr/lib/xorg/Xorg", 4)
        with patch.object(sys, "dont_write_bytecode", True), offline_read_only():
            module = self.two_card_module()
            selected = self.gpu_sample(module, [desktop], 4, 0)[2]
            live = self.gpu_sample(module, [process, desktop], 18004, 99)
            module["_hw_require_owner"](selected, process[0], live)
            for kind in ("C", "C+G", "N/A", None):
                with self.subTest(foreign_process_type=kind):
                    # 外来 PID 即使只占 1 MiB 也不能忽略。 / A tiny foreign compute allocation still counts.
                    foreign = (401, kind, "/usr/bin/gnome-shell", 1)
                    contaminated = self.gpu_sample(module, [process, desktop, foreign], 18005, 99)
                    with self.assertRaises(RuntimeError):
                        module["_hw_require_owner"](selected, process[0], contaminated)

    def watch_trace(self, owner_samples, child_checks):
        # 模拟秒钟、子进程及 GPU 采样，捕获实际调用顺序。 / Advance a virtual clock and record callback order.
        finished = SimpleNamespace(wait=Mock(side_effect=[False] * len(child_checks) + [True]), is_set=lambda: False)
        order, aborted = [], []
        def callback(observations, name):
            snapshots = iter(observations)
            def sample():
                order.append(name)
                result = next(snapshots)
                if result is not None:
                    raise result
            return sample
        with patch.object(sys, "dont_write_bytecode", True), offline_read_only():
            watch = self.two_card_module()["_hw_watch"]
            watch(finished, callback(child_checks, "child"), callback(owner_samples, "owner"), aborted.append)
        self.assertTrue(all(c.args == (1,) for c in finished.wait.call_args_list))
        return finished.wait.call_count, order, aborted

    def test_two_card_watch_aborts_on_third_consecutive_owner_failure(self):
        failures = [OSError("first scan"), RuntimeError("second scan"), OSError("last scan: foreign PID 9718")]
        ticks, order, aborted = self.watch_trace(failures, [None] * 3)
        self.assertEqual(ticks, 3)
        self.assertEqual(order, ["child", "owner"] * 3)
        self.assertEqual(len(aborted), 1)
        self.assertIsInstance(aborted[0], Exception)
        self.assertIn(str(failures[-1]), str(aborted[0]))

    def test_two_card_watch_success_resets_failure_streak(self):
        first = [RuntimeError("owner missing"), OSError("second failed sample"), None]
        next_failures = [OSError("new failure"), RuntimeError("another"), RuntimeError("latest sample: PID 4321")]
        # 先看两次失败后正常结束，再观察复原后三次连续失败。 / Terminate cleanly or extend past a reset.
        for count in (2, 3):
            with self.subTest(consecutive_after_reset=count):
                samples = first + next_failures[:count]
                ticks, order, aborted = self.watch_trace(samples, [None] * len(samples))
                self.assertEqual(order, ["child", "owner"] * len(samples))
                self.assertEqual(ticks, len(samples) + (count == 2))
                self.assertEqual(len(aborted), int(count == 3))
                if aborted:
                    self.assertIn(str(samples[-1]), str(aborted[0]))

    def test_two_card_watch_child_exit_immediately_preempts_owner_retry(self):
        child_exit = RuntimeError("provider exited with status 17")
        ticks, order, aborted = self.watch_trace([OSError("telemetry failed")], [None, child_exit])
        self.assertEqual((ticks, order), (2, ["child", "owner", "child"]))
        self.assertEqual(len(aborted), 1)
        self.assertIn(str(child_exit), str(aborted[0]))

    def test_two_card_owner_failure_reports_sampled_pids_names_memory_and_utilization(self):
        with patch.object(sys, "dont_write_bytecode", True), offline_read_only():
            module = self.two_card_module()
            selected = self.gpu_sample(module, [], 0, 0)[2]
            for reported_name, expected in (("/usr/bin/python", "python"), ("", "unknown")):
                with self.subTest(xml_process_name=reported_name):
                    processes = [(9001, "C", "/local/bin/llama-server", 17000), (9002, "C", reported_name, 732)]
                    current = self.gpu_sample(module, processes, 17732, 86)
                    with self.assertRaises(RuntimeError) as failed:
                        module["_hw_require_owner"](selected, 9001, current)
                    details = str(failed.exception)
                    self.assertRegex(details, r"compute_pids=\[9001,\s*9002\]")
                    self.assertRegex(details, r"pid_names=\{[^}]*9001[^}]*llama-server")
                    self.assertRegex(details, rf"pid_names=\{{[^}}]*9002[^}}]*{expected}")
                    self.assertIn("used=17732 MiB", details)
                    self.assertIn("util=86%", details)

    def test_two_card_reserve_keeps_assigned_pair_when_other_cards_are_idle(self):
        with patch.object(sys, "dont_write_bytecode", True), offline_read_only():
            module = self.two_card_module()
            reserve = module["_hw_reserve"]
            self.assertEqual(tuple(module["HW_GPUS"]), (2, 3))
            idle = self.gpu_sample(module, [], 3, 0)[2]
            busy = self.gpu_sample(module, [(9401, "C", "/usr/bin/python", 3)], 3, 0)[2]
            # GPU 0 和 1 始终空闲；GPU 2 或 3 被占用时须立即退出。 / GPUs 0 and 1 stay idle in every case.
            for occupied in ((2, 3), (2,), (3,)):
                with self.subTest(occupied=occupied), ExitStack() as owned:
                    cards = {i: dict(busy if i in occupied else idle, index=i,
                                     uuid=f"GPU-00000000-0000-0000-0000-{i:012x}") for i in range(4)}
                    # 只模拟总锁和原始遥测；保留启动器自己的选卡逻辑。 / Use the real selector with synthetic locks and telemetry.
                    plan, device_locks = Mock(), Mock(spec=Path)
                    plan.open.return_value = BytesIO(b"fixture")
                    probe = Mock(return_value=cards)
                    with patch.dict(reserve.__globals__, FOUR_PLAN=plan, HW_LOCK_DIR=device_locks,
                                    _hw_lock=Mock(), _hw_probe=probe), self.assertRaisesRegex(RuntimeError, "Assigned GPUs"):
                        reserve(owned)
                    probe.assert_called_once_with()
                    device_locks.mkdir.assert_not_called()

    def exercise_modes(self, name):
        src = launcher_source(name)
        if src is None:
            self.skipTest(f"{name} unavailable; set SASE_TAU2_LAUNCHER_DIR to the unmodified launcher directory")
        with TemporaryDirectory() as temp:
            pkg = Path(temp) / "fixture"
            pkg.mkdir()
            entry = pkg / name
            entry.write_bytes(src.read_bytes())
            if name != "launch-four.py":
                (pkg / "launch-four.py").write_text("# frozen four-card fixture\n")
            original = runpy.run_path(str(SCRIPTS / "tau2-prereg.py"))
            for relative in original["SOURCE"]:
                dest = pkg / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes((ROOT / relative).read_bytes())
            prior = pkg / "prior.json"
            history = pkg / "historical-simulation.json"
            write_json(history, {"messages": [{"role": "assistant"},
                    {"role": "user", "usage": {"prompt_tokens": 8, "completion_tokens": 2}}]})
            write_json(prior, [{"model": AGENT, "trajectory": str(history), "trajectory_sha256": file_hash(history)}])
            specs = {}
            for key in ("qwen", "mistral"):
                weight = pkg / f"{key}.gguf"
                weight.touch()
                alias = SERVICE[key]["model"]
                argv = [sys.executable, "-m", "<weight>", "--alias", alias, "--host", "127.0.0.1", "--port", "<port>",
                        "--ctx-size", "65536", "--parallel", "1", "--predict", "768", "--fit", "on", "--split-mode",
                        "layer", "--tensor-split", "0.5,0.5", "--log-verbosity", "2"]
                specs[key] = {"model": alias, "sha256": digest(key), "weights": str(weight), "argv": argv,
                              "binary_sha256": digest("fake-executable"), "logical_split": "0.5,0.5"}
            plan = {"services": specs, "protocol": PROTOCOL, "schedule": [[t, a] for t in TASKS for a in ARMS],
                    "upstream_commit": "synthetic-revision", "hermes_commit": "synthetic-revision",
                    "tau_source": str(pkg / "tau"), "hermes_source": str(pkg / "hermes"),
                    "prior_native": str(prior), "prior_native_sha256": file_hash(prior),
                    "tau_python": sys.executable, "hermes_python": sys.executable, "seed": 300,
                    "temperature": 0, "max_tokens_per_response": 768, "external_sha256": {},
                    "source_sha256": {p: file_hash(pkg / p) for p in original["SOURCE"]},
                    "launcher_sha256": file_hash(pkg / "launch-four.py")}
            write_json(pkg / "preregistration.json", plan)
            expected_git = [["git", "--no-optional-locks", "-C", plan[p], "rev-parse", "HEAD"]
                            for p in ("tau_source", "hermes_source")]
            def synthetic_revision(command, *, text=False):
                self.assertIn(command, expected_git)
                self.assertTrue(text)
                return "synthetic-revision\n"
            for flags in ([], ["--check"]):
                with self.subTest(launcher=name, flags=flags), patch.object(sys, "argv", [str(entry), *flags]), \
                        patch.object(sys, "dont_write_bytecode", True), patch.object(sys, "path", list(sys.path)), \
                        patch("subprocess.check_output", side_effect=synthetic_revision) as git, \
                        redirect_stdout(StringIO()) as stream, offline_read_only():
                    module = runpy.run_path(str(entry))
                    main = module.get("two_main") or module["main"]
                    # 指向合成父清单的摘要。 / Bind the bootstrap check to the synthetic parent manifest.
                    if name == "launch-two.py":
                        main.__globals__["PARENT_DIGEST"] = file_hash(pkg / "preregistration.json")
                    self.assertEqual(main(), 0)
                    self.assertTrue(stream.getvalue().strip())
                    expected_calls = expected_git if name == "launch-two.py" else []
                    self.assertEqual([c.args[0] for c in git.call_args_list], expected_calls)

    def test_two_card_check_never_probes_or_writes(self):
        self.exercise_modes("launch-two.py")

    def test_four_card_check_never_probes_or_writes(self):
        self.exercise_modes("launch-four.py")


if __name__ == "__main__":
    unittest.main()
