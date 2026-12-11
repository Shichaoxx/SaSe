"""从可迁移的合成轨迹重放五臂汇总。 / Replay paired reports from portable synthetic trials."""

# ruff: noqa: E402
import json
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from tau2_multidomain_policy import (
    ARMS,
    DOMAINS,
    Policy,
    apply_official_credit,
    approved_catalog,
    history_snapshot,
    local_metrics,
)
from tau2_multidomain_report import compare, write_reports
from tau2_multidomain_trial import (
    COMMIT,
    EVALUATOR,
    HERMES_COMMIT,
    HOST,
    MODEL_USER,
    PROTOCOL,
    AgentAudit,
    credit_id,
    file_sha,
    summarize,
    tool_contract,
)
from tau2_system_prompt import system_prompt_hashes


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")


def native_prompt(home, policy="Synthetic policy"):
    return (
        f"{policy}\n\nActive Hermes profile: default. Other profiles (if any) live under {home}/hermes/profiles/<name>/.\n"
        "\nConversation started: Friday, December 04, 2026\nModel: synthetic\n"
        f"\n# Hermes runtime environment\nHost: Linux\nUser home directory: {home}\nCurrent working directory: {home}\n"
        f"Scratch directory: {home}/hermes/cache/scratch (TMPDIR points here)\n\n<!-- End Hermes runtime environment -->"
    )


def fixture(root, domain="airline", arms=ARMS):
    model = {"alias": "synthetic-27b", "sha256": "a" * 64}
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a test ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                },
            },
        }
    ]
    plan = {
        "run_id": "example",
        "domain": domain,
        "tasks": ["case-0", "case-1"],
        "arms": list(arms),
        "seed": 317,
        "agent": {**model, "gpu_index": 3},
        "user": {**model, "gpu_index": 2},
        "tau_commit": COMMIT,
        "hermes_commit": HERMES_COMMIT,
        "domain_inputs": {"tasks.json": "c" * 64},
        "ctx_size": 65536,
        "server_sha256": "b" * 64,
        "temperature": 0,
        "max_tokens": 768,
        "max_steps": 10,
        "max_errors": 5,
    }
    save(root / "run.json", plan)
    service, proofs = {}, {}
    for index, role in enumerate(("agent", "user")):
        gpu = [[plan[role]["gpu_index"], "GPU-" + str(index)]]
        endpoint = {"model": model["alias"], "endpoint": f"http://127.0.0.1:{42000 + index}/v1"}
        service[role + "_model"] = endpoint
        path = root / "services" / "id" / role / "ready.json"
        save(
            path,
            {
                **endpoint,
                "model_sha256": model["sha256"],
                "binary_sha256": plan["server_sha256"],
                "gpu": gpu,
                "offloaded_layers": 4,
                "total_layers": 4,
                "context_per_slot": plan["ctx_size"],
                "slots": 1,
            },
        )
        proofs[role] = {
            "ready": str(path.relative_to(root)),
            "sha256": file_sha(path),
            "gpu": gpu,
            "layers": 4,
        }
    db = root / "evolution.sqlite3"
    for task in plan["tasks"]:
        for arm in arms:
            folder = root / "trials" / ("task-" + task) / arm
            folder.mkdir(parents=True)
            identity = {"domain": domain, "arm": arm, "task_id": task, "run_id": plan["run_id"]}
            config = {
                k: plan[k] for k in ("max_steps", "max_errors", "max_tokens", "temperature", "seed")
            }
            config.update(
                **identity,
                **service,
                host=HOST,
                user_implementation=MODEL_USER,
                evaluator=EVALUATOR,
                protocol=PROTOCOL,
                tau2_commit=COMMIT,
                task_set_sha256=plan["domain_inputs"]["tasks.json"],
            )
            save(folder / "config.json", config)
            save(
                folder / "deployment.json",
                {**identity, "providers": proofs, "run_manifest_sha256": file_sha(root / "run.json")},
            )
            before = history_snapshot(db, domain) if arm == "step_dynamic_evolve" else None
            policy = Policy(
                domain,
                arm,
                approved_catalog(domain, folder / "skills.sqlite3", credit_id(config)),
                run_id=credit_id(config),
                history=before,
            )
            policy.start_generation()
            user = {"role": "user", "content": "Please check my account."}
            policy.user(user["content"])
            home = f"/tmp/tmp{ARMS.index(arm):08d}" if arm != "task_static" else "/tmp/tmp00000000"
            policy_text = (
                "Different policy" if (task, arm) == ("case-1", "step_oneshot") else "Synthetic policy"
            )
            body = {
                "messages": [{"role": "system", "content": native_prompt(home, policy_text)}, user],
                "tools": tools,
            }
            audit = AgentAudit(policy)
            audit.official_tool_contract = tool_contract(tools)
            _, record = audit.prepare(body)
            status = 503 if (task, arm) == ("case-1", "step_dynamic") else 200
            record.update(
                status=status, wire_reply={"actions": [], "text_sha256": sha256(b"OK").hexdigest()}
            )
            runtime = {
                "commit": HERMES_COMMIT,
                "version": HOST.removeprefix("hermes-"),
                "agent_source": "/synthetic/hermes/run_agent.py",
                "cuda_visible_devices": "",
            }
            save(folder / "host-runtime.json", runtime)
            proof = {
                **policy.result(),
                "host_api": [],
                "host_runtime": runtime,
                "official_tool_contract": audit.official_tool_contract,
                "wire_tool_sets": audit.wire_tool_sets,
            }
            reward = int(task == "case-0" or arm != "native")
            sim = {
                "task_id": task,
                "messages": [user, {"role": "assistant", "content": "OK"}],
                "seed": config["seed"],
                "reward_info": {"reward": reward, "reward_breakdown": {"DB": reward}},
                "duration": 2,
                "termination_reason": "user_stop",
            }
            save(folder / "receipt.json", proof)
            save(folder / "simulation.json", sim)
            summary = summarize(
                config, sim, proof, local_metrics(proof, sim), folder, folder / "simulation.json"
            )
            official = {**summary, "official_rescore": reward, "evaluator": EVALUATOR}
            save(folder / "summary.json", summary)
            save(folder / "rescore.json", official)
            if before is not None:
                save(folder / "credit-before.json", before)
                update = apply_official_credit(db, official, folder)
                save(
                    folder / "credit-after.json",
                    {"update": update, "snapshot": history_snapshot(db, domain)},
                )
    return plan


class MultidomainReportTests(unittest.TestCase):
    def test_paired_all_domains_and_replay(self):
        for domain in DOMAINS:
            with self.subTest(domain=domain), TemporaryDirectory() as temp:
                root = Path(temp)
                fixture(root, domain)
                report = write_reports(root)
                self.assertEqual(report, compare(root))
                self.assertEqual(report, json.loads((root / "compare-report.json").read_bytes()))
                self.assertEqual(report["official_rescore_count"], 10)
                self.assertEqual(len(report["paired"]), 10)
                self.assertEqual(report["paired"]["step_dynamic_vs_native"]["wins"], 1)
                self.assertEqual(report["arms"]["native"]["official_success"]["denominator"], 2)
                self.assertEqual(report["arms"]["native"]["next_tool_success"]["unknown"], 2)
                self.assertIsNone(report["arms"]["native"]["next_tool_success"]["rate"])
                self.assertEqual(len(report["arms"]["step_dynamic_evolve"]["evolution_updates"]), 2)
                prompt = report["first_agent_system_vs_native"]
                self.assertEqual(
                    prompt["step_oneshot"]["by_task"]["case-1"], "different_after_normalization"
                )
                self.assertEqual(prompt["step_dynamic"]["counts"]["unavailable"], 1)
                self.assertEqual(prompt["step_dynamic_evolve"]["counts"]["private_home_only"], 2)
                self.assertEqual(prompt["task_static"]["counts"]["raw_match"], 2)

    def test_incomplete_wrong_seed_and_tampered_credit_raise(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root, arms=("native", "step_dynamic_evolve"))
            self.assertEqual(len(compare(root)["unregistered_arms"]), 3)
            folder = root / "trials/task-case-0/step_dynamic_evolve"
            before = folder / "credit-before.json"
            saved = before.read_bytes()
            changed = json.loads(saved)
            changed["revision"] += 1
            save(before, changed)
            with self.assertRaisesRegex(ValueError, "snapshot"):
                compare(root)
            before.write_bytes(saved)
            cfg = folder / "config.json"
            changed = json.loads(cfg.read_bytes())
            changed["seed"] += 1
            save(cfg, changed)
            with self.assertRaisesRegex(ValueError, "seed"):
                compare(root)
            folder.rename(root / "incomplete")
            with self.assertRaisesRegex(ValueError, "missing"):
                write_reports(root)
            self.assertFalse((root / "compare-report.json").exists())

    def test_normalization_preserves_policy_and_runtime_semantics(self):
        a, b = "/tmp/tmpabcd1234", "/tmp/tmpzzzz9999"
        text = native_prompt(a, f"Keep the literal string {a}")
        other = native_prompt(b, f"Keep the literal string {a}")
        hashes = system_prompt_hashes(text)
        self.assertNotEqual(hashes["raw_sha256"], system_prompt_hashes(other)["raw_sha256"])
        self.assertEqual(hashes["normalized_sha256"], system_prompt_hashes(other)["normalized_sha256"])
        suffix = (
            "\n\n[SaSe approved procedure for this assistant request]\nOnly return authorized items."
        )
        self.assertEqual(
            system_prompt_hashes(text + suffix)["normalized_sha256"],
            system_prompt_hashes(other + suffix)["normalized_sha256"],
        )
        self.assertNotEqual(
            system_prompt_hashes(text + suffix)["normalized_sha256"], hashes["normalized_sha256"]
        )
        for altered in (
            text.replace("Keep", "Change"),
            text.replace("Model: synthetic", "Model: other"),
            text.replace("December 04", "December 05"),
            text.replace("TMPDIR points here", "elsewhere"),
            other.replace(f"Keep the literal string {a}", f"Keep the literal string {b}"),
        ):
            self.assertNotEqual(
                hashes["normalized_sha256"], system_prompt_hashes(altered)["normalized_sha256"]
            )

    def test_legacy_report_compares_raw_and_normalized_at_same_boundary(self):
        helpers = runpy.run_path(str(Path(__file__).with_name("test_tau2_compare_report.py")))
        retail_compare = runpy.run_path(str(SCRIPTS / "tau2-compare-report.py"))["compare"]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            helpers["synthetic_run"](root)
            for arm, home in (("native", "/tmp/tmpabcd1234"), ("static", "/tmp/tmpzzzz9999")):

                def replace_prompt(_, receipt):
                    r = next(item for item in receipt["requests"] if item["opportunity"])
                    suffix = r["outbound_system"][len(r["native_system"]) :]
                    r["native_system"] = native_prompt(home)
                    r["outbound_system"] = r["native_system"] + suffix
                    r["leading_system_sha256"] = system_prompt_hashes(r["native_system"])["raw_sha256"]

                helpers["update_cell"](root, "48", arm, replace_prompt)
            result = retail_compare(root)["native_system_match"]["static"]
            self.assertEqual(result["by_task"]["48"], {"raw_sha256": False, "normalized_sha256": True})
            self.assertEqual(result["by_task"]["0"], {"raw_sha256": None, "normalized_sha256": None})
            self.assertEqual(result["normalized_sha256"]["denominator"], 3)


if __name__ == "__main__":
    unittest.main()
