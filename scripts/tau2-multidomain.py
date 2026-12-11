#!/usr/bin/env python3
"""Run, resume, or replay a paired τ² study with frozen inputs and two local providers."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4

import tau2_multidomain_gpu as gpu

PROJECT = Path(__file__).resolve().parents[1]
DATA = Path("/data/xieshichao")
TAU = Path.home() / "tools/tau2-bench-v0.1.3"
HERMES = Path.home() / "tools/hermes-agent-v0.23.5"
WEIGHT = DATA / "models/qwen/qwen3.5-27b-q4_k_m/Qwen3.5-27B-Q4_K_M.gguf"
ALIAS = "qwen3.5-27b-q4_k_m"
ARMS = ("native", "task_static", "step_oneshot", "step_dynamic", "step_dynamic_evolve")
TRIAL = "scripts/tau2_multidomain_trial.py"


def read(file):
    return json.loads(file.read_bytes())


def save(file, obj):
    # 发布单个完整 JSON；中断后可安全辨认已完成产物。 / Publish complete records atomically.
    with tempfile.NamedTemporaryFile(
        dir=file.parent, mode="w", encoding="utf-8", delete=False
    ) as f:
        staging = Path(f.name)
        try:
            json.dump(
                obj, f, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False
            )
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
    staging.replace(file)


def digest(file):
    with file.open("rb") as fd:
        h = hashlib.sha256()
        for chunk in iter(lambda: fd.read(8 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def select_tasks(spec, ids):
    selected = []
    if spec == "all":
        selected = list(ids)
    else:
        for v in spec.split(","):
            if v in ids:
                selected.append(v)
            elif (m := re.fullmatch(r"(\d+)-(\d+)", v)) and int(m[1]) <= int(
                m[2]
            ) < 100000:
                selected.extend(str(i) for i in range(int(m[1]), int(m[2]) + 1))
            else:
                raise ValueError(f"Unsupported task ID/range: {v}")
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) - set(ids)
        or any(
            not x or "/" in x or "\x00" in x or len(x.encode()) > 245 for x in selected
        )
    ):
        raise ValueError("Unknown, empty, unsafe or duplicate task ID")
    return selected


def model_record(weight, alias, index, cache):
    weight = weight.resolve(strict=True)
    if weight.suffix.lower() != ".gguf" or not re.fullmatch(r"[\w.-]+", alias):
        raise ValueError("Expected a GGUF file and a simple local model alias")
    files = [weight]
    split = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", weight.name, re.I)
    if split:
        total = int(split[3])
        if int(split[2]) != 1 or not 1 <= total < 1000:
            raise ValueError("Pass the first shard of the GGUF")
        files = [
            weight.with_name(f"{split[1]}-{n:05d}-of-{total:05d}.gguf")
            for n in range(1, total + 1)
        ]
    for part in files:
        if part not in cache:
            with part.open("rb") as fd:
                if fd.read(4) != b"GGUF":
                    raise ValueError(f"Invalid GGUF header: {part}")
            cache[part] = digest(part)
    return dict(
        weight=str(weight),
        alias=alias,
        sha256=cache[weight],
        gpu_index=index,
        shards={str(f): cache[f] for f in files},
    )


def source_files(domain):
    scripts = PROJECT / "scripts"
    files = list(scripts.glob("tau2_multidomain*.py")) + [Path(__file__).resolve()]
    files += [
        scripts / name
        for name in (
            "tau2_hermes.py",
            "tau2_wire.py",
            "tau2_policy.py",
            "tau2_system_prompt.py",
        )
    ]
    files += list((scripts / "tau2-skills").glob(domain + "-*.md"))
    files += list((PROJECT / "sase").glob("*.py"))
    if not any(p.suffix == ".md" for p in files):
        raise ValueError("No approved skill sources for domain")
    return {str(p.relative_to(PROJECT)): digest(p) for p in sorted(set(files))}


def git_head(path):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def plan_for(args):
    domain_dir = args.tau_root / "data/tau2/domains" / args.domain
    task_file = domain_dir / "tasks.json"
    task_ids = [str(row["id"]) for row in read(task_file)]
    arms = args.arms.split(",")
    if len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError("Unknown or duplicate arm")
    tasks = select_tasks(args.tasks, task_ids)
    cache = {}
    return dict(
        protocol="sase-tau2-multidomain-v1",
        run_id=args.output.name,
        domain=args.domain,
        tasks=tasks,
        arms=arms,
        seed=args.seed,
        max_steps=args.max_steps,
        max_errors=10,
        max_tokens=768,
        temperature=0,
        ctx_size=args.ctx_size,
        agent=model_record(args.agent_weight, args.agent_alias, 3, cache),
        user=model_record(args.user_weight, args.user_alias, 2, cache),
        server=str(args.server.resolve(strict=True)),
        server_sha256=digest(args.server),
        tau_root=str(args.tau_root.resolve()),
        tau_commit=git_head(args.tau_root),
        hermes_root=str(args.hermes_root.resolve()),
        hermes_commit=git_head(args.hermes_root),
        hermes_python=str(args.hermes_python.absolute()),
        tau_python=str(args.tau_python.absolute()),
        domain_inputs={
            str(p.relative_to(domain_dir)): digest(p)
            for p in sorted(domain_dir.rglob("*"))
            if p.is_file() and p.suffix in (".json", ".md", ".toml")
        },
        sources=source_files(args.domain),
    )


def assert_snapshot(root, plan):
    for rel, expected in plan["sources"].items():
        if digest(root / "sources" / rel) != expected:
            raise ValueError(f"Run source snapshot changed: {rel}")


def freeze(root, plan):
    target = root / "run.json"
    if target.exists():
        if read(target) != plan:
            raise ValueError(
                "Run manifest differs; use the original input configuration or a new output directory"
            )
    else:
        if any(p.name not in ("scheduler.lock", "sources") for p in root.iterdir()):
            raise ValueError("Refusing a nonempty, unregistered output directory")
        for rel, expected in plan["sources"].items():
            dest = root / "sources" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PROJECT / rel, dest)
            if digest(dest) != expected:
                raise ValueError(f"Source changed while freezing: {rel}")
        save(target, plan)
    assert_snapshot(root, plan)


def verify_cell(folder, plan, task, arm):
    row = read(folder / "rescore.json")
    if (row["run_id"], row["domain"], str(row["task_id"]), row["arm"]) != (
        plan["run_id"],
        plan["domain"],
        task,
        arm,
    ):
        raise ValueError(f"Unexpected rescore identity in {folder}")
    if (
        row["official_rescore"] != row["reward"]
        or row["receipt_sha256"] != digest(folder / "receipt.json")
        or row["trajectory_sha256"] != digest(folder / "simulation.json")
    ):
        raise ValueError(f"Damaged or conflicting official score in {folder}")
    return row


def evidence(root, ready):
    return {
        role: dict(
            ready=str(f.relative_to(root)),
            sha256=digest(f),
            gpu=read(f)["gpu"],
            layers=read(f)["offloaded_layers"],
        )
        for role, f in ready.items()
    }


def driver(plan, root):
    return [
        plan["tau_python"],
        "-B",
        str(root / "sources" / TRIAL),
        "--tau-root",
        plan["tau_root"],
    ]


def replay(root, plan, folder, log, lock):
    cmd = driver(plan, root) + ["--rescore", str(folder)]
    if gpu._two_wait_trial(cmd, log, lock.fileno()) != 0:
        raise RuntimeError(f"Official replay failed for {folder}; see {log.name}")


def scored_attempts(previous):
    # final 或 pending 都代表已有轨迹，只能复评。 / Both names identify an existing official episode.
    return sorted(
        {
            path.parent
            for pattern in (
                "*/trial/simulation.json",
                "*/trial/simulation.pending.json",
            )
            for path in previous.glob(pattern)
        }
    )


def obtain_cell(root, plan, task, arm, ready, lock, history):
    dest = root / "trials" / ("task-" + task) / arm
    previous = root / "attempts" / ("task-" + task) / arm
    pending = scored_attempts(previous)
    if len(pending) + int(dest.exists()) > 1:
        raise ValueError(f"Conflicting archived trajectories at {task}/{arm}")
    if dest.exists():
        verify_cell(dest, plan, task, arm)
        return dest
    if pending:
        attempt = pending[0].parent
        folder = attempt / "trial"
        # 一旦有正式轨迹就只复评，绝不因低分重新采样。 / Recover scored work without drawing a second episode.
        with (attempt / "recovery.log").open("ab") as log:
            replay(root, plan, folder, log, lock)
    else:
        if ready is None:
            raise ValueError(f"Missing trajectory for {task}/{arm}")
        attempt = previous / uuid4().hex
        attempt.mkdir(parents=True)
        folder = attempt / "trial"
        save(
            attempt / "deployment.json",
            dict(
                run_id=plan["run_id"],
                run_manifest_sha256=digest(root / "run.json"),
                domain=plan["domain"],
                task_id=task,
                arm=arm,
                providers=evidence(root, ready),
            ),
        )
        cmd = driver(plan, root) + [
            "--task",
            task,
            "--domain",
            plan["domain"],
            "--arm",
            arm,
            "--run-id",
            plan["run_id"],
            "--agent-ready",
            str(ready["agent"]),
            "--user-ready",
            str(ready["user"]),
            "--hermes-python",
            plan["hermes_python"],
            "--output",
            str(folder),
            "--seed",
            str(plan["seed"]),
            "--max-steps",
            str(plan["max_steps"]),
            "--max-errors",
            str(plan["max_errors"]),
            "--max-tokens",
            str(plan["max_tokens"]),
        ]
        if history is not None:
            save(attempt / "credit-before.json", history)
            cmd += ["--history", str(attempt / "credit-before.json")]
        print(f"start task={task} arm={arm} attempt={attempt.name}", flush=True)
        with (attempt / "log").open("xb") as log:
            code = gpu._two_wait_trial(cmd, log, lock.fileno())
        save(attempt / "exit.json", dict(returncode=code))
        if code != 0:
            raise RuntimeError(f"Trial failed (exit {code}): {attempt}")
    verify_cell(folder, plan, task, arm)
    for name in ("deployment.json", "credit-before.json"):
        if (attempt / name).exists():
            shutil.copyfile(attempt / name, folder / name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(dest)
    return dest


def run_cells(root, plan, ready, lock, *, rescore=False):
    from tau2_multidomain_policy import history_snapshot, apply_official_credit
    from tau2_multidomain_report import write_reports

    db = root / "credit.sqlite3"
    n = 0
    for task in plan["tasks"]:
        for arm in plan["arms"]:
            evolves = arm == "step_dynamic_evolve"
            history = (
                history_snapshot(db, plan["domain"])
                if evolves and not rescore
                else None
            )
            cell = obtain_cell(root, plan, task, arm, ready, lock, history)
            if rescore:
                with (root / "replay.log").open("ab") as log:
                    replay(root, plan, cell, log, lock)
            row = verify_cell(cell, plan, task, arm)
            after = cell / "credit-after.json"
            if evolves and (not rescore or not after.exists()):
                update = apply_official_credit(db, row, cell)
                if not after.exists():
                    save(
                        after,
                        dict(
                            update=update, snapshot=history_snapshot(db, plan["domain"])
                        ),
                    )
            n += 1
            print(
                f"verified {n}/{len(plan['tasks']) * len(plan['arms'])} task={task} arm={arm} reward={row['reward']}",
                flush=True,
            )
    write_reports(root)
    save(
        root / "finished.json",
        dict(
            actual_n=n,
            run_manifest_sha256=digest(root / "run.json"),
            domain=plan["domain"],
            evaluator="EvaluationType.ALL",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domain", choices=("airline", "retail", "telecom"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tasks",
        default="all",
        help="all, comma-separated official IDs, or numeric ranges",
    )
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--agent-weight", type=Path, default=WEIGHT)
    parser.add_argument("--agent-alias", default=ALIAS)
    parser.add_argument("--user-weight", type=Path, default=WEIGHT)
    parser.add_argument("--user-alias", default=ALIAS)
    parser.add_argument(
        "--gpus", choices=["2,3"], default="2,3", help="fixed order: user,agent"
    )
    parser.add_argument("--tau-root", type=Path, default=TAU)
    parser.add_argument("--hermes-root", type=Path, default=HERMES)
    parser.add_argument(
        "--tau-python", type=Path, default=DATA / "envs/sase-tau2-v0.1.3/bin/python"
    )
    parser.add_argument(
        "--hermes-python",
        type=Path,
        default=DATA / "envs/sase-hermes-0.23.5/bin/python",
    )
    parser.add_argument(
        "--server",
        type=Path,
        default=Path.home() / "tools/llama.cpp-b12823/build-cuda86/bin/llama-server",
    )
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--ctx-size", type=int, default=65536)
    mode = parser.add_mutually_exclusive_group()
    for name in ("run", "rescore", "check"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    root = args.output.expanduser().absolute()
    if (
        root.is_symlink()
        or root.resolve() != root
        or args.max_steps < 1
        or args.ctx_size <= 768
    ):
        parser.error("Invalid output path or limits")
    if args.rescore:
        plan = read(root / "run.json")
        if plan["domain"] != args.domain:
            parser.error("Requested replay domain differs from archive")
        assert_snapshot(root, plan)
        if git_head(Path(plan["tau_root"])) != plan["tau_commit"]:
            raise ValueError("Official tau2 revision differs")
        domain_dir = Path(plan["tau_root"]) / "data/tau2/domains" / args.domain
        if any(
            digest(domain_dir / rel) != expected
            for rel, expected in plan["domain_inputs"].items()
        ):
            raise ValueError("Official domain files differ from the registered input")
    else:
        plan = plan_for(args)
    if not (args.run or args.rescore):
        print(
            f"{plan['domain']}: {len(plan['tasks'])} tasks × {len(plan['arms'])} arms; fixed GPU user=2 agent=3"
        )
        return
    if not args.rescore:
        root.mkdir(parents=True, exist_ok=True)
    with (root / "scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.rescore:
            freeze(root, plan)
        # 使用本批冻结的策略和报告代码，长批次不受后续编辑影响。 / Import study policy and reports from the snapshot.
        sys.path[:0] = [str(root / "sources" / "scripts"), str(root / "sources")]
        todo = any(
            not (root / "trials" / ("task-" + t) / a).is_dir()
            and not scored_attempts(root / "attempts" / ("task-" + t) / a)
            for t in plan["tasks"]
            for a in plan["arms"]
        )
        with contextlib.ExitStack() as session:
            ready = None
            if todo and not args.rescore:
                service = root / "services" / uuid4().hex
                service.mkdir(parents=True)
                ready = session.enter_context(gpu.providers(plan, service))
            run_cells(root, plan, ready, lock, rescore=args.rescore)


if __name__ == "__main__":
    main()
