"""Matched multi-skill experiments for the Pi and Hermes host adapters."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import sys
import time

from .evaluate import ROOT, record_outcomes, write_json
from .evaluation import cases, score
from .core import parse_skill


ARMS = ("native", "catalog_fixed", "catalog_static", "catalog_dynamic")
HOSTS = ("pi", "hermes")
PROFILES = ("basic", "sparse")
SKILLS = ("paginate-continue", "paginate-stop")


def freeze(directory, seed, per_type):
    directory.mkdir(parents=True, exist_ok=True)
    tasks = [task for profile in PROFILES for task in cases(seed, per_type, profile=profile)]
    rng = random.Random(seed)
    ordered = list(tasks)
    rng.shuffle(ordered)
    schedule = []
    for task in ordered:
        arms = list(ARMS)
        rng.shuffle(arms)
        for arm in arms:
            hosts = list(HOSTS)
            rng.shuffle(hosts)
            schedule.extend([task["task_id"], arm, host] for host in hosts)
    plan = dict(version=1, seed=seed, per_type_per_profile=per_type, tasks=tasks,
                arms=ARMS, hosts=HOSTS, schedule=schedule, max_model_calls=6,
                max_output_tokens=768, context=65536, temperature=0, pi_core_timeout_ms=2000,
                primary="catalog_dynamic minus catalog_static, same tasks within host/model",
                secondary=["catalog_dynamic minus catalog_fixed", "catalog_dynamic minus native"],
                grouping="profile and generated page layout; the three goals share the same layout",
                handling="Unavailable execution is missing. Only complete first-page feedback followed by a classifiable reply scores the next action.")
    target = directory / "plan.json"
    if target.exists():
        if json.loads(target.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("A different plan already exists")
    else:
        write_json(target, plan)
    return plan


def fingerprint(host):
    shared = ["sase/catalog_evaluate.py", "sase/evaluate.py", "sase/evaluation.py", "sase/core.py",
              *[f"examples/catalog/{name}/SKILL.md" for name in SKILLS]]
    paths = (["scripts/eval-runner.mjs", "scripts/eval-page.ts", "scripts/answer-diagnostics.mjs",
              "plugins/pi/index.ts", "plugins/pi/client.mjs", "plugins/pi/first-page.mjs", "package-lock.json"] if host == "pi"
             else ["scripts/hermes-eval.py", "plugins/hermes/__init__.py", "plugins/hermes/plugin.yaml"])
    return {path: sha256((ROOT/path).read_bytes()).hexdigest() for path in shared+paths}


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def catalog_files(overrides):
    paths = {name: ROOT/"examples"/"catalog"/name/"SKILL.md" for name in SKILLS}
    supplied = set()
    for path in overrides:
        path = path.resolve(strict=True)
        name, _ = parse_skill(path.read_text(encoding="utf-8"))
        if name not in paths or name in supplied:
            raise ValueError(f"unexpected or repeated pagination skill: {name}")
        supplied.add(name)
        paths[name] = path
    # 两个宿主都用 Core 的 UTF-8 文本导入规则。 / Hash the exact text both hosts import.
    catalog = {}
    for name, path in paths.items():
        content = path.read_text(encoding="utf-8")
        version = name + "@" + sha256(content.encode()).hexdigest()
        catalog[name] = dict(path=str(path), skill_version=version)
    return catalog


def run(args):
    base = args.directory
    plan = json.loads((base/"plan.json").read_text())
    tasks = {item["task_id"]:item for item in plan["tasks"]}
    out = base/args.model_key/args.host
    out.mkdir(parents=True, exist_ok=True)
    ready = json.loads(args.service.read_text())
    skills = catalog_files(getattr(args, "skill_file", ()))
    manifest = dict(model=ready["model"], host=args.host, source_sha256=fingerprint(args.host),
                    plan_sha256=file_hash(base/"plan.json"), skills=skills,
                    service=str(args.service), model_sha256=args.model_sha256)
    manifest_path = out/"manifest.json"
    if manifest_path.exists() and manifest != json.loads(manifest_path.read_text()):
        raise ValueError("Source, plan or model changed since the previous trial")
    write_json(manifest_path, manifest)
    # 每项先原子落盘，重启只继续未完成的项。 / Publish each trial before advancing.
    rows = out/"trials"
    rows.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), SASE_PYTHON=sys.executable)
    plan_rows = [(task_id,arm) for task_id,arm,host in plan["schedule"] if host==args.host]
    with ExitStack() as stack:
        worker = None
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sase-catalog-ledgers-")))
        for i,(task_id,arm) in enumerate(plan_rows):
            target = rows/f"{i:04d}.json"
            if target.is_file():
                continue
            task = tasks[task_id]
            workspace = f"{args.model_key}-{args.host}-{task_id}-{arm}"
            db = scratch/f"{i:04d}.sqlite3"
            config = dict(case=task, arm=arm, workspace=workspace, db=str(db),
                          model=ready["model"], baseUrl=ready["endpoint"], catalogSkills=skills,
                          maxModelCalls=plan["max_model_calls"], maxTokens=plan["max_output_tokens"],
                          timeoutMs=600000, contextWindow=plan["context"], coreTimeoutMs=plan["pi_core_timeout_ms"])
            if args.host=="pi":
                proc = subprocess.run(["node", "scripts/eval-runner.mjs"], cwd=ROOT, env=env,
                                      text=True, input=json.dumps(config), capture_output=True, timeout=640)
                if proc.returncode:
                    raise RuntimeError(f"Pi runner exited {proc.returncode}: {proc.stderr[-600:]}")
                row = json.loads(proc.stdout)
            else:
                if worker is None:
                    errorlog = stack.enter_context((out/"host.log").open("a"))
                    worker = subprocess.Popen([args.hermes_python, str(ROOT/"scripts/hermes-eval.py"), "--jsonl"],
                                              cwd=ROOT, env=env, text=True, stdin=subprocess.PIPE,
                                              stdout=subprocess.PIPE, stderr=errorlog, bufsize=1)
                    stack.callback(worker.wait, 15)
                    stack.callback(worker.stdin.close)
                worker.stdin.write(json.dumps(config)+"\n")
                worker.stdin.flush()
                reply = worker.stdout.readline()
                if not reply:
                    raise RuntimeError("Hermes worker exited, see host.log")
                row = json.loads(reply)
            if row.get("task_id")!=task_id or row.get("arm")!=arm:
                raise ValueError("mismatched task or arm")
            if row.get("error") in ("setup_error","skill_version_mismatch","invalid_catalog_snapshot"):
                write_json(out/"runner-failure.json", dict(index=i, row=row))
                raise RuntimeError(f"Configuration failure in {task_id}/{arm}: {row['error']}")
            if arm!="native":
                row["opportunity_outcomes"] = record_outcomes(db, workspace, task, row)
                if db.is_file():
                    archive = target.with_suffix(".sqlite3")
                    pending = archive.with_suffix(".sqlite3.tmp")
                    shutil.copyfile(db,pending)
                    pending.replace(archive)
                    row["ledger"] = str(archive.relative_to(out))
            write_json(target, row)
            print(f"{i+1}/{len(plan_rows)} {task_id} {arm} {row.get('error') or row.get('termination_reason')}", flush=True)
    write_json(out/"completed.json", dict(trials=len(plan_rows), completed_at=time.time()))


def measured(task, row):
    action=row.get("first_page_next_action")
    local=None
    if action in ("next_page","stop","other_tools"):
        local=action==("next_page" if task["goal"]=="all" and len(task["pages"])>1 else "stop")
    final=score(task,row)["success"]
    return local,final


def paired(tasks, metrics, baseline):
    clusters=defaultdict(list)
    transitions=Counter()
    paired_final=[]
    local_pairs=[]
    for task in tasks:
        key=task["task_id"]
        l0,y0=metrics.get((key,baseline),(None,None))
        l1,y1=metrics.get((key,"catalog_dynamic"),(None,None))
        if y0 is not None and y1 is not None:
            difference=int(y1)-int(y0)
            paired_final.append(difference)
            clusters[key.rsplit("-",2)[0]].append(difference)
        if l0 is not None and l1 is not None:
            local_pairs.append(int(l1)-int(l0))
            if l1 and not l0 and y0 is not None and y1 is not None:
                transitions["win" if y1>y0 else "loss" if y1<y0 else "tie"]+=1
    # 三个任务共享首页数据，以数据布局为重采样单位。 / Resample shared-layout clusters.
    draws=[]
    groups=list(clusters.values())
    rng=random.Random(4209)
    if groups:
        for _ in range(4000):
            sampled=[x for group in rng.choices(groups,k=len(groups)) for x in group]
            draws.append(100*sum(sampled)/len(sampled))
        draws.sort()
    def delta(pairs):
        return dict(n=len(pairs), win=pairs.count(1), tie=pairs.count(0), loss=pairs.count(-1),
                    pp=(100*sum(pairs)/len(pairs) if pairs else None))
    return dict(final=delta(paired_final), local=delta(local_pairs),
                final_cluster_bootstrap95=[draws[99],draws[3899]] if draws else None,
                clusters=len(groups), final_on_local_improvements=dict(transitions))


def summarize(base):
    plan=json.loads((base/"plan.json").read_text())
    tasks={t["task_id"]:t for t in plan["tasks"]}
    cells={}
    for manifest in sorted(base.glob("*/*/manifest.json")):
        meta=json.loads(manifest.read_text())
        if "plan_sha256" not in meta:
            continue
        if meta["plan_sha256"]!=file_hash(base/"plan.json"):
            raise ValueError("manifest refers to another task plan")
        out=manifest.parent
        seen={}
        observed=defaultdict(Counter)
        for p in sorted((out/"trials").glob("*.json")):
            row=json.loads(p.read_text())
            key=(row["task_id"],row["arm"])
            if key in seen or key[0] not in tasks or key[1] not in ARMS:
                raise ValueError("unexpected or repeated trial")
            local,final=measured(tasks[key[0]],row)
            seen[key]=(local,final)
            counts=observed[key[1]]
            counts["completed_rows"]+=1
            if final is not None:
                counts["final_n"]+=1
                counts["final_success"]+=int(final)
            if local is not None:
                counts["local_n"]+=1
                counts["local_success"]+=int(local)
                if final is not None:
                    counts[f"local_{int(local)}_final_{int(final)}"]+=1
            eligible=[d for d in row.get("decisions",[]) if d.get("next_action") is not None]
            for d in eligible:
                if d.get("assignment")=="inject":
                    counts["selected_"+str(d.get("skill_version","")).split("@")[0]]+=1
                    counts["request_seen"]+=int("request_payload" in d.get("receipt_locations",[]))
        by_state={}
        for kind in sorted({task["task_type"] for task in tasks.values()}):
            relevant=[task for task in tasks.values() if task["task_type"]==kind]
            by_state[kind]=paired(relevant,seen,"catalog_static")
        cells[f"{out.parent.name}/{out.name}"]=dict(planned_per_arm=len(tasks),arms=observed,
                dynamic_vs_static_by_state=by_state,
                comparisons={a:paired(list(tasks.values()),seen,a) for a in ARMS[:-1]})
    write_json(base/"summary.json",cells)
    return cells


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    design=modes.add_parser("freeze")
    design.add_argument("--directory",type=Path,required=True)
    design.add_argument("--seed",type=int,default=112901)
    design.add_argument("--per-type",type=int,default=4)
    runner=modes.add_parser("run")
    runner.add_argument("--directory",type=Path,required=True)
    runner.add_argument("--model-key",required=True)
    runner.add_argument("--model-sha256",required=True)
    runner.add_argument("--service",type=Path,required=True)
    runner.add_argument("--host",choices=HOSTS,required=True)
    runner.add_argument("--hermes-python",default=sys.executable)
    runner.add_argument("--skill-file", type=Path, action="append", default=[],
                        help="replace a catalog example by its frontmatter name; repeat for another skill")
    reporting=modes.add_parser("summarize")
    reporting.add_argument("--directory",type=Path,required=True)
    args=parser.parse_args()
    if args.mode=="freeze":
        freeze(args.directory,args.seed,args.per_type)
    elif args.mode=="run":
        run(args)
    else:
        summarize(args.directory)


if __name__=="__main__":
    main()
