"""Validate or explicitly execute the preregistered four-task retail ablation."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from uuid import uuid4

from tau2_policy import ARMS, SKILLS, Opportunity, digest, local_metrics

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "tau2-retail-first-customer-after-tool-v1"
DRIVER = ROOT / "scripts/tau2-retail.py"
SOURCE = ["sase/core.py", "sase/__init__.py", "scripts/tau2_policy.py", "scripts/tau2_wire.py",
          "scripts/tau2_hermes.py", "scripts/tau2-retail.py", "scripts/tau2-batch.py",
          "scripts/tau2-prereg.py", "scripts/tau2-run.sh", "scripts/tau2-prereg.md", "tests/test_tau2_ablation.py",
          *["scripts/tau2-skills/"+s+".md" for s in SKILLS]]
TASKS = ("0","24","48","72")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    temp = path.with_name("." + path.name + "." + uuid4().hex)
    with temp.open("x") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def commit(repo):
    return subprocess.check_output(["git","--no-optional-locks","-C",str(repo),"rev-parse","HEAD"],text=True).strip()


def service_spec(which,reference_ready_dir):
    data = read(reference_ready_dir/which/"ready.json")
    args = list(data["args"])
    binary, model = Path(args[0]), Path(data["canonical_weight"])
    for flag, value in (("-m", "<weight>"), ("--port", "<port>")):
        args[args.index(flag)+1] = value
    return dict(model=data["model"], sha256=data["model_sha256"], weights=str(model), argv=args,
                binary_sha256=sha(binary), logical_split=args[args.index("--tensor-split")+1])


def freeze(out, baseline, tau, hermes, tau_python, hermes_python, launcher, reference_ready_dir):
    if out.exists():
        raise FileExistsError(out)
    prior = read(baseline/"tau2/preregistration.json")
    # 固定排序，三臂穿插且每题重新初始化。 / Interleave arms, with a fresh world and host in every cell.
    groups = [("48",("dynamic","native","static")), ("0",("native","static","dynamic")),
              ("72",("static","dynamic","native")), ("24",("dynamic","static","native"))]
    plan = dict(protocol=PROTOCOL, registered_utc=datetime.now(timezone.utc).isoformat(),
                task_ids=list(TASKS), arms=ARMS, agent_model="mistral", user_model="qwen",
                schedule=[[t, order[round_no]] for round_no in range(3) for t,order in groups],
                max_steps=60, max_errors=10, max_tokens_per_response=768, temperature=0, seed=300,
                concurrent_conversations=1, host="Hermes Agent 0.23.5", simulator="official tau2 UserSimulator",
                dataset="retail", upstream_commit=prior["upstream_commit"], hermes_commit=commit(hermes),
                tau_source=str(tau), hermes_source=str(hermes), tau_python=str(tau_python), hermes_python=str(hermes_python),
                external_sha256={str(src):sha(src) for src in [
                    tau/"pdm.lock", *(tau/"data/tau2/domains/retail"/name for name in ("tasks.json","db.json","policy.md")),
                    hermes/"run_agent.py", tau/"src/tau2/orchestrator/orchestrator.py",
                    tau/"src/tau2/evaluator/evaluator.py", tau/"src/tau2/user/user_simulator.py"]},
                services={which:service_spec(which,reference_ready_dir) for which in ("qwen","mistral")},
                source_sha256={name:sha(ROOT/name) for name in SOURCE}, launcher_sha256=sha(launcher),
                prior_native=str(baseline/"tau2/rescore.json"), prior_native_sha256=sha(baseline/"tau2/rescore.json"),
                design="Previously scored development cases; mechanistic replication. Fresh native/static/dynamic on all four; no training or unseen-task claim.",
                opportunity="First nonterminal official customer turn routed to the agent after a completed authoritative tool batch. One opportunity per conversation, all arms. Terminal markers, missing replies and retries cannot create an additional delivery.",
                selection="Static is selected from first customer message. Dynamic uses current customer message and latest completed batch error flags. Exact precedence/lexicon frozen in scripts/tau2_policy.py; changing intent outranks failed lookup, explicit confirmation and requested changes. No reference actions, grader state or task ID in the policy.",
                catalog=SKILLS, placement="Append once to a copy of the unique leading system message in the outgoing agent request; preserve its original prefix and all other messages byte-for-byte as JSON values. Native records the original/unchanged system. Compare per-task actual baseline system hashes and report missing/mismatching pairs. No persistence or customer/simulator modification.",
                primary="Official EvaluationType.ALL paired four-task score; dynamic vs native and static W/T/L. All four tasks per arm including zero and no opportunity.",
                secondary="Matched next official assistant action and any immediate tool results, via exact customer time/order, provider action name/arguments or text digest, then official IDs. Require an exact wire ID/order/argument and one request per official generation; treat retries or rewritten IDs as unidentifiable. Report missing/unknown/no tool/parallel separately. Only one unambiguous tool return enters the local success rate. Tool response without an error measures execution success, not whether the business action was correct. Show local by global official 2x2 and unknown strata; DB and concrete communicate checks separate; no claims of causality conditional on exposure.",
                budget="Single conversation at once; fixed 60 official steps, 10 consecutive errors and maximum 768 generation tokens. Historical hot Mistral four-task wall time 514 s; 12 trajectories extrapolate ~26 min plus cold start/queue/changed lengths.",
                results="New run directory specified explicitly. Input archive/plan and prior successful or failed outcomes remain intact. No automatic rerun after any scored simulation. Retain incomplete infrastructure attempts.")
    history={}
    for task in TASKS:
        data=read(baseline/"tau2/mistral"/("task-"+task)/"simulation.json")
        boundary=replay_boundary("native",{},data["messages"]).boundary
        history[task]={k:boundary[k] for k in ("user_number","static_skill","dynamic_skill")} if boundary else None
    plan["historical_native_cpu_replay"]=history
    if commit(tau)!=plan["upstream_commit"]:
        raise ValueError("incorrect tau2 checkout")
    with tempfile.TemporaryDirectory(prefix=".tau2-registration-",dir=out.parent) as temp:
        stage=Path(temp)/"package"
        stage.mkdir()
        for name in SOURCE:
            dest=stage/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copy2(ROOT/name,dest)
        (stage/"run.sh").symlink_to("scripts/tau2-run.sh")
        (stage/"README.md").symlink_to("scripts/tau2-prereg.md")
        shutil.copy2(launcher,stage/"launch-four.py")
        save(stage/"preregistration.json",plan)
        stage.rename(out)


def check(root):
    plan = read(root/"preregistration.json")
    if plan["protocol"]!=PROTOCOL or sorted(map(tuple,plan["schedule"]))!=sorted((t,a) for t in TASKS for a in ARMS):
        raise ValueError("unexpected schedule or protocol")
    if sha(root/"launch-four.py")!=plan["launcher_sha256"]:
        raise ValueError("four-card launcher changed")
    for name, checksum in plan["source_sha256"].items():
        if sha(root/name)!=checksum:
            raise ValueError("changed package file "+name)
    if set(plan["source_sha256"]) != set(SOURCE):
        raise ValueError("incomplete source snapshot")
    for name, checksum in plan["external_sha256"].items():
        if sha(Path(name))!=checksum:
            raise ValueError("changed dependency "+name)
    for path,key in ((Path(plan["tau_source"]),"upstream_commit"),(Path(plan["hermes_source"]),"hermes_commit")):
        if commit(path)!=plan[key]:
            raise ValueError("dependency checkout changed "+str(path))
    if not all(os.access(plan[p],os.X_OK) for p in ("tau_python","hermes_python")):
        raise ValueError("missing interpreter")
    if sha(Path(plan["prior_native"]))!=plan["prior_native_sha256"]:
        raise ValueError("prior archive changed")
    return plan


def verify_services(plan, ready_dir):
    # 仅 --run 会查服务。 / No socket or model access in the default check.
    from urllib.request import build_opener, ProxyHandler
    from tau2_wire import NoRedirect
    opener=build_opener(ProxyHandler({}),NoRedirect())
    seen=set()
    service_files={}
    for name,spec in plan["services"].items():
        path=ready_dir/name/"ready.json"
        info=read(path)
        url=urlsplit(info["endpoint"])
        if url.scheme!="http" or url.hostname!="127.0.0.1" or url.path!="/v1" or not url.port or url.username or url.query or url.fragment:
            raise ValueError("invalid loopback service URL")
        if (info["model"],info["model_sha256"])!=(spec["model"],spec["sha256"]):
            raise ValueError("model alias or declared hash differs")
        proc=Path("/proc")/str(int(info["pid"]))
        args=proc.joinpath("cmdline").read_bytes().decode().rstrip("\0").split("\0")
        if args!=info["args"] or args[args.index("--port")+1]!=str(url.port):
            raise ValueError("ready file does not match live process")
        if sha(proc/"exe")!=spec["binary_sha256"] or sha(Path(args[args.index("-m")+1]))!=spec["sha256"]:
            raise ValueError("binary or loaded weight changed")
        args[args.index("-m")+1]="<weight>"
        args[args.index("--port")+1]="<port>"
        if args!=spec["argv"]:
            raise ValueError("server options differ from registration")
        env=dict(k.split(b"=",1) for k in (proc/"environ").read_bytes().split(b"\0") if b"=" in k)
        devices=env.get(b"CUDA_VISIBLE_DEVICES",b"").decode().split(",")
        gpu_info=info["gpu"]
        gpu_ids={str(row[0]):str(row[1]) for row in gpu_info}
        expected=[str(row[1]) for row in gpu_info]
        actual=[gpu_ids.get(d,d) for d in devices]
        if actual!=expected or len(set(actual))!=2 or seen.intersection(actual):
            raise ValueError("expected two disjoint two-card providers")
        seen.update(actual)
        with opener.open(info["endpoint"].removesuffix("/v1")+"/props",timeout=5) as r:
            props=json.load(r)
        with opener.open(info["endpoint"]+"/models",timeout=5) as r:
            models=json.load(r)
        if props["total_slots"]!=1 or props["default_generation_settings"]["n_ctx"]!=65536 or spec["model"] not in [m["id"] for m in models["data"]]:
            raise ValueError("live model metadata differs")
        service_files[name]=path
    return service_files


def replay_boundary(arm,actual,messages):
    from types import SimpleNamespace
    replay=Opportunity(arm,actual)
    batch=[]
    for i,m in enumerate(messages):
        if m["role"]=="tool":
            batch.append(SimpleNamespace(id=m["id"],error=m["error"]))
            continue
        if batch:
            replay.tools(batch)
            batch=[]
        if m["role"]=="user" and i+1 < len(messages) and messages[i+1]["role"]=="assistant":
            replay.user(m["content"])
    return replay


def verify_evidence(trial,task,arm,plan,official):
    data, evidence, config = read(trial/"simulation.json"), read(trial/"receipt.json"), read(trial/"config.json")
    if not(config.get("arm")==arm==evidence["arm"] and config["protocol"]==PROTOCOL and data["task_id"]==task.id):
        raise ValueError("different experimental arm or task")
    with closing(sqlite3.connect((trial/"skills.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
        items=db.execute("""SELECT s.name,s.version,s.body,s.content FROM active a JOIN skills s
            ON a.workspace=s.workspace AND a.name=s.name AND a.version=s.version""").fetchall()
    actual={}
    for name, version, body, content in items:
        if name not in SKILLS or content!=(ROOT/"scripts/tau2-skills"/(name+".md")).read_text() or version!=name+"@"+digest(content):
            raise ValueError("unapproved catalog entry")
        actual[name]=dict(version=version,body=body,sha256=digest(body))
    if set(actual)!=set(SKILLS) or actual!=evidence["catalog"] or len(items)!=len(SKILLS):
        raise ValueError("catalog evidence mismatch")
    replay=replay_boundary(arm,actual,data["messages"])
    if replay.boundary!=evidence["boundary"]:
        raise ValueError("common opportunity disagrees with official dialogue")
    metric=local_metrics(evidence,data)
    if metric!=official["local"]:
        raise ValueError("local score did not reproduce")
    return {**official,"local":metric,"receipt_sha256":sha(trial/"receipt.json")}


def report(output, plan, rows):
    total={a:sum(rows[t,a]["reward"] for t in TASKS) for a in ARMS}
    pairs={}
    for other in ("native","static"):
        deltas=[rows[t,"dynamic"]["reward"]-rows[t,other]["reward"] for t in TASKS]
        pairs[other]={"wins":sum(d>0 for d in deltas),"ties":deltas.count(0),"losses":sum(d<0 for d in deltas)}
    lines=["# τ² retail three-arm comparison","","Four previously observed retail tasks on Hermes and Mistral; fresh official worlds, fixed Qwen user simulator.","",
           "|Task|Arm|Official|DB|Communication checks met/required|Boundary / request|Skill received|Next action|Single tool success|",
           "|---|---|---:|---:|---|---|---|---|---|"]
    for t in TASKS:
        for a in ARMS:
            r=rows[t,a];m=r["local"]; checks=m["communicate_checks"] or []
            if checks:
                communication=f"{sum(i['met'] for i in checks)}/{len(checks)}"
            else:
                communication="no criteria" if (r.get("breakdown") or {}).get("COMMUNICATE") is not None else "not evaluated"
            action=", ".join(m["action"] or []) or m["local_reason"]
            lines.append(f"|{t}|{a}|{r['reward']:g}|{m['db'] if m['db'] is not None else 'not evaluated'}|{communication}|{m['opportunity']} / {m['request']}|"
                         f"{m['selected'] if m['exposed'] else 'none'}|{action}|{m['tool_success']}|")
    for a in ARMS:
        metrics=[rows[t,a]["local"] for t in TASKS]
        known=[m for m in metrics if m["tool_success"] is not None]
        lines.extend(["",f"{a}: official {total[a]:g}/{len(TASKS)}, opportunities {sum(m['opportunity'] for m in metrics)}, "
                      f"confirmed deliveries {sum(m['exposed'] for m in metrics)}, successful next single tools {sum(m['tool_success'] for m in known)}/{len(known)}."])
    cross={}
    for arm in ARMS:
        cells={(local,global_):0 for local in ("true","false","unknown") for global_ in ("pass","fail")}
        for t in TASKS:
            m=rows[t,arm]
            local=m["local"]["tool_success"]
            cells["unknown" if local is None else str(local).lower(),"pass" if m["reward"]==1 else "fail"]+=1
        cross[arm]={f"{a}_{b}":n for (a,b),n in cells.items()}
    lines.extend(["","Tool execution success means the next single tool returned without an environment error; business correctness is measured separately by the official task score.",
                  "","Each arm's local execution success (true/false/unknown) by global official outcome:","",json.dumps(cross,sort_keys=True)])
    hashes={}
    for t in TASKS:
        native=rows[t,"native"]["local"]["native_system_sha256"]
        hashes[t]={}
        for arm in ("static","dynamic"):
            other=rows[t,arm]["local"]["native_system_sha256"]
            hashes[t][arm]=native==other if native and other else None
    lines.extend(["","Native leading-system match by task and treatment (null = no comparable opportunity):",
                  "",json.dumps(hashes, sort_keys=True)])
    for arm, v in pairs.items():
        lines.extend(["", f"Dynamic vs {arm}: {v['wins']} wins, {v['ties']} ties, {v['losses']} losses."])
    lines+=["","The conditional next-action measure uses actual request/official reply matches. See rescore.json for ineligible, text, ambiguous and parallel batches. The four tasks were already observed during design."]
    save(output/"rescore.json",list(rows.values()))
    temp=output/".report.md"
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(output/"report.md")
    save(output/"finished.json",dict(actual_n=len(rows), total=total, dynamic_vs=pairs, native_system_match=hashes, local_by_official=cross, protocol=plan["protocol"]))


def run(output,ready_dir,plan):
    tau=Path(plan["tau_source"])
    if output.is_relative_to(ROOT) or ROOT.is_relative_to(output):
        raise ValueError("choose a distinct results directory")
    if not Path(sys.executable).samefile(plan["tau_python"]):
        raise ValueError("use the registered tau2 Python")
    no_network=runpy.run_path(str(DRIVER))["loopback_only"]
    sys.addaudithook(no_network)
    services=verify_services(plan,ready_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output/"scheduler.lock").open("a") as lock,tempfile.TemporaryDirectory() as private:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=output/"run.json"
        configs={k:read(v) for k,v in services.items()}
        plan_hash=sha(ROOT/"preregistration.json")
        if manifest.exists() and read(manifest)["preregistration_sha256"]!=plan_hash:
            raise ValueError("different run already owns this output")
        if not manifest.exists():
            if any(p.name!="scheduler.lock" for p in output.iterdir()):
                raise ValueError("new results directory must be empty")
            save(manifest,dict(preregistration_sha256=plan_hash,services=configs))
        os.environ.update(HOME=private,TAU2_DATA_DIR=str(tau/"data"),MPLCONFIGDIR=private,
                          LITELLM_LOCAL_MODEL_COST_MAP="True",LITELLM_TELEMETRY="False")
        os.chdir(private)
        sys.path.insert(0,str(tau/"src"))
        from tau2.run import load_tasks
        tasks={t.id:t for t in load_tasks("retail")}
        rescore=runpy.run_path(str(ROOT/"scripts/tau2-batch.py"))["rescore"]
        rows={}
        for task,arm in plan["schedule"]:
            cell=output/"trials"/("task-"+task)/arm
            if not cell.exists():
                histories=output/"attempts"/("task-"+task)/arm
                histories.mkdir(parents=True,exist_ok=True)
                completed=list(histories.glob("*/trial/simulation.json"))
                if len(completed)>1:
                    raise ValueError("multiple scored attempts for "+str(cell))
                if not completed:
                    attempt=histories/uuid4().hex
                    attempt.mkdir()
                    cmd=[sys.executable,"-B",str(DRIVER),"--arm",arm,"--task",task,"--tau-root",str(tau),
                         "--hermes-python",plan["hermes_python"],"--output",str(attempt/"trial"),"--agent-ready",str(services["mistral"]),
                         "--user-ready",str(services["qwen"])]
                    with (attempt/"log").open("w") as log:
                        proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                    save(attempt/"exit.json",{"returncode":proc.returncode})
                    completed=list(histories.glob("*/trial/simulation.json"))
                if len(completed)!=1 or not (completed[0].parent/"summary.json").is_file():
                    raise RuntimeError("incomplete trial; inspect preserved evidence in "+str(histories))
                folder=completed[0].parent
            else:
                folder=cell
            checked=rescore(folder,tasks[task],configs["mistral"]["model"],configs["qwen"]["model"],plan)
            row=verify_evidence(folder,tasks[task],arm,plan,checked)
            if folder!=cell:
                cell.parent.mkdir(parents=True,exist_ok=True)
                folder.rename(cell)
            row.update(trajectory=str(cell/"simulation.json"),receipt=str(cell/"receipt.json"))
            rows[task,arm]=row
            print(task, arm, row["reward"], flush=True)
        report(output,plan,rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--check",action="store_true")
    group.add_argument("--run",action="store_true")
    group.add_argument("--freeze",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--ready-dir",type=Path)
    for opt in ("baseline-dir","tau-source","hermes-source","tau-python","hermes-python","launcher-file","reference-ready-dir"):
        parser.add_argument("--"+opt,type=Path, help="local freeze dependency")
    args=parser.parse_args()
    if args.freeze:
        deps=[args.baseline_dir,args.tau_source,args.hermes_source,args.tau_python,args.hermes_python,args.launcher_file,args.reference_ready_dir]
        if any(p is None for p in deps):
            parser.error("--freeze requires --baseline-dir, --tau-source, --hermes-source, --tau-python, --hermes-python, --launcher-file and --reference-ready-dir")
        # A virtualenv's executable symlink carries environment identity.
        freeze(args.freeze.resolve(),*(p.absolute() for p in deps))
    else:
        plan=check(ROOT)
        if args.run:
            if not args.output or not args.ready_dir:
                parser.error("--run needs --ready-dir and --output")
            run(args.output.resolve(),args.ready_dir.resolve(),plan)
        else:
            print("Offline check passed: 4 tasks × 3 arms; source, skills and registered dependency hashes match. No model endpoint contacted.")
