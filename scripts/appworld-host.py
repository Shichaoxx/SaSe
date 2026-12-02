"""Run a real Pi or Hermes session in a fresh official AppWorld, then score its state."""
import argparse
from contextlib import ExitStack
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
SYSTEM=("Use the available tool to complete the user's task in AppWorld. Discover APIs and their parameters as needed. "
        "Use supervisor.complete_task with the answer or completion status before you finish. Work only within the simulated world.")
DESCRIPTION=("Inspect or call AppWorld APIs. operation=list lists apps, or APIs when app is supplied. "
             "operation=describe needs app and api. operation=call needs app, api and an args object of named API arguments.")


def line(pipe):
    value=pipe.readline()
    if not value:
        raise RuntimeError("AppWorld worker stopped before replying")
    return json.loads(value)


def trial(args):
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False,mode=0o700)
    info=json.loads(args.service.read_text())
    upstream=urllib.parse.urlsplit(info["endpoint"])
    if upstream.hostname not in ("127.0.0.1","localhost","::1"):
        raise ValueError("expected local inference endpoint")
    upstream_origin=upstream.scheme+"://"+upstream.netloc
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    token=secrets.token_urlsafe(30)
    trace=[]
    lock=threading.RLock()
    model_calls=0
    limit_hit=False
    upstream_failures=0
    tool_failures=0
    completed_by_api=False
    with ExitStack() as stack:
        temp=Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sase-world-host-")))
        log=stack.enter_context((out/"worker.log").open("w"))
        worker=subprocess.Popen([args.world_python,"-u",str(ROOT/"scripts/appworld-worker.py"),
            "--task-id",args.task_id,"--output",str(out/"world"),"--data",str(args.data.resolve())],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        stack.callback(worker.kill)
        world=line(worker.stdout)
        if world.get("type")!="ready" or world.get("task_id")!=args.task_id:
            raise RuntimeError("AppWorld failed to initialize, see worker.log")
        # 仅公开的任务指令和用户身份进入上下文。 / Expose only the task instruction and public supervisor.
        instruction=world["instruction"]
        prompt=(instruction+"\nSimulated date and time: "+str(world.get("datetime",""))
                +"\nYour simulated supervisor: "+json.dumps(world.get("supervisor",{}),ensure_ascii=False))
        (temp/"prompt.txt").write_text(prompt)
        retrieve=None
        if args.arm!="native":
            from sase.appworld_retrieval import AppWorldRetrieval
            retrieve=AppWorldRetrieval(out/"skills.sqlite3",args.task_id,args.arm,instruction)
        def rpc(request):
            with lock:
                worker.stdin.write(json.dumps(request)+"\n");worker.stdin.flush()
                result=line(worker.stdout)
                if result.get("id")!=request["id"]:
                    raise ValueError("unexpected worker reply ID")
                return result
        class Bridge(BaseHTTPRequestHandler):
            def log_message(self,*_):
                pass
            def respond(self,status,payload,kind="application/json"):
                if not isinstance(payload,bytes):
                    payload=json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type",kind)
                self.send_header("Content-Length",str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError,ConnectionResetError):
                    pass
            def do_GET(self):
                if self.path not in ("/v1/models","/props","/health","/models"):
                    return self.respond(404,{})
                try:
                    with opener.open(upstream_origin+self.path,timeout=12) as res:
                        self.respond(res.status,res.read())
                except OSError:
                    self.respond(503,{})
            def do_POST(self):
                nonlocal model_calls,limit_hit,upstream_failures,tool_failures,completed_by_api
                if self.headers.get("Authorization")!="Bearer "+token:
                    return self.respond(403,{})
                size=int(self.headers.get("Content-Length") or 0)
                if not 0<size<=6*1024*1024:
                    return self.respond(400,{})
                try:
                    body=json.loads(self.rfile.read(size))
                except ValueError:
                    return self.respond(400,{})
                if not isinstance(body,dict):
                    return self.respond(400,{})
                if self.path=="/tool":
                    op=body.get("operation")
                    error=("unsupported operation" if op not in ("list","describe","call") else
                           "unknown argument" if set(body)-{"operation","app","api","args"} else None)
                    if error:
                        if args.arm=="catalog_state_change":
                            with lock:
                                retrieve.observe("unknown",None,None,None,source_call=model_calls)
                                trace.append(dict(kind="tool_validation",call=model_calls,ok=False))
                        return self.respond(200,{"ok":False,"error":error})
                    try:
                        with lock:
                            query={k:v for k,v in body.items() if k!="operation"}
                            result=rpc(dict(id=secrets.token_hex(8),tool=op,**query))
                            success=result.get("ok") is True
                            app,api=body.get("app"),body.get("api")
                            if not isinstance(app,str): app=None
                            if not isinstance(api,str): api=None
                            if retrieve: retrieve.observe(op,app,api,success,source_call=model_calls)
                            completed_by_api |= bool(success and op=="call" and (app,api)==("supervisor","complete_task"))
                            trace.append(dict(kind="tool",call=model_calls,operation=op,app=app,api=api,ok=success))
                        self.respond(200,{k:v for k,v in result.items() if k!="id"})
                    except (OSError,ValueError,RuntimeError):
                        tool_failures+=1
                        self.respond(503,{"error":"world worker unavailable"})
                    return
                if self.path!="/v1/chat/completions":
                    return self.respond(404,{})
                with lock:
                    if model_calls>=args.budget:
                        limit_hit=True
                        return self.respond(400,{"error":{"message":"Model call budget exhausted","type":"budget_exhausted"}})
                    hint=retrieve.next_hint(request_call=model_calls+1) if retrieve else None
                    model_calls+=1
                    body.pop("max_completion_tokens",None)
                    body.update(temperature=0,seed=42,max_tokens=768)
                    if hint: body["messages"]=[*body["messages"],dict(role="user",content=hint)]
                    exact=bool(hint and body["messages"][-1]==dict(role="user",content=hint))
                    entry=dict(kind="model",call=model_calls,hint_sha256=hashlib.sha256(hint.encode()).hexdigest() if exact else None)
                    trace.append(entry)
                try:
                    req=urllib.request.Request(info["endpoint"]+"/chat/completions",data=json.dumps(body).encode(),
                                               headers={"Content-Type":"application/json"})
                    with opener.open(req,timeout=200) as resp:
                        data=resp.read()
                        entry["upstream_status"]=resp.status
                        self.respond(resp.status,data,resp.headers.get("Content-Type","application/json"))
                except urllib.error.HTTPError as e:
                    upstream_failures+=1
                    self.respond(e.code,e.read())
                except OSError:
                    upstream_failures+=1
                    self.respond(503,{"error":{"message":"inference unavailable"}})
        server=ThreadingHTTPServer(("127.0.0.1",0),Bridge)
        stack.callback(server.server_close)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        stack.callback(server.shutdown)
        addr=f"http://127.0.0.1:{server.server_port}"
        env=dict(PATH=os.environ["PATH"],PYTHONPATH=str(ROOT),HOME=str(temp),
                 SASE_WORLD_RPC=addr+"/tool",SASE_WORLD_TOKEN=token,SASE_WORLD_PROVIDER=addr+"/v1",
                 SASE_WORLD_MODEL=info["model"],SASE_WORLD_SYSTEM=SYSTEM,SASE_WORLD_DESCRIPTION=DESCRIPTION,
                 SASE_WORLD_BUDGET=str(args.budget))
        if args.host=="pi":
            profile=temp/"pi";profile.mkdir()
            env.update(PI_CODING_AGENT_DIR=str(profile),PI_OFFLINE="1")
            (profile/"models.json").write_text(json.dumps({"providers":{"world":{
                "baseUrl":addr+"/v1","api":"openai-completions","apiKey":token,"models":[{
                 "id":info["model"],"reasoning":False,"contextWindow":65536,"maxTokens":768}]}}}))
            (profile/"settings.json").write_text(json.dumps({"retry":{"enabled":False,"provider":{"maxRetries":0}},
                                                            "compaction":{"enabled":False}}))
            cmd=[str(ROOT/"node_modules/.bin/pi"),"--mode","json","--print","--no-session","--offline","--no-context-files",
                 "--no-extensions","--no-skills","--no-prompt-templates","--no-approve","--model","world/"+info["model"],
                 "--thinking","off","--tools","world_api","--system-prompt",SYSTEM,"-e",str(ROOT/"scripts/appworld-pi.ts"),"--",prompt]
        else:
            profile=temp/"hermes"
            plugin=profile/"plugins"/"appworld";plugin.mkdir(parents=True)
            shutil.copy2(ROOT/"scripts/appworld-hermes.py",plugin/"__init__.py")
            (plugin/"plugin.yaml").write_text("name: appworld\nversion: 1.0.0\n")
            (profile/"config.yaml").write_text(json.dumps({"plugins":{"enabled":["appworld"]},
                "tools":{"tool_search":{"enabled":"off","defer":[]}}}))
            env.update(HERMES_HOME=str(profile),XDG_CONFIG_HOME=str(temp/"config"),XDG_CACHE_HOME=str(temp/"cache"))
            cmd=[args.hermes_python,str(ROOT/"scripts/appworld-hermes.py")]
        pi_stream=temp/"pi-events.jsonl"
        timed_out=False
        try:
            with (temp/"host-stderr.log").open("w") as errors, pi_stream.open("wb") as events:
                child=subprocess.run(cmd,cwd=temp,env=env,stdin=subprocess.DEVNULL,
                                    stdout=events if args.host=="pi" else subprocess.DEVNULL,
                                    stderr=errors,timeout=args.timeout)
            host_exit=child.returncode
        except subprocess.TimeoutExpired:
            timed_out=True;host_exit=None
        # 完整真值只在官方评估器侧使用。 / Grade once, with the model disconnected.
        result=rpc(dict(id="score",tool="finish"))
        worker.stdin.close()
        worker.wait(timeout=90)
        report=dict(task_id=args.task_id,host=args.host,model=info["model"],arm=args.arm,
                    budget=args.budget,model_calls=model_calls,limit_hit=limit_hit,completed_by_api=completed_by_api,
                    host_exit=host_exit,timeout=timed_out,upstream_failures=upstream_failures,tool_failures=tool_failures,
                    result=result,trace=trace)
        if args.host=="pi":
            stop_reason=None
            seen_replies=0
            with pi_stream.open("rb") as events:
                for item in events:
                    try:
                        event=json.loads(item)
                    except (ValueError,UnicodeError):
                        continue
                    message=event.get("message") or {}
                    if event.get("type")=="message_end" and message.get("role")=="assistant" and not event.get("parentToolCallId"):
                        seen_replies+=1
                        reason=message.get("stopReason")
                        stop_reason=reason if reason in {"stop","length","toolUse","error","aborted"} else "unknown"
            report["pi_terminal"]=dict(stop_reason=stop_reason,assistant_replies=seen_replies)
        if retrieve:
            report["retrieval"]=retrieve.report()
        if (temp/"completion.json").is_file():
            report["host_completion"]=json.loads((temp/"completion.json").read_text())
        (out/"result.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({k:v for k,v in report.items() if k not in ("trace","result")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("world-python","hermes-python","task-id"):
        p.add_argument("--"+key,required=True)
    for key in ("data","output","service"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--host",choices=("pi","hermes"),required=True)
    p.add_argument("--arm",choices=("native","catalog_fixed","catalog_static","catalog_dynamic","catalog_state_change"),required=True)
    p.add_argument("--budget",type=int,default=16)
    p.add_argument("--timeout",type=int,default=1500)
    trial(p.parse_args())
