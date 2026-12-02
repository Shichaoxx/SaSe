"""Hermes plugin/entry point for isolated AppWorld sessions."""
import json
import os
from pathlib import Path
import urllib.request


def register(ctx):
    def world_api(args, **kwargs):
        req=urllib.request.Request(os.environ["SASE_WORLD_RPC"], data=json.dumps(args).encode(),
              headers={"Content-Type":"application/json","Authorization":"Bearer "+os.environ["SASE_WORLD_TOKEN"]})
        with urllib.request.urlopen(req,timeout=65) as reply:
            return reply.read().decode()
    ctx.register_tool(name="world_api",toolset="appworld",handler=world_api,schema={
        "name":"world_api","description":os.environ["SASE_WORLD_DESCRIPTION"],
        "parameters":{"type":"object","properties":{"operation":{"type":"string","enum":["list","describe","call"]},
                    "app":{"type":"string"},"api":{"type":"string"},"args":{"type":"object","additionalProperties":True}},
                    "required":["operation"]}})


if __name__=="__main__":
    from hermes_cli.plugins import discover_plugins
    from run_agent import AIAgent
    discover_plugins()
    agent=AIAgent(base_url=os.environ["SASE_WORLD_PROVIDER"],api_key=os.environ["SASE_WORLD_TOKEN"],provider="custom",
          api_mode="chat_completions",model=os.environ["SASE_WORLD_MODEL"],platform="cli",
          session_id="isolated-appworld",enabled_toolsets=["appworld"],max_iterations=int(os.environ["SASE_WORLD_BUDGET"]),
          max_tokens=768,skip_context_files=True,skip_memory=True,skip_background_review=True,
          quiet_mode=True,save_trajectories=False)
    assert [t["function"]["name"] for t in agent.tools]==["world_api"]
    result=agent.run_conversation(Path("prompt.txt").read_text(),task_id="appworld",
                                  system_message=os.environ["SASE_WORLD_SYSTEM"])
    Path("completion.json").write_text(json.dumps({key:bool(result.get(key)) for key in ("completed","failed","interrupted")}))
