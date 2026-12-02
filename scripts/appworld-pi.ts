// 官方世界仅接受结构化工具。 / Expose only structured AppWorld operations.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "@earendil-works/pi-ai";

export default function appworld(pi: ExtensionAPI) {
  pi.on("before_agent_start", () => ({systemPrompt: process.env.SASE_WORLD_SYSTEM!}));
  pi.registerTool({
    name: "world_api", label: "AppWorld", description: process.env.SASE_WORLD_DESCRIPTION!,
    parameters: Type.Object({
      operation: Type.Union([Type.Literal("list"), Type.Literal("describe"), Type.Literal("call")]),
      app: Type.Optional(Type.String()), api: Type.Optional(Type.String()),
      args: Type.Optional(Type.Object({}, {additionalProperties: true})),
    }),
    async execute(_id, args) {
      const response = await fetch(process.env.SASE_WORLD_RPC!, {
        method: "POST", headers: {"Content-Type": "application/json", Authorization: "Bearer "+process.env.SASE_WORLD_TOKEN},
        body: JSON.stringify(args),
      });
      if (!response.ok) throw new Error("AppWorld RPC unavailable");
      return {content: [{type: "text", text: await response.text()}], details: {}};
    },
  });
}
