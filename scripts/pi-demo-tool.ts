// Synthetic tool shared by the native and SaSe runs. Only details.has_next
// belongs in the SaSe state projection. Raw content stays with the host.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "@earendil-works/pi-ai";

export default function demoPage(pi: ExtensionAPI) {
  pi.registerTool({
    name: "sase_page",
    label: "Read synthetic page",
    description: "Read page 1 or 2 from the local synthetic dataset.",
    parameters: Type.Object({page: Type.Integer({minimum: 1, maximum: 2})}),
    async execute(_id, {page}) {
      const has_next = page === 1 && process.env.SASE_DEMO_MORE === "1";
      // 对照实验用各样例独有的行，便于客观判分 / Use fixture-specific rows for objective scoring.
      const seed = process.env.SASE_DEMO_ROW_SEED;
      const row = seed ? `record-${seed}-${page}` : "synthetic-row-private";
      const result = {page, has_next, row, ...(seed ? {next_cursor: has_next ? 2 : null} : {})};
      return {
        content: [{type: "text", text: JSON.stringify(result)}],
        details: {has_next},
      };
    },
  });
}
