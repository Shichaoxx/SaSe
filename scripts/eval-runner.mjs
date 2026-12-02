// One fresh Pi task per invocation. The parent owns ordering, scoring and reports.
import {spawn, execFileSync} from "node:child_process";
import {createHash} from "node:crypto";
import {analyzeAnswer} from "./answer-diagnostics.mjs";
import {soleFirstPageRequest} from "../plugins/pi/first-page.mjs";
import {mkdir, mkdtemp, rm, writeFile} from "node:fs/promises";
import http from "node:http";
import {tmpdir} from "node:os";
import path from "node:path";
import {createInterface} from "node:readline";
import {fileURLToPath} from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const pi = path.join(root, "node_modules/.bin/pi");
const python = process.env.SASE_PYTHON || "python3";
const systemPrompt = "Use the supplied tool to answer the user's data request. Follow the requested scope and output format.";
const catalogArms = ["catalog_fixed", "catalog_static", "catalog_dynamic"];
const catalogSkills = ["paginate-continue", "paginate-stop"];
const measuredActions = ["next_page", "stop", "other_tools"];

function core(args) {
  return JSON.parse(execFileSync(python, ["-m", "sase", ...args], {
    cwd: root, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"],
  }));
}

function fixtureMessages(messages) {
  const tools = messages.filter(m => m.role === "tool");
  return tools.map(m => JSON.parse(typeof m.content === "string" ? m.content : m.content.map(b => b.text).join("")));
}

async function startFixture(goal) {
  const server = http.createServer(async (req, res) => {
    try {
      let body = "";
      for await (const chunk of req) body += chunk;
      const {messages} = JSON.parse(body);
      if (messages[0]?.role !== "system" || messages[0].content !== systemPrompt) {
        throw new Error("fixture system prompt mismatch");
      }
      const records = fixtureMessages(messages);
      const next = records.length ? (goal === "all" ? records.at(-1).next_cursor : null) : 1;
      const response = next ? {
        role: "assistant", tool_calls: [{index: 0, id: "tool-" + next, type: "function",
          function: {name: "sase_page", arguments: JSON.stringify({page: next})}}],
      } : {role: "assistant", content: JSON.stringify({ids: records.flatMap(r => r.ids)})};
      res.writeHead(200, {"content-type": "text/event-stream"});
      for (const [delta, reason] of [[response, null], [{}, next ? "tool_calls" : "stop"]]) {
        const chunk = {id: "fixture", object: "chat.completion.chunk", created: 1, model: "fixture",
          choices: [{index: 0, delta, finish_reason: reason}]};
        res.write("data: " + JSON.stringify(chunk) + "\n\n");
      }
      res.end("data: [DONE]\n\n");
    } catch {
      res.writeHead(400).end();
    }
  });
  await new Promise((resolve, reject) => { server.once("error", reject); server.listen(0, "127.0.0.1", resolve); });
  return server;
}

function inputValid(config) {
  const task = config?.case;
  return ["native", "fixed", "gated", ...catalogArms].includes(config?.arm) &&
    typeof config.workspace === "string" && config.workspace.length > 0 &&
    typeof config.db === "string" && typeof task?.task_id === "string" &&
    Array.isArray(task.pages) && task.pages.length > 0 &&
    task.pages.every(p => Array.isArray(p) && p.every(id => typeof id === "string")) &&
    typeof task.prompt === "string" && ["all", "first"].includes(task.goal) &&
    Number.isSafeInteger(config.contextWindow) && config.contextWindow > 0 &&
    Number.isSafeInteger(config.maxTokens) && config.maxTokens > 0 && config.maxTokens <= config.contextWindow &&
    Number.isSafeInteger(config.maxModelCalls) && config.maxModelCalls > 0 &&
    Number.isSafeInteger(config.timeoutMs) && config.timeoutMs > 0;
}

function providerError(message) {
  const status = String(message.errorMessage || "").match(/\b(400|401|402|403|404|408|413|422|429|500|502|503|504)\b/);
  return status ? "provider_http_" + status[1] : "provider_error";
}

function nextAction(message) {
  if (message.stopReason === "length") return "output_limit";
  if (message.stopReason === "aborted") return "cancelled";
  if (message.stopReason === "error") return "provider_error";
  if (!Array.isArray(message.content)) return "unknown";
  const calls = message.content.filter(part => part.type === "toolCall");
  if (!calls.length) return message.stopReason === "stop" ? "stop" : "unknown";
  if (message.stopReason !== "toolUse" && message.stopReason !== "stop") return "unknown";
  if (calls.length === 1 && calls[0].name === "sase_page" && calls[0].arguments?.page === 2) return "next_page";
  return "other_tools";
}

async function collect(args, env, cwd, config, observation) {
  const child = spawn(pi, args, {env, cwd, stdio: ["ignore", "pipe", "ignore"]});
  let timeout = false;
  const timer = setTimeout(() => { timeout = true; child.kill("SIGKILL"); }, config.timeoutMs);
  const exit = new Promise(resolve => {
    child.once("error", () => resolve(1));
    child.once("close", resolve);
  });
  const usage = {input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0};
  const requestedPages = new Map();
  const repliesAfterFirstPage = new Map();
  const precedingTools = [];
  let initialPageId = null, initialWindowIntact = true;
  let completeUsage = true, exhausted = false, final, error;
  try {
    // Process the native event stream in memory. The harness only retains
    // structured measurements and IDs, including failed/invalid tool attempts.
    for await (const line of createInterface({input: child.stdout})) {
      let event;
      try { event = JSON.parse(line); } catch { initialWindowIntact = false; continue; }
      if (event.type === "tool_execution_end") {
        // Pi emits a terminal error for every call cancelled by the budget,
        // including parallel siblings. No page was read in those events.
        if (exhausted && event.isError) continue;
        const requested = requestedPages.get(event.toolCallId);
        const page = event.result?.details?.page;
        if (!event.parentToolCallId) {
          const hasNext = event.result?.details?.has_next;
          const firstPage = event.toolName === "sase_page" && !event.isError && requested === 1 &&
            page === 1 && typeof hasNext === "boolean" && typeof event.toolCallId === "string";
          precedingTools.push(firstPage ? {id: createHash("sha256").update(event.toolCallId).digest("hex"), hasNext} : null);
        }
        // Preserve out-of-range attempts and distinguish them from completed reads.
        const attemptedOutside = Number.isSafeInteger(requested) &&
          (requested < 1 || requested > config.case.pages.length);
        observation.tool_pages.push(!event.isError && event.toolName === "sase_page" && Number.isSafeInteger(page)
          ? page : attemptedOutside ? requested : null);
        requestedPages.delete(event.toolCallId);
      }
      const msg = event.message;
      if (event.type !== "message_end" || msg?.role !== "assistant" || event.parentToolCallId) continue;
      if (exhausted && (msg.stopReason === "aborted" || msg.stopReason === "error") &&
          !msg.usage?.totalTokens) continue; // Abort bookkeeping without a completed request.
      // 仅将单个成功首页后的下一条回复与该工具结果关联。 / Link only the immediate reply after one successful first-page result.
      if (precedingTools.length === 1 && precedingTools[0]) {
        const action = nextAction(msg);
        repliesAfterFirstPage.set(observation.model_calls, {...precedingTools[0], action});
        if (initialWindowIntact && observation.model_calls === 1 && initialPageId === precedingTools[0].id &&
            measuredActions.includes(action)) observation.first_page_next_action = action;
      }
      if (observation.model_calls === 0) {
        const id = soleFirstPageRequest(msg);
        if (id !== null) initialPageId = createHash("sha256").update(id).digest("hex");
      }
      precedingTools.length = 0;
      observation.model_calls++;
      if (observation.model_calls > config.maxModelCalls) error = "model_call_budget_violation";
      if (msg.stopReason === "error" || msg.stopReason === "aborted") error = providerError(msg);
      for (const part of msg.content || []) {
        if (part.type !== "toolCall") continue;
        const page = part.arguments?.page;
        if (part.name === "sase_page") requestedPages.set(part.id, page);
      }
      if (!msg.usage || !(msg.usage.totalTokens > 0)) completeUsage = false;
      else for (const field of Object.keys(usage)) usage[field] += msg.usage[field] ?? 0;
      if (observation.model_calls === config.maxModelCalls && !error &&
          msg.content?.some(part => part.type === "toolCall")) exhausted = true;
      final = msg;
    }
    const code = await exit;
    observation.error = timeout ? "timeout" : error || (!final || (code !== 0 && !exhausted) ? "runtime_error" : null);
    if (!observation.error) {
      observation.budget_exhausted = exhausted;
      observation.termination_reason = exhausted ? "model_call_budget"
        : final.stopReason === "length" ? "output_limit" : "completed";
      if (!exhausted && !final.content.some(part => part.type === "toolCall")) {
        Object.assign(observation, analyzeAnswer(final, config.case));
      }
    }
    if (!observation.error && completeUsage && final) {
      observation.total_tokens = usage.totalTokens;
      observation.usage = usage;
    }
  } finally {
    clearTimeout(timer);
  }
  return repliesAfterFirstPage;
}

export async function runTrial(config) {
  config = {maxModelCalls: 6, contextWindow: 8192, maxTokens: 768, ...config};
  if (!inputValid(config)) throw new Error("invalid trial configuration");
  const task = config.case;
  const result = {task_id: task.task_id, arm: config.arm, final_ids: null, tool_pages: [],
    first_page_next_action: "unknown", answer_diagnostics: null, budget_exhausted: null, termination_reason: null,
    total_tokens: null, usage: null, model_calls: 0, trace_ref: null, decisions: [], error: null};
  const cwd = await mkdtemp(path.join(tmpdir(), "sase-trial-"));
  let server;
  try {
    const agent = path.join(cwd, "agent");
    await mkdir(agent, {mode: 0o700});
    const model = config.fixture ? "fixture" : config.model;
    if (typeof model !== "string" || !model) throw new Error();
    if (config.fixture) server = await startFixture(task.goal);
    const url = new URL(server ? "http://127.0.0.1:" + server.address().port + "/v1" : config.baseUrl);
    const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
    if (url.username || url.password || url.search || url.hash ||
        !(url.protocol === "https:" || (loopback && url.protocol === "http:"))) throw new Error();
    const secret = !config.fixture && config.keyEnv ? process.env[config.keyEnv] : undefined;
    if (!loopback && !secret) throw new Error();
    const db = path.resolve(config.db);
    const scope = ["--db", db, "--workspace", config.workspace];
    if (catalogArms.includes(config.arm)) {
      const versions = [];
      for (const name of catalogSkills) {
        const frozen = config.catalogSkills?.[name];
        if (config.catalogSkills !== undefined && (!frozen?.path || !frozen.skill_version)) {
          result.error = "invalid_catalog_snapshot";
          return result;
        }
        const {skill_version} = core(["import", frozen?.path ?? path.join(root, "examples/catalog", name, "SKILL.md"), ...scope]);
        if (!skill_version.startsWith(name + "@") || (frozen && skill_version !== frozen.skill_version)) {
          result.error = "skill_version_mismatch";
          return result;
        }
        versions.push(skill_version);
      }
      for (const version of versions) core(["approve", version, ...scope]);
      result.trace_ref = config.workspace;
    } else if (config.arm !== "native") {
      const {skill_version} = core(["import", config.skillPath ?? path.join(root, "examples/paginate/SKILL.md"), ...scope]);
      if (config.expectedSkillVersion && skill_version !== config.expectedSkillVersion) {
        result.error = "skill_version_mismatch";
        return result;
      }
      core(["approve", skill_version, ...scope]);
      result.trace_ref = config.workspace;
    }
    await writeFile(path.join(agent, "models.json"), JSON.stringify({providers: {eval: {
      baseUrl: url.href.replace(/\/$/, ""), api: "openai-completions", apiKey: "$SASE_TRIAL_CREDENTIAL",
      models: [{id: model, reasoning: false, contextWindow: config.contextWindow,
        maxTokens: config.maxTokens, samplingParams: {temperature: 0}}],
    }}}));
    await writeFile(path.join(agent, "settings.json"), JSON.stringify({
      retry: {enabled: false, provider: {maxRetries: 0}}, compaction: {enabled: false},
    }));
    const args = ["--mode", "json", "--print", "--no-session", "--offline", "--no-context-files",
      "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-approve", "--model", "eval/" + model,
      "--thinking", "off", "--system-prompt", systemPrompt, "--tools", "sase_page",
      "-e", path.join(root, "scripts/eval-page.ts")];
    if (config.arm !== "native") args.push("-e", path.join(root, "plugins/pi/index.ts"));
    args.push("--", task.prompt);
    const env = {PATH: process.env.PATH, PYTHONPATH: root, PI_CODING_AGENT_DIR: agent, PI_OFFLINE: "1",
      SASE_TRIAL_CREDENTIAL: secret || "local-evaluation", SASE_EVAL_SYSTEM_PROMPT: systemPrompt,
      SASE_EVAL_PAGES: JSON.stringify(task.pages), SASE_EVAL_MAX_MODEL_CALLS: String(config.maxModelCalls),
      SASE_DB: db, SASE_WORKSPACE: config.workspace, SASE_GOAL: task.goal, SASE_PYTHON: python};
    if (config.arm !== "native") {
      env.SASE_EVAL_POLICY = config.arm;
      if (config.injectionPlacement !== undefined) {
        if (!["user", "system"].includes(config.injectionPlacement)) throw new Error("Invalid injection placement");
        env.SASE_INJECTION_PLACEMENT = config.injectionPlacement;
      }
      if (config.coreTimeoutMs !== undefined) {
        if (!Number.isSafeInteger(config.coreTimeoutMs) || config.coreTimeoutMs < 1 || config.coreTimeoutMs > 60000) {
          throw new Error("Invalid evaluation IPC timeout");
        }
        env.SASE_TIMEOUT_MS = String(config.coreTimeoutMs);
      }
    }
    const replies = await collect(args, env, cwd, config, result);
    if (config.arm !== "native") {
      result.decisions = core(["inspect", ...scope]).decisions.map(d => {
        const reply = replies.get(d.state.as_of_seq);
        const next = reply && reply.id === d.state.tool_call_id && reply.hasNext === d.state.has_next
          ? reply.action : "unknown";
        return {
          decision_id: d.decision_id, assignment: d.assignment, exposure_status: d.exposure_status,
          reason: d.reason, policy_version: d.policy_version, skill_version: d.skill_version,
          ...(d.state.catalog_candidates ? {catalog_candidates: d.state.catalog_candidates,
            selected_skill: d.state.selected_skill, eligibility: d.eligibility} : {}),
          receipt_locations: d.receipts.map(r => r.location), goal: d.state.goal, has_next: d.state.has_next,
          ...(d.eligibility ? {next_action: next} : {}),
        };
      });
    }
  } catch { result.error ??= "setup_error"; }
  finally {
    if (server) {
      server.closeAllConnections();
      await new Promise(resolve => server.close(resolve));
    }
    await rm(cwd, {recursive: true, force: true});
  }
  return result;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    let input = "";
    for await (const chunk of process.stdin) input += chunk;
    console.log(JSON.stringify(await runTrial(JSON.parse(input))));
  } catch {
    console.error("Invalid evaluation trial input.");
    process.exitCode = 2;
  }
}
