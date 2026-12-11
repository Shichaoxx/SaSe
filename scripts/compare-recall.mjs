import assert from "node:assert/strict";
import {execFile, execFileSync} from "node:child_process";
import {createHash} from "node:crypto";
import {existsSync} from "node:fs";
import {appendFile, mkdir, mkdtemp, readFile, rename, rm, writeFile} from "node:fs/promises";
import http from "node:http";
import {tmpdir} from "node:os";
import path from "node:path";
import {Readable} from "node:stream";
import {pipeline} from "node:stream/promises";
import {promisify} from "node:util";
import {fileURLToPath} from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const pi = path.join(root, "node_modules/.bin/pi");
const skillPath = path.join(root, "examples/paginate/SKILL.md");
const python = process.env.SASE_PYTHON || "python3";
const execute = promisify(execFile);
const model = process.env.SASE_COMPARE_MODEL;
assert.ok(process.argv[2] && model, "Pass a fresh output directory and set SASE_COMPARE_MODEL");
const provider = new URL(process.env.SASE_COMPARE_PROVIDER || "http://127.0.0.1:18080/v1/chat/completions");
assert.ok(provider.protocol === "http:" && ["127.0.0.1", "[::1]"].includes(provider.hostname),
  "The model provider must be on loopback");
const output = path.resolve(process.argv[2]);
const skill = (await readFile(skillPath, "utf8")).split(/^---\s*$/m)[2].trim();
const modelCalls = 5;
const maxTokens = 256;
const arms = ["disabled", "fixed", "recall"];
const scenarios = [
  {name: "all-more", goal: "all", more: true},
  {name: "all-done", goal: "all", more: false},
  {name: "first-more", goal: "first", more: true},
];

function text(message) {
  return typeof message.content === "string" ? message.content :
    (message.content || []).filter(part => part.type === "text").map(part => part.text).join("\n");
}

function toolPages(messages, role) {
  return messages.filter(message => message.role === role).map(message => {
    try {
      const {page} = JSON.parse(text(message));
      return Number.isInteger(page) ? page : null;
    } catch {
      return null;
    }
  });
}

function approve(workspace) {
  const scope = ["--db", ledger, "--workspace", workspace];
  const core = args => execFileSync(python, ["-m", "sase", ...args, ...scope], {cwd: root, encoding: "utf8"});
  const {skill_version} = JSON.parse(core(["import", skillPath]));
  core(["approve", skill_version]);
  return skill_version;
}

async function trial(scenario, sample, arm) {
  const fixture = `${scenario.name}-${sample}`;
  const workspace = `${fixture}-${arm}`;
  const cwd = await mkdtemp(path.join(tmpdir(), "sase-compare-"));
  const trace = path.join(cwd, "session.jsonl");
  const requests = [];
  const errors = [];
  const server = http.createServer(async (request, response) => {
    try {
      assert.equal(request.url, "/v1/chat/completions");
      let input = "";
      for await (const chunk of request) input += chunk;
      const body = JSON.parse(input);
      const pages = toolPages(body.messages, "tool");
      // 固定组与召回组都在工具反馈后的上下文末尾提示 / Both interventions append the hint after tool feedback.
      if (arm === "fixed" && body.messages.at(-1)?.role === "tool") {
        body.messages.push({role: "user", content: `[SaSe fixed ${skillVersion}]\n${skill}`});
      }
      const exposures = body.messages.filter(message => text(message).includes(skill)).length;
      requests.push({pages, exposures});
      if (requests.length > modelCalls) {
        response.writeHead(429, {"Content-Type": "application/json"});
        response.end(JSON.stringify({error: {message: "Trial exceeded the model-call budget"}}));
        return;
      }
      body.temperature = 0;
      body.top_p = 1;
      body.seed = 0;
      body.max_tokens = maxTokens;
      delete body.max_completion_tokens;
      const upstream = await fetch(provider, {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body), redirect: "error", signal: AbortSignal.timeout(60000)});
      if (!upstream.ok) errors.push(`provider HTTP ${upstream.status}`);
      response.writeHead(upstream.status, {"Content-Type": upstream.headers.get("content-type") || "application/json"});
      await pipeline(Readable.fromWeb(upstream.body), response);
    } catch (error) {
      errors.push(error.message);
      if (!response.headersSent) response.writeHead(502, {"Content-Type": "application/json"});
      response.end(JSON.stringify({error: {message: "Local comparison request failed"}}));
    }
  });
  let skillVersion;
  try {
    skillVersion = arm === "disabled" ? null : approve(workspace);
    await new Promise((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", resolve);
    });
    await writeFile(path.join(cwd, "models.json"), JSON.stringify({providers: {local: {
      baseUrl: `http://127.0.0.1:${server.address().port}/v1`, apiKey: "fixture",
      api: "openai-completions", models: [{id: model, maxTokens}],
    }}}));
    await writeFile(path.join(cwd, "settings.json"), JSON.stringify({
      retry: {enabled: false, provider: {maxRetries: 0}},
    }));
    const args = ["--print", "--offline", "--no-extensions", "--no-approve", "--no-skills", "--no-context-files",
      "--no-prompt-templates", "--session", trace, "--model", `local/${model}`, "--tools", "sase_page",
      "-e", path.join(root, "scripts/pi-demo-tool.ts")];
    if (arm === "recall") args.push("-e", path.join(root, "plugins/pi/index.ts"));
    const request = scenario.goal === "all" ? "Retrieve all records." : "Retrieve records from page one only.";
    args.push(`${request} Start with page one. Return only a JSON object with a rows array of the retrieved row IDs.`);
    const env = {PATH: process.env.PATH, PI_CODING_AGENT_DIR: cwd, PI_OFFLINE: "1", SASE_DB: ledger,
      SASE_WORKSPACE: workspace, SASE_GOAL: scenario.goal, SASE_DEMO_MORE: scenario.more ? "1" : "0",
      SASE_DEMO_ROW_SEED: fixture, SASE_PYTHON: python, SASE_TIMEOUT_MS: "200"};
    const started = performance.now();
    try {
      const child = execute(pi, args, {cwd, env, timeout: 90000, maxBuffer: 1 << 20});
      child.child.stdin.end();
      await child;
    } catch (error) {
      errors.push(`Pi ${error.code ?? error.signal ?? error.message}`);
    }
    const latencyMs = Math.round(performance.now() - started);
    // 用实际工具结果和最后一条回答判分 / Score executed tool results and the final reply.
    const traceLines = await readFile(trace, "utf8").catch(error => {
      if (error.code !== "ENOENT") throw error;
      return "";
    });
    const messages = traceLines.trim().split("\n").filter(Boolean).map(line => JSON.parse(line).message).filter(Boolean);
    const pages = toolPages(messages, "toolResult");
    const final = messages.findLast(message => message.role === "assistant");
    const answer = final ? text(final).trim().replace(/^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$/g, "") : "";
    let rows;
    try { rows = JSON.parse(answer).rows; } catch { rows = null; }
    const expectedPages = scenario.goal === "all" && scenario.more ? [1, 2] : [1];
    const expectedRows = expectedPages.map(page => `record-${fixture}-${page}`);
    const correct = JSON.stringify(pages) === JSON.stringify(expectedPages) &&
      JSON.stringify(rows) === JSON.stringify(expectedRows) && requests.length <= modelCalls && errors.length === 0;
    return {fixture, arm, correct, pages, expectedPages, rows: rows ?? null, answer, requests, errors, skillVersion,
      unexpectedToolCalls: pages.length - new Set(pages.filter(page => expectedPages.includes(page))).size,
      irrelevantHints: requests.filter(request => !(scenario.goal === "all" && scenario.more &&
        request.pages.length === 1 && request.pages[0] === 1)).reduce((sum, request) => sum + request.exposures, 0),
      extraModelCalls: Math.max(0, requests.length - (expectedPages.length + 1)),
      latencyMs};
  } finally {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    await rm(cwd, {recursive: true, force: true});
  }
}

await mkdir(output);
const inputs = ["scripts/compare-recall.mjs", "scripts/pi-demo-tool.ts", "examples/paginate/SKILL.md", "package-lock.json"];
const inputHashes = Object.fromEntries(await Promise.all(inputs.map(async file =>
  [file, createHash("sha256").update(await readFile(path.join(root, file))).digest("hex")])));
await writeFile(path.join(output, "config.json"), JSON.stringify({model,
  modelRevision: process.env.SASE_COMPARE_MODEL_REVISION || null, provider: provider.href, arms, scenarios,
  samplesPerScenario: 5, temperature: 0, seed: 0, maxTokens, modelCalls, inputHashes, runtimeLedger: tmpdir(),
  commit: execFileSync("git", ["rev-parse", "HEAD"], {cwd: root, encoding: "utf8"}).trim()}, null, 2) + "\n");
// 热账本用本地临时盘，结束时归档一致快照 / Keep the live ledger local and archive a consistent snapshot.
const ledgerDir = await mkdtemp(path.join(tmpdir(), "sase-comparison-ledger-"));
const ledger = path.join(ledgerDir, "evidence.sqlite3");
const results = [];
try {
  for (const scenario of scenarios) {
    for (let sample = 1; sample <= 5; sample++) {
      for (let index = 0; index < arms.length; index++) {
        const result = await trial(scenario, sample, arms[(index + sample - 1) % arms.length]);
        results.push(result);
        await appendFile(path.join(output, "cases.jsonl"), JSON.stringify(result) + "\n");
        console.log(`${result.fixture} ${result.arm} ${result.correct ? "pass" : "fail"} ${result.latencyMs}ms`);
        if (results.length === 1 && (result.errors.length || !result.requests.some(request => request.pages.includes(1)))) {
          throw new Error("Pi did not complete the initial tool call and send its result back to the provider");
        }
      }
    }
  }
} finally {
  if (existsSync(ledger)) {
    const archivedLedger = path.join(output, "evidence.sqlite3");
    try {
      execFileSync(python, ["-c", `
import sqlite3
import sys
from contextlib import closing

with closing(sqlite3.connect(sys.argv[1])) as source, closing(sqlite3.connect(sys.argv[2])) as copy:
    source.backup(copy)
    assert copy.execute('PRAGMA quick_check').fetchone() == ('ok',)
`, ledger, archivedLedger + ".part"]);
      await rename(archivedLedger + ".part", archivedLedger);
    } catch (error) {
      console.error(`Live evidence preserved at ${ledger}`);
      throw error;
    }
  }
  await rm(ledgerDir, {recursive: true, force: true});
}
const summaries = Object.fromEntries(arms.map(arm => {
  const group = results.filter(result => result.arm === arm);
  const latencies = group.map(result => result.latencyMs).sort((a, b) => a - b);
  return [arm, {trials: group.length, completed: group.filter(result => result.correct).length,
    unexpectedToolCalls: group.reduce((sum, result) => sum + result.unexpectedToolCalls, 0),
    irrelevantHints: group.reduce((sum, result) => sum + result.irrelevantHints, 0),
    extraModelCalls: group.reduce((sum, result) => sum + result.extraModelCalls, 0),
    p95LatencyMs: latencies[Math.ceil(0.95 * latencies.length) - 1]}];
}));
await writeFile(path.join(output, "summary.json"), JSON.stringify(summaries, null, 2) + "\n");
