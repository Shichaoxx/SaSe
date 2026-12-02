import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { CoreClient } from "./client.mjs";

test("a late IPC reply cannot satisfy a later decision", async () => {
  const directory = await mkdtemp(join(tmpdir(), "sase-ipc-"));
  const script = join(directory, "fake-core");
  await writeFile(script, `#!/usr/bin/env python3
import sys,json,os
pending = None
def reply(request):
    print(json.dumps({"id":request["id"],"ok":True,
        "result":{"call":request["call"],"pid":os.getpid()}}),flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request["call"] == "hold":
        pending = request
    else:
        if pending:
            reply(pending)
            pending = None
        reply(request)
`, { mode: 0o700 });
  const client = new CoreClient({ db: join(directory, "db"), python: script, timeoutMs: 2500 });
  try {
    const warm = await client.request({ call: "warm" });
    client.timeoutMs = 120;
    await assert.rejects(client.request({ call: "hold" }), /deadline/);
    const next = await client.request({ call: "next" });
    assert.deepEqual(next, { call: "next", pid: warm.pid });
  } finally {
    await client.close();
    await rm(directory, { recursive: true, force: true });
  }
});

test("an unavailable interpreter cannot hang an IPC request or shutdown", async () => {
  const client = new CoreClient({ db: ":memory:", python: "/unavailable/sase-python" });
  await assert.rejects(client.request({ op: "inspect" }), /unavailable/);
  await client.close();
  await assert.rejects(client.request({ op: "inspect" }), /unavailable/);
});

test("shutdown drains evidence after a decision has already timed out", async t => {
  const directory = await mkdtemp(join(tmpdir(), "sase-ipc-drain-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const db = join(directory, "ledger.sqlite3");
  const slowCore = join(directory, "slow-core");
  await writeFile(slowCore, `#!/usr/bin/env python3
import os, sys, time
time.sleep(0.45)
python = os.environ.get("SASE_PYTHON") or sys.executable
os.execlp(python, python, *sys.argv[1:])
`, { mode: 0o700 });
  const scope = { workspace: "drain", session: "s", run: "r", branch: "b" };
  const client = new CoreClient({ db, python: slowCore, timeoutMs: 60 });
  try {
    await Promise.all([
      { op: "event", event_id: "goal", seq: 0, kind: "goal", value: "first" },
      { op: "event", event_id: "page", seq: 1, kind: "page", value: true, tool_call_id: "p1" },
      { op: "decide", call_id: "c1", episode_id: "c1", as_of_seq: 1, tool_call_id: "p1",
        capabilities: { observeTools: true, observeModelRequests: true, injectContext: true,
          confirmExposure: true, nativeSkillEvolution: false } },
    ].map(request => assert.rejects(client.request({ ...scope, ...request }), /deadline/)));
  } finally {
    await client.close();
  }
  const reader = new CoreClient({ db, timeoutMs: 3000 });
  try {
    const { decisions } = await reader.request({ op: "inspect", workspace: scope.workspace });
    assert.equal(decisions.length, 1);
    assert.equal(decisions[0].reason, "first_page_only");
    assert.deepEqual(decisions[0].state.event_ids, ["goal", "page"]);
    assert.deepEqual(decisions[0].receipts, []);
  } finally {
    await reader.close();
  }
});
