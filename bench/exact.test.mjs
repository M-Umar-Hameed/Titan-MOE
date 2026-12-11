import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import http from "node:http";
import { PROMPTS, promptSetId, compareRuns, collect } from "./exact.mjs";

test("PROMPTS has the 5 plan prompts", () => {
  assert.equal(PROMPTS.length, 5);
  assert.deepEqual(PROMPTS, [
    "Write a JavaScript function that returns the nth Fibonacci number.",
    "Explain what a mutex is in two sentences.",
    "List the planets of the solar system in order.",
    "Translate 'good morning, how are you' into French.",
    "What is 17 * 23? Show the steps.",
  ]);
});

test("promptSetId is sha256 hex", () => {
  assert.match(promptSetId(["a"]), /^[0-9a-f]{64}$/);
});

test("promptSetId is stable", () => {
  assert.equal(promptSetId(["a", "b"]), promptSetId(["a", "b"]));
  assert.notEqual(promptSetId(["a", "b"]), promptSetId(["b", "a"]));
});

const TOKENS50 = Array.from({ length: 50 }, (_, i) => i);

test("compareRuns passes identical prefixes", () => {
  const a = { promptSet: "x", outputs: [[1, 2, 3], [4, 5, 6]] };
  assert.deepEqual(compareRuns(a, { promptSet: "x", outputs: [[1, 2, 3, 9], [4, 5, 6]] }, 3), { ok: true, firstDiff: [null, null], short: [] });
});

test("compareRuns reports the first difference", () => {
  const r = compareRuns({ promptSet: "x", outputs: [[1, 2, 3]] }, { promptSet: "x", outputs: [[1, 7, 3]] }, 3);
  assert.deepEqual(r, { ok: false, firstDiff: [1], short: [] });
});

test("compareRuns refuses different prompt sets", () => {
  assert.throws(() => compareRuns({ promptSet: "x", outputs: [] }, { promptSet: "y", outputs: [] }), /different prompt sets/);
});

test("compareRuns flags equal runs shorter than n", () => {
  const a = { promptSet: "x", outputs: [[4, 5]] };
  assert.deepEqual(compareRuns(a, { promptSet: "x", outputs: [[4, 5]] }), { ok: false, firstDiff: [null], short: [0] });
});

test("compareRuns flags a short b-side output", () => {
  const a = { promptSet: "x", outputs: [[1, 2, 3], [4, 5, 6]] };
  const b = { promptSet: "x", outputs: [[1, 2, 3], [4, 5]] };
  assert.deepEqual(compareRuns(a, b, 3), { ok: false, firstDiff: [null, 2], short: [1] });
});

test("compareRuns flags a length mismatch inside n", () => {
  const r = compareRuns({ promptSet: "x", outputs: [[1, 2]] }, { promptSet: "x", outputs: [[1, 2, 3]] }, 3);
  assert.deepEqual(r, { ok: false, firstDiff: [2], short: [0] });
});

test("compare CLI exit codes", () => {
  const dir = mkdtempSync(join(tmpdir(), "exact-test-"));
  try {
    const exact = join(import.meta.dirname, "exact.mjs");
    const write = (name, promptSet, outputs) => {
      const file = join(dir, name);
      writeFileSync(file, JSON.stringify({ label: name, promptSet, outputs }));
      return file;
    };
    const base = write("base.json", "x", [TOKENS50]);
    const same = write("same.json", "x", [TOKENS50]);
    const diff = write("diff.json", "x", [[0, 9, ...TOKENS50.slice(2)]]);
    const other = write("other.json", "y", [TOKENS50]);
    const shortA = write("short-a.json", "x", [[1, 2, 3]]);
    const shortB = write("short-b.json", "x", [[1, 2, 3]]);
    const cli = (a, b) => spawnSync(process.execPath, [exact, "compare", a, b], { encoding: "utf8" });

    const pass = cli(base, same);
    assert.equal(pass.status, 0);
    assert.match(pass.stdout, /PASS/);

    const fail = cli(base, diff);
    assert.equal(fail.status, 1);
    assert.match(fail.stdout, /FAIL/);

    const short = cli(shortA, shortB);
    assert.equal(short.status, 1);
    assert.match(short.stdout, /FAIL/);
    assert.match(short.stdout, /short=\[0\]/);

    const err = cli(base, other);
    assert.equal(err.status, 1);
    assert.match(err.stderr, /different prompt sets/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

async function withMock(handler, fn) {
  const server = http.createServer(handler);
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  try {
    return await fn(`http://127.0.0.1:${server.address().port}`);
  } finally {
    server.close();
  }
}

// reads the JSON body, answers with reply(path, body), and records every request
function jsonMock(seen, reply) {
  return (req, res) => {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      const body = JSON.parse(raw);
      seen.push({ path: req.url, body });
      res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify(reply(req.url, body)));
    });
  };
}

test("collect templates each prompt and keeps per-prompt probs", async () => {
  const seen = [];
  const reply = (path, body) =>
    path === "/apply-template"
      ? { prompt: `<T>${body.messages[0].content}` }
      : {
          tokens: [1, 2],
          ...(body.prompt === `<T>${PROMPTS[0]}` ? { completion_probabilities: [{ id: 7 }] } : {}),
        };
  await withMock(jsonMock(seen, reply), async (url) => {
    const r = await collect(url);
    assert.equal(r.outputs.length, PROMPTS.length);
    assert.deepEqual(r.probs.length, PROMPTS.length);
    assert.deepEqual(r.probs[0], [{ id: 7 }]);
    assert.deepEqual(r.probs[1], []);
  });
  const tmpl = seen.filter((s) => s.path === "/apply-template");
  assert.deepEqual(tmpl[0].body, { messages: [{ role: "user", content: PROMPTS[0] }] });
  const comp = seen.filter((s) => s.path === "/completion");
  assert.equal(comp[0].body.prompt, `<T>${PROMPTS[0]}`);
  assert.equal(comp[0].body.n_probs, 2);
});

test("collect throws when apply-template returns no prompt", async () => {
  await withMock(jsonMock([], () => ({})), async (url) => {
    await assert.rejects(collect(url), /prompt 0: apply-template returned no prompt/);
  });
});
