import { test } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { createHash } from "node:crypto";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readCorpus, pageFileMiB, runBench, summaryLines } from "./bench-speed.mjs";
import { modelTimes } from "./lib.mjs";

// mock llama-server: failCompletion = 1-based index of a /completion call that returns 500
function mockServer({ failCompletion = 0 } = {}) {
  let cached = "";
  let completions = 0;
  return http.createServer(async (req, res) => {
    let raw = "";
    for await (const c of req) raw += c;
    const body = JSON.parse(raw);
    const send = (code, obj) => {
      res.writeHead(code, { "content-type": "application/json" });
      res.end(typeof obj === "string" ? obj : JSON.stringify(obj));
    };
    if (req.url === "/tokenize") {
      return send(200, { tokens: Array.from({ length: Math.ceil(body.content.length / 4) }, (_, i) => i) });
    }
    if (req.url === "/completion") {
      completions += 1;
      if (completions === failCompletion) return send(500, "boom");
      // prefix cache: only the part after the last cached prompt is processed
      const prompt = body.prompt;
      const promptN = body.cache_prompt && prompt.startsWith(cached)
        ? Math.ceil((prompt.length - cached.length) / 4)
        : Math.ceil(prompt.length / 4);
      if (body.cache_prompt) cached = prompt;
      return send(200, {
        tokens: [],
        timings: {
          prompt_n: promptN,
          prompt_ms: promptN * 2 + 1,
          predicted_n: body.n_predict,
          predicted_ms: body.n_predict * 10 + 1,
        },
      });
    }
    if (req.url === "/v1/chat/completions") {
      return send(200, { choices: [{ message: { tool_calls: [{ function: { name: "Read", arguments: "{\"path\":\"src/index.ts\"}" } }] } }] });
    }
    send(404, "");
  });
}

async function withMock(opts, fn) {
  const server = mockServer(opts);
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  try {
    return await fn(`http://127.0.0.1:${server.address().port}`);
  } finally {
    server.close();
  }
}

const STUB_CORPUS = { repo: "G:/Github/tickets", commit: "71bcd15", sha256: "stub" };
const stubDeps = (pageFile = () => 100) => ({
  readCorpus: () => ({ text: "x".repeat(400000), corpus: STUB_CORPUS }),
  pageFile,
  startSampler: () => () => ({ peakVramMiB: null, minFreeRamMiB: 0 }),
});

test("readCorpus lists and sorts .ts files at the pinned commit", () => {
  const calls = [];
  const files = { "src/forge/b.ts": "B", "src/forge/a.ts": "A" };
  const exec = (file, args) => {
    calls.push([file, args]);
    if (args[2] === "ls-tree") return "src/forge/b.ts\nsrc/forge/notes.md\nsrc/forge/a.ts\n";
    return files[args.at(-1).split(":")[1]];
  };
  const r = readCorpus(exec);
  assert.deepEqual(calls, [
    ["git", ["-C", "G:/Github/tickets", "ls-tree", "--name-only", "71bcd15", "src/forge/"]],
    ["git", ["-C", "G:/Github/tickets", "show", "71bcd15:src/forge/a.ts"]],
    ["git", ["-C", "G:/Github/tickets", "show", "71bcd15:src/forge/b.ts"]],
  ]);
  assert.equal(r.text, "A\nB");
  assert.deepEqual(r.corpus, {
    repo: "G:/Github/tickets",
    commit: "71bcd15",
    sha256: createHash("sha256").update("A\nB").digest("hex"),
  });
});

test("pageFileMiB parses the powershell output", () => {
  assert.equal(pageFileMiB(() => "1234\r\n"), 1234);
});
test("pageFileMiB is null when the command throws", () => {
  assert.equal(pageFileMiB(() => { throw new Error("no powershell"); }), null);
});
test("pageFileMiB is null for non-numeric or empty output", () => {
  assert.equal(pageFileMiB(() => "n/a\n"), null);
  assert.equal(pageFileMiB(() => "\n"), null);
});

test("runBench writes modelTime, corpus and page file", async () => {
  const outDir = mkdtempSync(join(tmpdir(), "bench-test-"));
  try {
    await withMock({}, async (url) => {
      let pages = 0;
      const { file, run } = await runBench(
        { label: "t", url, sizes: [32768], gen: 8, outDir },
        stubDeps(() => (pages++ === 0 ? 100 : 120)),
      );
      const saved = JSON.parse(readFileSync(file, "utf8"));
      assert.deepEqual(Object.keys(saved.modelTime).sort(), ["cold32k", "warm3600", "warm700", "worst"]);
      assert.equal(typeof saved.modelTime.cold32k.r46, "number");
      assert.equal(typeof saved.modelTime.warm3600.r93, "number");
      assert.deepEqual(saved.corpus, STUB_CORPUS);
      assert.deepEqual(saved.pageFileMiB, { start: 100, end: 120 });
      assert.equal(saved.toolCall, true);
      assert.equal(run.error, undefined);
      const lines = summaryLines(saved, file);
      assert.equal(lines.filter((l) => l.startsWith("model time/token ")).length, 4);
      assert.ok(lines.includes(`page file MiB: start 100, end 120`));
    });
  } finally {
    rmSync(outDir, { recursive: true, force: true });
  }
});

test("runBench keeps partial results with error after a failed request", async () => {
  const outDir = mkdtempSync(join(tmpdir(), "bench-test-"));
  try {
    await withMock({ failCompletion: 2 }, async (url) => {
      const { file, run } = await runBench({ label: "p", url, sizes: [1000, 2000], gen: 8, outDir }, stubDeps());
      assert.match(run.error, /HTTP 500/);
      const saved = JSON.parse(readFileSync(file, "utf8"));
      assert.equal(saved.cold.length, 1);
      assert.match(saved.error, /HTTP 500/);
      assert.equal(saved.toolCall, null);
      assert.equal(summaryLines(saved, file).at(-1), `error: ${saved.error}`);
    });
  } finally {
    rmSync(outDir, { recursive: true, force: true });
  }
});

test("runBench writes no file and rethrows when nothing was gathered", async () => {
  const outDir = mkdtempSync(join(tmpdir(), "bench-test-"));
  try {
    await withMock({ failCompletion: 1 }, async (url) => {
      await assert.rejects(runBench({ label: "n", url, sizes: [1000], gen: 8, outDir }, stubDeps()), /HTTP 500/);
      assert.equal(readdirSync(outDir).length, 0);
    });
  } finally {
    rmSync(outDir, { recursive: true, force: true });
  }
});

test("summaryLines tolerates missing warm turns and a null tool call", () => {
  const run = {
    label: "s", url: "u", cold: [], warm: {}, toolCall: null, minFreeRamMiB: 0,
    pageFileMiB: { start: null, end: null }, modelTime: modelTimes([], {}), error: "boom",
  };
  const lines = summaryLines(run, "f.json");
  assert.ok(lines.includes("tool call ok: n/a; invalid (cached) cold sizes: none"));
  assert.ok(lines.includes("model time/token worst: R4.6 n/a, R9.3 n/a"));
  assert.ok(lines.includes("warm: +700 n/a, +3600 n/a"));
  assert.equal(lines.at(-1), "error: boom");
});
