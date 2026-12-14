import { test } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { modelTime, modelTimes, summarize, checkCold, buildPrompt, fetchJson, toolCallOk } from "./lib.mjs";

test("modelTime matches the 9B reference", () => {
  assert.ok(Math.abs(modelTime(4.6, 157, 15.25) - 0.0949) < 0.001);
});
test("summarize uses actual token counts", () => {
  const s = summarize({ prompt_n: 1000, prompt_ms: 5000, predicted_n: 120, predicted_ms: 8000 });
  assert.deepEqual(s, { promptTokens: 1000, promptTps: 200, genTokens: 120, genTps: 15 });
});
test("checkCold flags cached prompts", () => {
  assert.equal(checkCold(32000, 32768), true);
  assert.equal(checkCold(900, 32768), false);
});
test("buildPrompt stays within 2 percent under the target", async () => {
  const count = async (s) => Math.ceil(s.length / 4);
  const p = await buildPrompt("x".repeat(400000), 16384, count, "run-1");
  const n = await count(p);
  assert.ok(n <= 16384 && n >= 16384 * 0.98);
  assert.ok(p.startsWith("run-1\n"));
});
test("fetchJson throws on non-200", async () => {
  await assert.rejects(fetchJson("http://127.0.0.1:9/none"), /127\.0\.0\.1:9/);
});
test("toolCallOk", () => {
  const ok = { choices: [{ message: { tool_calls: [{ function: { name: "Read", arguments: "{\"path\":\"a\"}" } }] } }] };
  assert.equal(toolCallOk(ok), true);
  assert.equal(toolCallOk({ choices: [{ message: { content: "hi" } }] }), false);
});

const cold32k = (promptTps, genTps) => ({ size: 32768, promptTps, genTps, cold: true });
const warm = (promptTps, genTps, valid = true) => ({ promptTps, genTps, valid });

test("modelTimes computes each field from its own run", () => {
  const r = modelTimes([cold32k(100, 20)], { t700: warm(200, 10), t3600: warm(400, 5) });
  assert.deepEqual(r.cold32k, { r46: modelTime(4.6, 100, 20), r93: modelTime(9.3, 100, 20) });
  assert.deepEqual(r.warm700, { r46: modelTime(4.6, 200, 10), r93: modelTime(9.3, 200, 10) });
  assert.deepEqual(r.warm3600, { r46: modelTime(4.6, 400, 5), r93: modelTime(9.3, 400, 5) });
});
test("modelTimes gives null for an invalid warm entry", () => {
  const r = modelTimes([], { t700: warm(200, 10, false) });
  assert.deepEqual(r.warm700, { r46: null, r93: null });
  assert.deepEqual(r.warm3600, { r46: null, r93: null });
});
test("modelTimes gives null for a non-cold 32768 entry", () => {
  const r = modelTimes([{ ...cold32k(100, 20), cold: false }], {});
  assert.deepEqual(r.cold32k, { r46: null, r93: null });
});
test("modelTimes worst is the per-R max of the non-null values", () => {
  const r = modelTimes([cold32k(100, 20)], { t700: warm(1000, 10) });
  const vals = (k) => [r.cold32k[k], r.warm700[k]];
  assert.equal(r.worst.r46, Math.max(...vals("r46")));
  assert.equal(r.worst.r93, Math.max(...vals("r93")));
  assert.equal(r.warm3600.r46, null);
});
test("modelTimes worst is null when everything is null", () => {
  assert.deepEqual(modelTimes([], {}).worst, { r46: null, r93: null });
});

async function withServer(handler, fn) {
  const server = http.createServer(handler);
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  try {
    return await fn(`http://127.0.0.1:${server.address().port}/x`);
  } finally {
    server.close();
  }
}

test("fetchJson non-200 error carries the first 200 body chars", async () => {
  await withServer((req, res) => res.writeHead(500).end("boom"), async (url) => {
    await assert.rejects(fetchJson(url), (e) => e.message === `${url} -> HTTP 500: boom`);
  });
});
test("fetchJson non-200 error body is cut at 200 chars", async () => {
  const body = "y".repeat(500);
  await withServer((req, res) => res.writeHead(500).end(body), async (url) => {
    await assert.rejects(fetchJson(url), (e) => e.message === `${url} -> HTTP 500: ${"y".repeat(200)}`);
  });
});
test("fetchJson non-200 error with empty body has no suffix", async () => {
  await withServer((req, res) => res.writeHead(404).end(), async (url) => {
    await assert.rejects(fetchJson(url), (e) => e.message === `${url} -> HTTP 404`);
  });
});

test("fetchJson waits for a slow response", async () => {
  await withServer((req, res) => setTimeout(() => res.end('{"ok":true}'), 1500), async (url) => {
    assert.deepEqual(await fetchJson(url, { a: 1 }), { ok: true });
  });
});
test("fetchJson rejects a non-JSON 200 body with the URL", async () => {
  await withServer((req, res) => res.end("not json"), async (url) => {
    await assert.rejects(fetchJson(url), (e) => e.message.includes(url));
  });
});
