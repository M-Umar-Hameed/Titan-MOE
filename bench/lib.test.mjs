import { test } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { modelTime, summarize, checkCold, buildPrompt, fetchJson, toolCallOk } from "./lib.mjs";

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

async function withServer(handler, fn) {
  const server = http.createServer(handler);
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  try {
    return await fn(`http://127.0.0.1:${server.address().port}/x`);
  } finally {
    server.close();
  }
}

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
