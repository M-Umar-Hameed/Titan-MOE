import { test } from "node:test";
import assert from "node:assert/strict";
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
