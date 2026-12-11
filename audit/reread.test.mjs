import { test } from "node:test";
import assert from "node:assert/strict";
import { parseRecords, classify, tally, formatReport } from "./reread.mjs";

const LOG = [
  "slot x: sim_best = 0.943 (> 0.100 thold), f_keep = 0.982",
  "prompt eval time =   1000.00 ms /  6000 tokens",
  "slot x: sim_best = 0.500 (> 0.100 thold), f_keep = 0.400",
  "prompt eval time =   2000.00 ms /  9000 tokens",
  "prompt eval time =    100.00 ms /   300 tokens",
  "prompt eval time =   3000.00 ms /  7000 tokens",
  "slot x: sim_best = 0.900 (> 0.100 thold), f_keep = 0.990",
].join("\n");

test("parseRecords pairs similarity with the next timing line", () => {
  const r = parseRecords(LOG);
  assert.equal(r.length, 4);
  assert.deepEqual(r[0], { sim: 0.943, keep: 0.982, promptTokens: 6000, promptMs: 1000 });
  assert.equal(r[2].sim, null);
});
test("pairs skip incomplete records", () => {
  assert.equal(parseRecords(LOG).at(-1).promptTokens, 7000);
});
test("classify", () => {
  const [a, b, c, d] = parseRecords(LOG);
  assert.deepEqual([a, b, c, d].map(classify), ["append", "rewrite", "small", "empty-slot"]);
});
test("tally sums tokens and minutes per category", () => {
  const t = tally(parseRecords(LOG));
  assert.deepEqual(t.rewrite, { requests: 1, tokens: 9000, minutes: 2000 / 60000 });
});

test("classify boundaries", () => {
  assert.equal(classify({ sim: 0.1, keep: 0.95, promptTokens: 5000 }), "append");
  assert.equal(classify({ sim: 0.1, keep: 0.9499, promptTokens: 5000 }), "rewrite");
  assert.equal(classify({ sim: null, keep: null, promptTokens: 4999 }), "small");
  assert.equal(classify({ sim: null, keep: null, promptTokens: 5000 }), "empty-slot");
});

test("parseRecords takes the nearest sim line", () => {
  const text = [
    "slot x: sim_best = 0.200 (> 0.100 thold), f_keep = 0.300",
    "slot x: sim_best = 0.800 (> 0.100 thold), f_keep = 0.960",
    "prompt eval time =   1200.00 ms /  5500 tokens",
  ].join("\n");
  assert.deepEqual(parseRecords(text), [
    { sim: 0.8, keep: 0.96, promptTokens: 5500, promptMs: 1200 },
  ]);
});

test("parseRecords handles CRLF and real llama-server line prefixes", () => {
  const text = [
    "slot get_availabl: id  0 | task 5 | selected slot by lcs similarity, sim_best = 0.912 (> 0.100 thold), f_keep = 0.975",
    "prompt eval time =   1020.00 ms /  6000 tokens (    0.17 ms per token,  5999.00 tokens per second)",
  ].join("\r\n");
  assert.deepEqual(parseRecords(text), [
    { sim: 0.912, keep: 0.975, promptTokens: 6000, promptMs: 1020 },
  ]);
});

test("parseRecords ignores eval time lines", () => {
  const text = [
    "        eval time =    500.00 ms /    20 tokens",
    "prompt eval time =   1000.00 ms /  6000 tokens",
  ].join("\n");
  const r = parseRecords(text);
  assert.equal(r.length, 1);
  assert.equal(r[0].promptTokens, 6000);
});

test("tally has all four categories when empty", () => {
  assert.deepEqual(tally([]), {
    "empty-slot": { requests: 0, tokens: 0, minutes: 0 },
    append: { requests: 0, tokens: 0, minutes: 0 },
    rewrite: { requests: 0, tokens: 0, minutes: 0 },
    small: { requests: 0, tokens: 0, minutes: 0 },
  });
});

test("formatReport formats categories in order, total line, and shares", () => {
  const report = formatReport("sample.log", tally(parseRecords(LOG)));
  const lines = report.split("\n");
  assert.ok(lines[0].includes("sample.log"));
  const body = lines.slice(1);
  assert.ok(body[0].startsWith("empty-slot"));
  assert.ok(body[1].startsWith("append"));
  assert.ok(body[2].startsWith("rewrite"));
  assert.ok(body[2].includes("40.4"));
  assert.ok(body[3].startsWith("small"));
  assert.ok(body[4].startsWith("total"));
  assert.ok(body[4].includes("22300"));

  const zero = formatReport("empty.log", tally([]));
  assert.ok(!zero.includes("NaN"));
  assert.ok(zero.includes("0.0"));
});
