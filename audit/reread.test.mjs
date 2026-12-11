import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { parseRecords, classify, tally, formatReport, keptHistogram, formatHistogram } from "./reread.mjs";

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
  assert.deepEqual(r[0], { sim: 0.943, keep: 0.982, promptTokens: 6000, promptMs: 1000, keptTokens: null });
  assert.equal(r[2].sim, null);
});
test("pairs skip incomplete records", () => {
  assert.equal(parseRecords(LOG).at(-1).promptTokens, 7000);
});
test("classify", () => {
  const [a, b, c, d] = parseRecords(LOG);
  assert.deepEqual([a, b, c, d].map(classify), ["append", "diverged", "small", "empty-slot"]);
});
test("tally sums tokens and minutes per category", () => {
  const t = tally(parseRecords(LOG));
  assert.deepEqual(t.diverged, { requests: 1, tokens: 9000, minutes: 2000 / 60000 });
});

test("classify boundaries", () => {
  assert.equal(classify({ sim: 0.1, keep: 0.95, promptTokens: 5000 }), "append");
  assert.equal(classify({ sim: 0.1, keep: 0.9499, promptTokens: 5000 }), "diverged");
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
    { sim: 0.8, keep: 0.96, promptTokens: 5500, promptMs: 1200, keptTokens: null },
  ]);
});

test("parseRecords handles CRLF and real llama-server line prefixes", () => {
  const text = [
    "slot get_availabl: id  0 | task 5 | selected slot by lcs similarity, sim_best = 0.912 (> 0.100 thold), f_keep = 0.975",
    "prompt eval time =   1020.00 ms /  6000 tokens (    0.17 ms per token,  5999.00 tokens per second)",
  ].join("\r\n");
  assert.deepEqual(parseRecords(text), [
    { sim: 0.912, keep: 0.975, promptTokens: 6000, promptMs: 1020, keptTokens: null },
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

test("keptTokens is the kept share of the cached length", () => {
  const text = [
    "slot update: id 0 | stop processing: n_tokens = 10000, truncated = 0",
    "slot x: sim_best = 0.800 (> 0.100 thold), f_keep = 0.500",
    "prompt eval time =   1000.00 ms /  6000 tokens",
  ].join("\n");
  assert.equal(parseRecords(text)[0].keptTokens, 5000);
});
test("keptTokens uses the most recent stop processing line", () => {
  const text = [
    "slot update: id 0 | stop processing: n_tokens = 10000, truncated = 0",
    "slot update: id 0 | stop processing: n_tokens = 2000, truncated = 0",
    "slot x: sim_best = 0.800 (> 0.100 thold), f_keep = 0.500",
    "prompt eval time =   1000.00 ms /  6000 tokens",
  ].join("\n");
  assert.equal(parseRecords(text)[0].keptTokens, 1000);
});
test("keptTokens is null without a stop processing line", () => {
  assert.equal(parseRecords(LOG)[0].keptTokens, null);
});
test("keptTokens rounds to an integer", () => {
  const text = [
    "slot update: id 0 | stop processing: n_tokens = 1000, truncated = 0",
    "slot x: sim_best = 0.800 (> 0.100 thold), f_keep = 0.333",
    "prompt eval time =   1000.00 ms /  6000 tokens",
  ].join("\n");
  assert.equal(parseRecords(text)[0].keptTokens, 333);
});

test("parseRecords ignores llama_perf lines and keeps the pending sim", () => {
  const text = [
    "slot x: sim_best = 0.800 (> 0.100 thold), f_keep = 0.960",
    "llama_perf_context_print: prompt eval time =   1000.00 ms /  9999 tokens",
    "prompt eval time =   1200.00 ms /  5500 tokens",
  ].join("\n");
  assert.deepEqual(parseRecords(text), [
    { sim: 0.8, keep: 0.96, promptTokens: 5500, promptMs: 1200, keptTokens: null },
  ]);
});
test("parseRecords ignores lines that mention draft", () => {
  const text = [
    "draft: prompt eval time =    500.00 ms /   800 tokens",
    "prompt eval time =   1200.00 ms /  5500 tokens",
  ].join("\n");
  const r = parseRecords(text);
  assert.equal(r.length, 1);
  assert.equal(r[0].promptTokens, 5500);
});

test("tally has all four categories when empty", () => {
  assert.deepEqual(tally([]), {
    "empty-slot": { requests: 0, tokens: 0, minutes: 0 },
    append: { requests: 0, tokens: 0, minutes: 0 },
    diverged: { requests: 0, tokens: 0, minutes: 0 },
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
  assert.ok(body[2].startsWith("diverged"));
  assert.ok(body[2].includes("40.4"));
  assert.ok(body[3].startsWith("small"));
  assert.ok(body[4].startsWith("total"));
  assert.ok(body[4].includes("22300"));

  const zero = formatReport("empty.log", tally([]));
  assert.ok(!zero.includes("NaN"));
  assert.ok(zero.includes("0.0"));
});

const rec = (keptTokens, extra = {}) => ({ sim: 0.5, keep: 0.4, promptTokens: 6000, promptMs: 1000, keptTokens, ...extra });

test("keptHistogram buckets diverged records at the boundaries", () => {
  const h = keptHistogram([
    rec(4095),
    rec(4096),
    rec(16383),
    rec(16384),
    rec(null),
  ]);
  assert.deepEqual(h.buckets, {
    "<4096": { requests: 1, tokens: 6000 },
    "4096-16383": { requests: 2, tokens: 12000 },
    ">=16384": { requests: 1, tokens: 6000 },
    unknown: { requests: 1, tokens: 6000 },
  });
});
test("keptHistogram excludes non-diverged records and counts all prompt tokens", () => {
  const h = keptHistogram([
    rec(4095),
    rec(20000, { keep: 0.99, sim: 0.9, promptTokens: 7000 }),
    rec(null, { sim: null, keep: null, promptTokens: 100 }),
  ]);
  assert.deepEqual(h.buckets["<4096"], { requests: 1, tokens: 6000 });
  assert.equal(h.buckets[">=16384"].requests, 0);
  assert.equal(h.totalTokens, 13100);
});

test("formatHistogram lists buckets in order with shares", () => {
  const h = keptHistogram([rec(4095), rec(5000), rec(16384), rec(null)]);
  const lines = formatHistogram(h).split("\n");
  assert.equal(lines[0], "diverged by kept tokens");
  assert.ok(lines[1].startsWith("<4096"));
  assert.ok(lines[2].startsWith("4096-16383"));
  assert.ok(lines[3].startsWith(">=16384"));
  assert.ok(lines[4].startsWith("unknown"));
  assert.ok(lines[2].includes("25.0%"));
});
test("formatHistogram has no NaN on empty input", () => {
  const out = formatHistogram(keptHistogram([]));
  assert.ok(!out.includes("NaN"));
  assert.ok(out.includes("0.0%"));
});

test("CLI prints the kept-token histogram after the table", () => {
  const dir = mkdtempSync(join(tmpdir(), "reread-test-"));
  try {
    const log = join(dir, "sample.log");
    writeFileSync(log, [
      "slot update: id 0 | stop processing: n_tokens = 10000, truncated = 0",
      "slot x: sim_best = 0.500 (> 0.100 thold), f_keep = 0.500",
      "prompt eval time =   2000.00 ms /  9000 tokens",
    ].join("\n"));
    const r = spawnSync(process.execPath, [join(import.meta.dirname, "reread.mjs"), log], { encoding: "utf8" });
    assert.equal(r.status, 0);
    const out = r.stdout;
    const tableEnd = out.indexOf("total");
    const hist = out.indexOf("diverged by kept tokens");
    assert.ok(tableEnd > 0 && hist > tableEnd);
    assert.match(out.slice(hist), /4096-16383\s+1 reqs/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
