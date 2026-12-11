import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { PROMPTS, promptSetId, compareRuns } from "./exact.mjs";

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

test("compareRuns passes identical prefixes", () => {
  const a = { promptSet: "x", outputs: [[1, 2, 3], [4, 5]] };
  assert.deepEqual(compareRuns(a, { promptSet: "x", outputs: [[1, 2, 3, 9], [4, 5]] }, 3), { ok: true, firstDiff: [null, null] });
});

test("compareRuns reports the first difference", () => {
  const r = compareRuns({ promptSet: "x", outputs: [[1, 2, 3]] }, { promptSet: "x", outputs: [[1, 7, 3]] }, 3);
  assert.deepEqual(r, { ok: false, firstDiff: [1] });
});

test("compareRuns refuses different prompt sets", () => {
  assert.throws(() => compareRuns({ promptSet: "x", outputs: [] }, { promptSet: "y", outputs: [] }), /different prompt sets/);
});

test("compareRuns matches equal runs shorter than n", () => {
  const a = { promptSet: "x", outputs: [[4, 5]] };
  assert.deepEqual(compareRuns(a, { promptSet: "x", outputs: [[4, 5]] }), { ok: true, firstDiff: [null] });
});

test("compareRuns flags a length mismatch inside n", () => {
  const r = compareRuns({ promptSet: "x", outputs: [[1, 2]] }, { promptSet: "x", outputs: [[1, 2, 3]] }, 3);
  assert.deepEqual(r, { ok: false, firstDiff: [2] });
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
    const base = write("base.json", "x", [[1, 2, 3]]);
    const same = write("same.json", "x", [[1, 2, 3]]);
    const diff = write("diff.json", "x", [[1, 9, 3]]);
    const other = write("other.json", "y", [[1, 2, 3]]);
    const cli = (a, b) => spawnSync(process.execPath, [exact, "compare", a, b], { encoding: "utf8" });

    const pass = cli(base, same);
    assert.equal(pass.status, 0);
    assert.match(pass.stdout, /PASS/);

    const fail = cli(base, diff);
    assert.equal(fail.status, 1);
    assert.match(fail.stdout, /FAIL/);

    const err = cli(base, other);
    assert.equal(err.status, 1);
    assert.match(err.stderr, /different prompt sets/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
