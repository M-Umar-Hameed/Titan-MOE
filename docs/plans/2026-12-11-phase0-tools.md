# Phase 0 measuring tools: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the three Phase 0 tools from the design: the end-to-end speed benchmark (0.3, with the tool-call check from section 5), the exactness check (0.5) and the prompt re-read audit (0.6).

**Architecture:** Plain Node scripts in `bench\` and `audit\` that talk to a running llama-server over HTTP. They start no servers and change no settings. Pure functions (math, parsing, comparison) live in small modules with `node:test` unit tests. The thin CLI wrappers are checked once against a live server in the controller's verification step.

**Tech Stack:** Node 24 (built-in `fetch`, `node:test`, `node:assert/strict`, `node:child_process`), llama-server HTTP API (`/tokenize`, `/completion`, `/v1/chat/completions`), `nvidia-smi`. No npm dependencies.

**Spec:** `F:\ai-models\titan-moe\DESIGN.md` (sections 4, 5, 9 steps 0.3, 0.5, 0.6)

## Global Constraints

- No npm dependencies; Node 24 standard library only. No `package.json` needed; files use the `.mjs` extension.
- Server URL default `http://127.0.0.1:8080`, overridable with `--url`.
- Results go to `F:\ai-models\titan-moe\results\` (git-ignored), one JSON file per run, named `<label>-<UTC timestamp without colons>.json`.
- R values: 4.6 and 9.3. Model time per generated token = `R / promptTokPerSec + 1 / genTokPerSec`. 9B reference: 0.094 s at R = 4.6, 0.127 s at R = 9.3.
- Cold prompt sizes: 4096, 16384, 32768, 49152 tokens, each followed by 400 generated tokens at temperature 0. Warm turns on the 32K prompt: 700 and 3600 new tokens.
- Exactness: first 50 generated tokens identical on 5 fixed prompts at temperature 0.
- Re-read audit thresholds: a request "re-reads" when its new prompt tokens are 5000 or more.
- Plain ASCII in all files and output. Comments only where logic needs them.
- Commit after each task in the `F:\ai-models\titan-moe` repository. Never push.

## Review Focus

- Server unreachable or returns non-200: the tool exits with a one-line error naming the URL and status, writes no result file. (Task 1 test `fetchJson throws on non-200`.)
- A cold prompt served partly from cache (prompt_n far below the target): the run must be marked invalid, not reported as fast. (Task 1 test `checkCold flags cached prompts`.)
- Generation stopping early (EOS before 400 tokens): speeds are still computed from actual counts, and the short count is recorded. (Task 1 test `summarize uses actual token counts`.)
- Exactness files from different prompt sets compared by mistake: comparison must refuse, not report a match. (Task 2 test `compareRuns refuses different prompt sets`.)
- llama-server log lines in mixed order or truncated at the end of the file: the audit skips incomplete records instead of mis-pairing them. (Task 3 test `pairs skip incomplete records`.)

---

### Task 1: Speed benchmark with tool-call check

**Files:**
- Create: `bench/lib.mjs`
- Create: `bench/bench-speed.mjs`
- Test: `bench/lib.test.mjs`

**Interfaces:**
- Produces (in `bench/lib.mjs`):
  - `modelTime(r: number, promptTps: number, genTps: number): number`
  - `summarize(timings: {prompt_n, prompt_ms, predicted_n, predicted_ms}): {promptTokens, promptTps, genTokens, genTps}` (tok/s = n / (ms / 1000))
  - `checkCold(promptTokens: number, target: number): boolean` (true when promptTokens >= 0.95 * target)
  - `buildPrompt(text: string, targetTokens: number, countTokens: (s: string) => Promise<number>, uniqueLine: string): Promise<string>` returns `uniqueLine + "\n" + text` cut so its token count is within 2 percent of targetTokens, never above it. Cut by binary search on character length.
  - `fetchJson(url: string, body?: object): Promise<object>` POST when body is given, GET otherwise; throws `Error("<url> -> HTTP <status>")` on non-200.
  - `toolCallOk(response: object): boolean` true when `choices[0].message.tool_calls[0].function.name` is a non-empty string and its `arguments` parses as JSON.
- Used later by Task 2: `fetchJson`.

- [ ] **Step 1: Write the failing tests in `bench/lib.test.mjs`**

```js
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
```

For `fetchJson throws on non-200`, a connection refused also counts: the error message must contain the URL either way.

- [ ] **Step 2: Run `node --test bench/` and confirm the tests fail** (module not found).

- [ ] **Step 3: Implement `bench/lib.mjs`** with the signatures above.

- [ ] **Step 4: Run `node --test bench/` and confirm all pass.**

- [ ] **Step 5: Implement `bench/bench-speed.mjs`** (CLI, no unit test):
  - Args: `--label <name>` (required), `--url`, `--sizes 4096,16384,32768,49152` (default), `--gen 400`.
  - Source text: the concatenation of all `*.ts` files under `G:\Github\tickets\src\forge`, sorted by path, read once.
  - Token counting: `POST /tokenize {content}` -> `tokens.length`.
  - For each size: build the prompt with `uniqueLine = "bench " + label + " " + size + " " + Date.now()`, then `POST /completion {prompt, n_predict: gen, temperature: 0, cache_prompt: false}`. Record `summarize(timings)` plus `cold: checkCold(...)`.
  - Warm turns: send the 32768 prompt with `cache_prompt: true` and `n_predict: 1`, then the same prompt followed by 700 more source tokens, then by 3600 more, each with `cache_prompt: true, n_predict: gen`. Record `summarize` for both.
  - Tool call: `POST /v1/chat/completions` with `temperature: 0`, one user message "Read the file src/index.ts", and one tool `{type: "function", function: {name: "Read", description: "Read a file", parameters: {type: "object", properties: {path: {type: "string"}}, required: ["path"]}}}`. Record `toolCallOk(response)`.
  - Sampling: every 1000 ms run `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` and `os.freemem()`; record the peak VRAM MiB and the minimum free RAM MiB.
  - Output JSON: `{label, url, startedAt, cold: [...per size], warm: {t700, t3600}, toolCall, peakVramMiB, minFreeRamMiB, modelTime: {r46, r93}}` where modelTime uses the 32768 cold prompt speed and its generation speed. Print a 6-line text summary.
  - Exit code 1 and no file when any request fails.

- [ ] **Step 6: Commit** `bench/lib.mjs bench/lib.test.mjs bench/bench-speed.mjs` with message "Add the Phase 0 speed benchmark".

### Task 2: Exactness check

**Files:**
- Create: `bench/exact.mjs` (pure functions and CLI in one file; the CLI runs only when the file is the entry point)
- Test: `bench/exact.test.mjs`

**Interfaces:**
- Consumes: `fetchJson` from `bench/lib.mjs`.
- Produces:
  - `PROMPTS: string[]` exactly 5 prompts: "Write a JavaScript function that returns the nth Fibonacci number.", "Explain what a mutex is in two sentences.", "List the planets of the solar system in order.", "Translate 'good morning, how are you' into French.", "What is 17 * 23? Show the steps."
  - `promptSetId(prompts: string[]): string` sha256 hex of `prompts.join("\n")`.
  - `compareRuns(a: {promptSet, outputs: number[][]}, b: same, n = 50): {ok: boolean, firstDiff: Array<number | null>}` firstDiff[i] is the first differing token index for prompt i, or null when the first n tokens match. Throws `Error("different prompt sets")` when promptSet differs.

- [ ] **Step 1: Write the failing tests**

```js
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
test("promptSetId is stable", () => {
  assert.equal(promptSetId(["a", "b"]), promptSetId(["a", "b"]));
  assert.notEqual(promptSetId(["a", "b"]), promptSetId(["b", "a"]));
});
```

A run shorter than n tokens on both sides with equal tokens counts as a match up to its length.

- [ ] **Step 2: Run `node --test bench/` and confirm the new tests fail.**

- [ ] **Step 3: Implement the functions**, then the CLI:
  - `node bench/exact.mjs run --label <name> [--url]`: for each prompt, `POST /completion {prompt, n_predict: 64, temperature: 0, cache_prompt: false, return_tokens: true}`; store `tokens` from the response. Write `{label, promptSet, outputs}` to `results/exact-<label>-<timestamp>.json`.
  - `node bench/exact.mjs compare <fileA> <fileB>`: print `PASS` or `FAIL` plus firstDiff, exit 0 on PASS and 1 on FAIL.

- [ ] **Step 4: Run `node --test bench/` and confirm all pass.**

- [ ] **Step 5: Commit** "Add the exactness check".

### Task 3: Prompt re-read audit

**Files:**
- Create: `audit/reread.mjs` (pure functions and CLI in one file)
- Test: `audit/reread.test.mjs`

**Interfaces:**
- Produces:
  - `parseRecords(logText: string): Array<{sim: number | null, keep: number | null, promptTokens: number, promptMs: number}>` Each `prompt eval time = X ms / N tokens` line closes one record. The nearest preceding `sim_best = S ... f_keep = K` line since the previous record gives sim and keep; none gives null. A `sim_best` line not followed by a `prompt eval time` line before the end of the text is dropped.
  - `classify(rec): "empty-slot" | "append" | "rewrite" | "small"` In order: promptTokens < 5000 -> "small"; sim === null -> "empty-slot" (slot held nothing or another conversation); keep >= 0.95 -> "append" (cached prompt kept, large new content added); else "rewrite" (part of the cached prompt was discarded, so earlier messages changed).
  - `tally(records): Record<category, {requests, tokens, minutes}>`

- [ ] **Step 1: Write the failing tests**

```js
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
```

- [ ] **Step 2: Run `node --test audit/` and confirm the tests fail.**

- [ ] **Step 3: Implement**, then the CLI `node audit/reread.mjs <log>...`: for each log print one table row per category with requests, share of all prompt tokens in percent, and minutes. Read logs as `latin1`.

- [ ] **Step 4: Run `node --test audit/` and confirm all pass.**

- [ ] **Step 5: Controller check (not the implementer):** run the CLI on `F:\ai-models\llama-oxcoder-9b.log` and `F:\ai-models\llama-omnicoder-2-9b.log`. The total of all categories must equal the request and token totals already measured (OxCoder 1,732 requests and 2,369,596 tokens, OmniCoder-2 527 and 1,331,362).

- [ ] **Step 6: Commit** "Add the prompt re-read audit".

## After the tasks (controller, not part of the implementer tasks)

- Live check of Tasks 1 and 2 against the 9B server that is running for the bakeoff is not allowed (it would distort the replay). Run them for the first time at the Phase 0 smoke test, when the GPU is free.
- Steps 0.2, 0.4, 0.7 are operations, not code, and are run by the controller with these tools.
