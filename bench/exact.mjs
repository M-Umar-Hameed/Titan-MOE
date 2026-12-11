import { createHash } from "node:crypto";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { fetchJson } from "./lib.mjs";

export const PROMPTS = [
  "Write a JavaScript function that returns the nth Fibonacci number.",
  "Explain what a mutex is in two sentences.",
  "List the planets of the solar system in order.",
  "Translate 'good morning, how are you' into French.",
  "What is 17 * 23? Show the steps.",
];

export const promptSetId = (prompts) => createHash("sha256").update(prompts.join("\n")).digest("hex");

export function compareRuns(a, b, n = 50) {
  if (a.promptSet !== b.promptSet) throw new Error("different prompt sets");
  // not in the ticket: a count mismatch would otherwise pass silently
  if (a.outputs.length !== b.outputs.length) throw new Error("different prompt counts");
  const firstDiff = a.outputs.map((x, i) => {
    const y = b.outputs[i];
    for (let j = 0; j < n; j++) {
      if (j >= x.length && j >= y.length) return null;
      if (x[j] !== y[j]) return j;
    }
    return null;
  });
  // an output shorter than n cannot show that its first n tokens match
  const short = a.outputs.map((x, i) => (x.length < n || b.outputs[i].length < n ? i : -1)).filter((i) => i >= 0);
  return { ok: firstDiff.every((d) => d === null) && short.length === 0, firstDiff, short };
}

const OUT_DIR = resolve(import.meta.dirname, "..", "results");

function parseArgs(argv) {
  const a = {};
  for (let i = 0; i < argv.length; i += 2) a[argv[i].replace(/^--/, "")] = argv[i + 1];
  return a;
}

export async function collect(url) {
  const outputs = [];
  const probs = [];
  for (const [i, prompt] of PROMPTS.entries()) {
    const t = await fetchJson(`${url}/apply-template`, { messages: [{ role: "user", content: prompt }] });
    if (typeof t?.prompt !== "string") throw new Error(`prompt ${i}: apply-template returned no prompt`);
    const r = await fetchJson(`${url}/completion`, {
      prompt: t.prompt,
      n_predict: 64,
      temperature: 0,
      cache_prompt: false,
      return_tokens: true,
      n_probs: 2,
    });
    if (!Array.isArray(r.tokens)) throw new Error(`prompt ${i}: response has no tokens array`);
    outputs.push(r.tokens);
    probs.push(Array.isArray(r.completion_probabilities) ? r.completion_probabilities : []);
  }
  return { outputs, probs };
}

async function run(args) {
  if (!args.label) throw new Error("usage: exact.mjs run --label <name> [--url U]");
  const url = (args.url ?? "http://127.0.0.1:8080").replace(/\/$/, "");
  const startedAt = new Date().toISOString();
  const { outputs, probs } = await collect(url);
  const stamp = startedAt.replace(/[-:]/g, "").replace(/\.\d+Z$/, "Z");
  mkdirSync(OUT_DIR, { recursive: true });
  const file = join(OUT_DIR, `exact-${args.label}-${stamp}.json`);
  writeFileSync(file, JSON.stringify({ label: args.label, promptSet: promptSetId(PROMPTS), outputs, probs }, null, 2) + "\n");
  console.log(file);
}

function compare(fileA, fileB) {
  const a = JSON.parse(readFileSync(fileA, "utf8"));
  const b = JSON.parse(readFileSync(fileB, "utf8"));
  const { ok, firstDiff, short } = compareRuns(a, b);
  console.log(`${ok ? "PASS" : "FAIL"} ${JSON.stringify(firstDiff)}` + (short.length ? ` short=${JSON.stringify(short)}` : ""));
  process.exitCode = ok ? 0 : 1;
}

async function main() {
  const [cmd, ...rest] = process.argv.slice(2);
  if (cmd === "run") return run(parseArgs(rest));
  if (cmd === "compare" && rest.length === 2) return compare(rest[0], rest[1]);
  throw new Error("usage: exact.mjs run --label <name> [--url U] | compare <fileA> <fileB>");
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  main().catch((e) => {
    console.error(`error: ${e.message}`);
    process.exit(1);
  });
}
