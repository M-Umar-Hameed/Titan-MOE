// Multi-turn agent workload for --cache-ram: one long worker conversation that grows by a tool result per turn,
// interrupted by short unrelated requests (as Claude Code's side calls do in the replay, docs/phase2-notes.md 2i).
// usage: node bench/agent-turns.mjs --label <name> [--url U] [--rounds N]
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { freemem } from "node:os";
import { fetchJson } from "./lib.mjs";

const a = { url: "http://127.0.0.1:8080", rounds: "3" };
for (let i = 2; i < process.argv.length; i += 2) a[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];
if (!a.label) throw new Error("usage: agent-turns.mjs --label <name>");
const src = (f) => execFileSync("git", ["-C", "G:/Github/tickets", "show", `71bcd15:src/forge/${f}`], { encoding: "utf8" });

let minFree = Infinity;
const timer = setInterval(() => { minFree = Math.min(minFree, freemem() / 2 ** 20); }, 500);

const BIG = ["run-agents.ts", "review-stage.ts", "runs.ts", "run-state.ts", "plan-steps.ts"];
const SMALL = ["gate.ts", "policy.ts", "checks.ts", "sizing.ts", "router.ts", "redact.ts", "verify.ts", "metrics.ts"];
const sys = { role: "system", content: "You are a coding worker. Use the Read tool to look at files, then answer briefly." };
const call = (i, f) => [
  { role: "assistant", content: "", tool_calls: [{ id: `c${i}`, type: "function", function: { name: "Read", arguments: JSON.stringify({ path: `src/forge/${f}` }) } }] },
  { role: "tool", tool_call_id: `c${i}`, content: src(f) },
];
const TOOLS = [{ type: "function", function: { name: "Read", description: "Read a file", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } }];

const rows = [];
async function send(kind, messages) {
  const t0 = Date.now();
  const r = await fetchJson(`${a.url}/v1/chat/completions`, { messages, tools: TOOLS, temperature: 0, max_tokens: 32 });
  const row = { kind, promptN: r.timings.prompt_n, promptMs: Math.round(r.timings.prompt_ms), cacheN: r.timings.cache_n ?? null, wallMs: Date.now() - t0 };
  rows.push(row);
  console.log(JSON.stringify(row));
}

const conv = [sys, { role: "user", content: "Find where a Forge run decides that a step failed review, and summarise it." }];
BIG.forEach((f, i) => conv.push(...call(i, f)));
await send("main-first", conv);
let n = BIG.length;
for (let r = 0; r < Number(a.rounds); r++) {
  conv.push(...call(n++, SMALL[(2 * r) % SMALL.length]));
  await send("main", conv);
  await send("side", [{ role: "user", content: "Summarise this file in one line.\n\n" + src(SMALL[(2 * r + 1) % SMALL.length]) + "\n" + src(BIG[r % BIG.length]).slice(0, 6000) }]);
  conv.push(...call(n++, SMALL[(2 * r + 2) % SMALL.length]));
  await send("main-after-side", conv);
}
clearInterval(timer);
const after = rows.filter((x) => x.kind === "main-after-side");
const sum = { label: a.label, afterSidePromptN: after.reduce((s, x) => s + x.promptN, 0), afterSidePromptMs: after.reduce((s, x) => s + x.promptMs, 0),
  totalWallMs: rows.reduce((s, x) => s + x.wallMs, 0), minFreeRamMiB: Math.round(minFree) };
console.log(JSON.stringify(sum));
writeFileSync(`F:/ai-models/titan-moe/results/agent-${a.label}.json`, JSON.stringify({ ...sum, rows }, null, 1));
