// Expert-use profile for the warm MoE cache (LLAMA_MOE_CACHE_PROFILE).
// record: Forge-style requests (not the code-gen ones) against a server started with LLAMA_MOE_CACHE_TRACE=<trace>
// convert: the trace to "layer expert count" lines
// usage: node patches/rejected/moe-profile.mjs record [url] | convert <trace> <profile>
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { fetchJson } from "../../bench/lib.mjs";

const [cmd, ...args] = process.argv.slice(2);
const src = (f) => execFileSync("git", ["-C", "G:/Github/tickets", "show", `71bcd15:src/forge/${f}`], { encoding: "utf8" });
const TOOLS = [
  { type: "function", function: { name: "Read", description: "Read a file", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
  { type: "function", function: { name: "Edit", description: "Replace old_string with new_string in a file", parameters: { type: "object", properties: { path: { type: "string" }, old_string: { type: "string" }, new_string: { type: "string" } }, required: ["path", "old_string", "new_string"] } } },
];
const toolTurn = (f, ask) => [
  { role: "user", content: ask },
  { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "Read", arguments: JSON.stringify({ path: `src/forge/${f}` }) } }] },
  { role: "tool", tool_call_id: "c1", content: src(f) },
];

if (cmd === "record") {
  const url = args[0] ?? "http://127.0.0.1:8080";
  const tasks = [
    [{ role: "user", content: "Add input validation that throws a clear error for empty strings to every exported function in this file. Output the complete updated file in one code block.\n\n```ts\n" + src("policy.ts") + "```" }],
    toolTurn("gate.ts", "In src/forge/gate.ts, rename every local variable called `res` to `result`. Use the Edit tool."),
    toolTurn("checks.ts", "Find a bug or an unhandled edge case in src/forge/checks.ts and fix it with the Edit tool."),
    [{ role: "user", content: "Write vitest tests for this module, covering every exported function.\n\n```ts\n" + src("sentinel.ts") + "```" }],
    [{ role: "user", content: "Write a TypeScript function that retries an async call with exponential backoff and jitter, plus a vitest test file. Code only." }],
  ];
  for (const messages of tasks) {
    const r = await fetchJson(`${url}/v1/chat/completions`, { messages, tools: TOOLS, temperature: 0, max_tokens: 1200, cache_prompt: false });
    console.log(r.timings.prompt_n, r.timings.predicted_n);
  }
} else if (cmd === "convert") {
  // trace format: see write_trace_header in src/llama-moe-cache.cpp
  const b = readFileSync(args[0]);
  if (b.toString("latin1", 0, 4) !== "MCT1") throw new Error("not a MoE cache trace");
  let o = 4;
  const u32 = () => { const v = b.readUInt32LE(o); o += 4; return v; };
  u32(); u32();
  const nGroup = u32();
  for (let g = 0; g < nGroup; g++) {
    u32(); u32();
    const nLayer = u32();
    o += 4 * nLayer + 8 * 2 + 8 * 3;
    const nTensor = u32();
    o += 8 * nTensor;
  }
  const counts = new Map();
  while (o + 12 <= b.length && o + 12 + 4 * b.readInt32LE(o + 8) <= b.length) { // a killed server leaves a partial last record
    const il = b.readInt32LE(o), n = b.readInt32LE(o + 8);
    for (let i = 0; i < n; i++) {
      const k = `${il} ${b.readInt32LE(o + 12 + 4 * i)}`;
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    o += 12 + 4 * n;
  }
  writeFileSync(args[1], [...counts].map(([k, v]) => `${k} ${v}\n`).join(""));
  console.log(`${counts.size} experts`);
} else throw new Error("usage: moe-profile.mjs record [url] | convert <trace> <profile>");
