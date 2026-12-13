// Coding-style generation speed: whole-file edits, tool-call JSON edits, new code. Temperature 0.
// usage: node bench/code-gen.mjs --label <name> [--url U] [--max N]
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { writeFileSync } from "node:fs";
import { fetchJson } from "./lib.mjs";

const a = { url: "http://127.0.0.1:8080", max: "1200" };
for (let i = 2; i < process.argv.length; i += 2) a[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];
if (!a.label) throw new Error("usage: code-gen.mjs --label <name>");
const src = (p) => execFileSync("git", ["-C", "G:/Github/tickets", "show", `71bcd15:src/forge/${p}`], { encoding: "utf8" });

const TOOLS = [
  { type: "function", function: { name: "Read", description: "Read a file", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
  { type: "function", function: { name: "Edit", description: "Replace old_string with new_string in a file", parameters: { type: "object", properties: { path: { type: "string" }, old_string: { type: "string" }, new_string: { type: "string" } }, required: ["path", "old_string", "new_string"] } } },
];
const toolTurn = (path, ask) => [
  { role: "user", content: ask },
  { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "Read", arguments: JSON.stringify({ path }) } }] },
  { role: "tool", tool_call_id: "c1", content: src(path.split("/").pop()) },
];

const TASKS = [
  ["file-redact", [{ role: "user", content: "Add a redaction pattern for GitHub personal access tokens (ghp_ followed by 36 letters or digits) to this file. Output the complete updated file in one code block, nothing else.\n\n```ts\n" + src("redact.ts") + "```" }]],
  ["file-verify", [{ role: "user", content: "Add JSDoc comments to every exported function in this file. Output the complete updated file in one code block, nothing else.\n\n```ts\n" + src("verify.ts") + "```" }]],
  ["tool-sizing", toolTurn("src/forge/sizing.ts", "In src/forge/sizing.ts, make every exported function also accept an optional `log?: (msg: string) => void` argument and call it once with a short message. Use the Edit tool, one call per function.")],
  ["tool-router", toolTurn("src/forge/router.ts", "Refactor src/forge/router.ts so the routing table is a const object at the top of the file. Use the Edit tool.")],
  ["new-code", [{ role: "user", content: "Write a TypeScript module that parses durations like '1h30m', '45s', '2d' into milliseconds, with input validation and a vitest test file. Code only." }]],
];

const rows = [];
for (const [name, messages] of TASKS) {
  const tools = name.startsWith("tool-") ? TOOLS : undefined;
  const r = await fetchJson(`${a.url}/v1/chat/completions`, { messages, tools, temperature: 0, max_tokens: Number(a.max), cache_prompt: false });
  const m = r.choices[0].message, t = r.timings;
  const out = (m.reasoning_content ?? "") + "\n" + (m.content ?? "") + "\n" + JSON.stringify(m.tool_calls ?? []);
  const row = { name, promptN: t.prompt_n, promptTps: t.prompt_per_second, genN: t.predicted_n, genTps: t.predicted_per_second,
    draftN: t.draft_n ?? 0, draftAcc: t.draft_n_accepted ?? 0, sha: createHash("sha256").update(out).digest("hex").slice(0, 12), head: out.slice(0, 160) };
  rows.push(row);
  console.log(JSON.stringify(row));
}
const gm = Math.exp(rows.reduce((s, r) => s + Math.log(r.genTps), 0) / rows.length);
console.log(`${a.label} gen geomean ${gm.toFixed(2)} tok/s`);
writeFileSync(`F:/ai-models/titan-moe/results/codegen-${a.label}.json`, JSON.stringify({ label: a.label, geomeanGenTps: gm, rows }, null, 1));
