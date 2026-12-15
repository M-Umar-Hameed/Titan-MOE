// usage: node probe.mjs <bin> <model> <prompt index> <token index> -- <server args>   top-5 probs at one position, first 50 tokens
import { spawn } from "node:child_process";
import { openSync } from "node:fs";
import { join } from "node:path";
import { fetchJson } from "../../bench/lib.mjs";
import { PROMPTS } from "./prompts.mjs";
const [bin, model, pi, ti, , ...args] = process.argv.slice(2);
const log = openSync(join(process.env.TEMP ?? ".", "probe-server.log"), "w");
const srv = spawn(join(bin, "llama-server.exe"), ["-m", model, "--host", "127.0.0.1", "--port", "8092", ...args], { stdio: ["ignore", log, log] });
const U = "http://127.0.0.1:8092";
for (;;) { try { if ((await fetchJson(`${U}/health`)).status === "ok") break; } catch {} await new Promise((r) => setTimeout(r, 500)); }
const t = await fetchJson(`${U}/apply-template`, { messages: [{ role: "user", content: PROMPTS[pi] }] });
const r = await fetchJson(`${U}/completion`, { prompt: t.prompt, n_predict: 50, temperature: 0, cache_prompt: false, return_tokens: true, n_probs: 5 });
const p = r.completion_probabilities[ti];
console.log(JSON.stringify({ token: p.token, top: p.top_logprobs.map((x) => [x.token, +Math.exp(x.logprob).toFixed(4)]) }));
srv.kill();
process.exit(0);
