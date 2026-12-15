// One measured server run for the model matrix: start llama-server, 5 coding prompts (first 50 tokens, top-2 probs),
// one cold 16K prompt, peak VRAM, buffer lines; writes <out>/<label>.json and <label>-server.log, stops the server.
// usage: node run.mjs --out DIR --label L --bin DIR --model PATH -- <server args>
import { spawn, execFileSync, execFile } from "node:child_process";
import { mkdirSync, writeFileSync, readFileSync, openSync } from "node:fs";
import { join } from "node:path";
import { fetchJson, buildPrompt } from "../../bench/lib.mjs";
import { readCorpus } from "../../bench/bench-speed.mjs";

const PORT = 8091, URL_ = `http://127.0.0.1:${PORT}`;
export const PROMPTS = [
  "Write a Python function that checks whether a string is a palindrome, ignoring case and spaces.",
  "Write a JavaScript function debounce(fn, ms) and explain it in one sentence.",
  "Fix the bug in this C code: int sum(int *a, int n) { int s; for (int i = 0; i <= n; i++) s += a[i]; return s; }",
  "Write a SQL query that returns the 3 customers with the highest total order amount from tables customers(id, name) and orders(id, customer_id, amount).",
  "Write a TypeScript type guard isUser(x: unknown): x is { id: number; name: string }.",
];

const a = process.argv.slice(2), dd = a.indexOf("--");
const opt = {};
for (let i = 0; i < dd; i += 2) opt[a[i].replace(/^--/, "")] = a[i + 1];
const serverArgs = a.slice(dd + 1);
mkdirSync(opt.out, { recursive: true });

const smi = () => execFileSync("nvidia-smi", ["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], { encoding: "utf8" }).trim().split(/,\s*/).map(Number);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const gpuProc = (pid) => {
  try {
    const ps = `$s=(Get-Counter '\\GPU Process Memory(pid_${pid}_*)\\Dedicated Usage','\\GPU Process Memory(pid_${pid}_*)\\Shared Usage' -EA SilentlyContinue).CounterSamples; ($s | % { [int]($_.CookedValue/1MB) }) -join ','`;
    const [ded, sh] = execFileSync("powershell", ["-NoProfile", "-Command", ps], { encoding: "utf8" }).trim().split(",").map(Number);
    return { dedicatedMiB: ded, sharedMiB: sh };
  } catch { return null; }
};

const [idle, total] = smi();
const res = { label: opt.label, model: opt.model, bin: opt.bin, args: serverArgs, idleVramMiB: idle, totalVramMiB: total, startedAt: new Date().toISOString() };
const logFile = join(opt.out, `${opt.label}-server.log`);
const fd = openSync(logFile, "w");
const t0 = Date.now();
const srv = spawn(join(opt.bin, "llama-server.exe"), ["-m", opt.model, "--host", "127.0.0.1", "--port", String(PORT), "-lv", "4", ...serverArgs], { stdio: ["ignore", fd, fd] });
let exited = null;
srv.on("exit", (c) => (exited = c));

let peak = idle, busy = false;
const timer = setInterval(() => {
  if (busy) return;
  busy = true;
  execFile("nvidia-smi", ["--query-gpu=memory.used", "--format=csv,noheader,nounits"], (e, o) => { busy = false; if (!e) peak = Math.max(peak, Number(o.trim())); });
}, 500);

const finish = (err) => {
  clearInterval(timer);
  if (err) res.error = String(err.message ?? err);
  res.peakVramMiB = peak;
  res.peakAboveIdleMiB = peak - idle;
  try { srv.kill(); } catch {}
  setTimeout(() => {
    const log = readFileSync(logFile, "utf8");
    res.bufferLines = log.split(/\r?\n/).filter((l) => /buffer size|moe.?cache|projected|offloaded|n_ctx|draft|failed|error/i.test(l) && !/ slot /.test(l)).slice(0, 80);
    writeFileSync(join(opt.out, `${opt.label}.json`), JSON.stringify(res, null, 1) + "\n");
    console.log(`${opt.label}: load ${res.loadSec}s peak+${res.peakAboveIdleMiB} MiB, 16K prompt ${res.cold16k?.promptTps?.toFixed(1)} gen ${res.cold16k?.genTps?.toFixed(2)} short gen ${res.shortGenTps?.toFixed(2)}${res.error ? " ERROR " + res.error : ""}`);
    process.exit(0);
  }, 3000);
};

try {
  for (;;) {
    if (exited !== null) throw new Error(`server exited with ${exited} during load`);
    if (Date.now() - t0 > 900e3) throw new Error("server not ready after 900 s");
    try { const h = await fetchJson(`${URL_}/health`); if (h.status === "ok") break; } catch {}
    await sleep(500);
  }
  res.loadSec = (Date.now() - t0) / 1000;
  await sleep(1500);
  res.afterLoadVramMiB = smi()[0];
  res.afterLoadProc = gpuProc(srv.pid);

  res.outputs = []; res.probs = [];
  let gn = 0, gms = 0;
  for (const p of PROMPTS) {
    const t = await fetchJson(`${URL_}/apply-template`, { messages: [{ role: "user", content: p }] });
    const r = await fetchJson(`${URL_}/completion`, { prompt: t.prompt, n_predict: 50, temperature: 0, cache_prompt: false, return_tokens: true, n_probs: 2 });
    res.outputs.push(r.tokens);
    res.probs.push((r.completion_probabilities ?? []).map((x) => (x.top_logprobs ?? []).map((y) => [y.id, +Math.exp(y.logprob).toFixed(4), y.token])));
    gn += r.timings.predicted_n; gms += r.timings.predicted_ms;
  }
  res.shortGenTps = gn / (gms / 1000);

  const { text } = readCorpus();
  const count = async (s) => (await fetchJson(`${URL_}/tokenize`, { content: s })).tokens.length;
  const prompt = await buildPrompt(text, 16384, count, `matrix ${opt.label} ${Date.now()}`);
  // ponytail: 300 s cap; the slowest model that fits reads 16K in about 110 s, a paging run takes 10 to 30 min
  const r = await Promise.race([
    fetchJson(`${URL_}/completion`, { prompt, n_predict: 128, temperature: 0, cache_prompt: false, ignore_eos: true }),
    sleep(300e3).then(() => { throw new Error("16K prompt not done after 300 s (paging)"); }),
  ]);
  const tm = r.timings;
  res.cold16k = { promptN: tm.prompt_n, promptTps: tm.prompt_per_second, genN: tm.predicted_n, genTps: tm.predicted_per_second, draftN: tm.draft_n, draftAccepted: tm.draft_n_accepted };
  res.after16kProc = gpuProc(srv.pid);
  finish();
} catch (e) { finish(e); }
