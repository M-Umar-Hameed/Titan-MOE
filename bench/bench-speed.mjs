import { mkdirSync, writeFileSync } from "node:fs";
import { execFile, execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { freemem } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { buildPrompt, checkCold, fetchJson, modelTimes, summarize, toolCallOk } from "./lib.mjs";

const MIB = 1024 * 1024;
const CORPUS = { repo: "G:/Github/tickets", commit: "71bcd15", dir: "src/forge/" };
const MODEL_KEYS = ["cold32k", "warm700", "warm3600", "worst"];

function parseArgs(argv) {
  const a = { url: "http://127.0.0.1:8080", sizes: "4096,16384,32768,49152", gen: "400" };
  for (let i = 0; i < argv.length; i += 2) a[argv[i].replace(/^--/, "")] = argv[i + 1];
  if (!a.label) throw new Error("usage: bench-speed.mjs --label <name> [--url U] [--sizes A,B] [--gen N]");
  return { label: a.label, url: a.url.replace(/\/$/, ""), sizes: a.sizes.split(",").map(Number), gen: Number(a.gen) };
}

export function readCorpus(exec = execFileSync) {
  const git = (args) => exec("git", ["-C", CORPUS.repo, ...args], { encoding: "utf8", maxBuffer: 64 * MIB });
  const paths = git(["ls-tree", "--name-only", CORPUS.commit, CORPUS.dir])
    .split(/\r?\n/)
    .filter((p) => p.endsWith(".ts"))
    .sort();
  const text = paths.map((p) => git(["show", `${CORPUS.commit}:${p}`])).join("\n");
  const sha256 = createHash("sha256").update(text).digest("hex");
  return { text, corpus: { repo: CORPUS.repo, commit: CORPUS.commit, sha256 } };
}

export function pageFileMiB(exec = execFileSync) {
  let out;
  try {
    out = exec("powershell", ["-NoProfile", "-Command", "(Get-CimInstance Win32_PageFileUsage | Measure-Object CurrentUsage -Sum).Sum"], { encoding: "utf8" }).trim();
  } catch {
    return null;
  }
  const n = Number(out);
  return out !== "" && Number.isFinite(n) ? n : null;
}

function startSampler() {
  let peakVram = null;
  let minFree = Infinity;
  let busy = false;
  const tick = () => {
    minFree = Math.min(minFree, freemem() / MIB);
    if (busy) return;
    busy = true;
    execFile("nvidia-smi", ["--query-gpu=memory.used", "--format=csv,noheader,nounits"], (err, out) => {
      busy = false;
      if (err) return;
      const used = out.trim().split(/\r?\n/).reduce((s, l) => s + Number(l), 0);
      if (Number.isFinite(used)) peakVram = Math.max(peakVram ?? 0, used);
    });
  };
  tick();
  const timer = setInterval(tick, 1000);
  return () => {
    clearInterval(timer);
    tick();
    return { peakVramMiB: peakVram, minFreeRamMiB: Math.round(minFree) };
  };
}

const f = (x) => (x == null ? "n/a" : x.toFixed(2));
const f4 = (x) => (x == null ? "n/a" : x.toFixed(4));
const warmPart = (name, w) => (w ? `${name} ${f(w.promptTps)}/${f(w.genTps)}${w.valid ? "" : " INVALID"}` : `${name} n/a`);

export function summaryLines(run, file) {
  const bad = run.cold.filter((c) => !c.cold).map((c) => c.size);
  const lines = [
    `${run.label} ${run.url} -> ${file}`,
    "cold (prompt/gen tok/s): " + run.cold.map((c) => `${c.size}: ${f(c.promptTps)}/${f(c.genTps)}`).join(" | "),
    `warm: ${warmPart("+700", run.warm?.t700)}, ${warmPart("+3600", run.warm?.t3600)}`,
    `tool call ok: ${run.toolCall ?? "n/a"}; invalid (cached) cold sizes: ${bad.length ? bad.join(",") : "none"}`,
    `peak VRAM MiB: ${run.peakVramMiB ?? "n/a"}; min free RAM MiB: ${run.minFreeRamMiB}`,
    `page file MiB: start ${run.pageFileMiB?.start ?? "n/a"}, end ${run.pageFileMiB?.end ?? "n/a"}`,
  ];
  for (const k of MODEL_KEYS) {
    const t = (x) => (x == null ? "n/a" : `${f4(x)}s`);
    lines.push(`model time/token ${k}: R4.6 ${t(run.modelTime[k].r46)}, R9.3 ${t(run.modelTime[k].r93)}`);
  }
  if (run.error) lines.push(`error: ${run.error}`);
  return lines;
}

const defaultDeps = { readCorpus, pageFile: pageFileMiB, startSampler };

export async function runBench({ label, url, sizes, gen, outDir }, deps = defaultDeps) {
  const { text, corpus } = deps.readCorpus();
  const pageStart = deps.pageFile();
  const startedAt = new Date().toISOString();
  const stopSampler = deps.startSampler();
  const run = { label, url, startedAt, corpus, cold: [], warm: {} };
  const count = async (s) => (await fetchJson(`${url}/tokenize`, { content: s })).tokens.length;
  const complete = (prompt, n, cache) =>
    fetchJson(`${url}/completion`, { prompt, n_predict: n, temperature: 0, cache_prompt: cache });

  try {
    for (const size of sizes) {
      const prompt = await buildPrompt(text, size, count, `bench ${label} ${size} ${Date.now()}`);
      const s = summarize((await complete(prompt, gen, false)).timings);
      run.cold.push({ size, ...s, cold: checkCold(s.promptTokens, size), genShort: s.genTokens < gen });
    }

    const unique = `bench ${label} warm ${Date.now()}`;
    const base = await buildPrompt(text, 32768, count, unique);
    const t700Prompt = await buildPrompt(text, 32768 + 700, count, unique);
    const t3600Prompt = await buildPrompt(text, 32768 + 3600, count, unique);
    await complete(base, 1, true);
    const warmRun = async (prompt, expected) => {
      const s = summarize((await complete(prompt, gen, true)).timings);
      return { ...s, valid: Math.abs(s.promptTokens - expected) <= 0.1 * expected, genShort: s.genTokens < gen };
    };
    run.warm.t700 = await warmRun(t700Prompt, 700);
    await complete(base, 1, true);
    run.warm.t3600 = await warmRun(t3600Prompt, 3600);

    const chat = await fetchJson(`${url}/v1/chat/completions`, {
      temperature: 0,
      messages: [{ role: "user", content: "Read the file src/index.ts" }],
      tools: [{
        type: "function",
        function: {
          name: "Read",
          description: "Read a file",
          parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
        },
      }],
    });
    run.toolCall = toolCallOk(chat);
  } catch (e) {
    // partial results are written with the error; with nothing gathered, behave as before (no file)
    if (!run.cold.length && !run.warm.t700 && !run.warm.t3600) {
      stopSampler();
      throw e;
    }
    run.error = e.message;
    run.toolCall ??= null;
  }

  Object.assign(run, stopSampler());
  run.pageFileMiB = { start: pageStart, end: deps.pageFile() };
  run.modelTime = modelTimes(run.cold, run.warm);
  mkdirSync(outDir, { recursive: true });
  const stamp = startedAt.replace(/[-:]/g, "").replace(/\.\d+Z$/, "Z");
  const file = join(outDir, `${label}-${stamp}.json`);
  writeFileSync(file, JSON.stringify(run, null, 2) + "\n");
  return { file, run };
}

async function main() {
  const { label, url, sizes, gen } = parseArgs(process.argv.slice(2));
  const { file, run } = await runBench({ label, url, sizes, gen, outDir: resolve(import.meta.dirname, "..", "results") });
  console.log(summaryLines(run, file).join("\n"));
  if (run.error) process.exitCode = 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  main().catch((e) => {
    console.error(`error: ${e.message}`);
    process.exit(1);
  });
}
