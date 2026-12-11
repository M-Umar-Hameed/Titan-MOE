import { readdirSync, readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { execFile } from "node:child_process";
import { freemem } from "node:os";
import { join, resolve } from "node:path";
import { buildPrompt, checkCold, fetchJson, modelTime, summarize, toolCallOk } from "./lib.mjs";

const SRC_DIR = "G:\\Github\\tickets\\src\\forge";
const MIB = 1024 * 1024;

function parseArgs(argv) {
  const a = { url: "http://127.0.0.1:8080", sizes: "4096,16384,32768,49152", gen: "400" };
  for (let i = 0; i < argv.length; i += 2) a[argv[i].replace(/^--/, "")] = argv[i + 1];
  if (!a.label) throw new Error("usage: bench-speed.mjs --label <name> [--url U] [--sizes A,B] [--gen N]");
  return { label: a.label, url: a.url.replace(/\/$/, ""), sizes: a.sizes.split(",").map(Number), gen: Number(a.gen) };
}

function readSource() {
  const files = readdirSync(SRC_DIR, { recursive: true }).filter((f) => f.endsWith(".ts")).sort();
  return files.map((f) => readFileSync(join(SRC_DIR, f), "utf8")).join("\n");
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

async function main() {
  const { label, url, sizes, gen } = parseArgs(process.argv.slice(2));
  const source = readSource();
  const count = async (s) => (await fetchJson(`${url}/tokenize`, { content: s })).tokens.length;
  const complete = (prompt, n, cache) =>
    fetchJson(`${url}/completion`, { prompt, n_predict: n, temperature: 0, cache_prompt: cache });

  const startedAt = new Date().toISOString();
  const stopSampler = startSampler();
  let run;
  try {
    const cold = [];
    for (const size of sizes) {
      const prompt = await buildPrompt(source, size, count, `bench ${label} ${size} ${Date.now()}`);
      const s = summarize((await complete(prompt, gen, false)).timings);
      cold.push({ size, ...s, cold: checkCold(s.promptTokens, size), genShort: s.genTokens < gen });
    }

    const unique = `bench ${label} warm ${Date.now()}`;
    const base = await buildPrompt(source, 32768, count, unique);
    const t700Prompt = await buildPrompt(source, 32768 + 700, count, unique);
    const t3600Prompt = await buildPrompt(source, 32768 + 3600, count, unique);
    await complete(base, 1, true);
    const warmRun = async (prompt, expected) => {
      const s = summarize((await complete(prompt, gen, true)).timings);
      return { ...s, valid: Math.abs(s.promptTokens - expected) <= 0.1 * expected, genShort: s.genTokens < gen };
    };
    const t700 = await warmRun(t700Prompt, 700);
    await complete(base, 1, true);
    const t3600 = await warmRun(t3600Prompt, 3600);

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

    const ref = cold.find((c) => c.size === 32768 && c.cold);
    run = {
      label, url, startedAt, cold, warm: { t700, t3600 }, toolCall: toolCallOk(chat),
      ...stopSampler(),
      modelTime: ref
        ? { r46: modelTime(4.6, ref.promptTps, ref.genTps), r93: modelTime(9.3, ref.promptTps, ref.genTps) }
        : { r46: null, r93: null },
    };
  } catch (e) {
    stopSampler();
    throw e;
  }

  const dir = resolve(import.meta.dirname, "..", "results");
  mkdirSync(dir, { recursive: true });
  const stamp = startedAt.replace(/[-:]/g, "").replace(/\.\d+Z$/, "Z");
  const file = join(dir, `${label}-${stamp}.json`);
  writeFileSync(file, JSON.stringify(run, null, 2) + "\n");

  const f = (x) => (x == null ? "n/a" : x.toFixed(2));
  const bad = run.cold.filter((c) => !c.cold).map((c) => c.size);
  console.log([
    `${label} ${url} -> ${file}`,
    "cold (prompt/gen tok/s): " + run.cold.map((c) => `${c.size}: ${f(c.promptTps)}/${f(c.genTps)}`).join(" | "),
    `warm: +700 ${f(run.warm.t700.promptTps)}/${f(run.warm.t700.genTps)}${run.warm.t700.valid ? "" : " INVALID"}, +3600 ${f(run.warm.t3600.promptTps)}/${f(run.warm.t3600.genTps)}${run.warm.t3600.valid ? "" : " INVALID"}`,
    `tool call ok: ${run.toolCall}; invalid (cached) cold sizes: ${bad.length ? bad.join(",") : "none"}`,
    `peak VRAM MiB: ${run.peakVramMiB ?? "n/a"}; min free RAM MiB: ${run.minFreeRamMiB}`,
    `model time/token: R4.6 ${run.modelTime.r46?.toFixed(4) ?? "n/a"}s, R9.3 ${run.modelTime.r93?.toFixed(4) ?? "n/a"}s`,
  ].join("\n"));
}

main().catch((e) => {
  console.error(`error: ${e.message}`);
  process.exit(1);
});
