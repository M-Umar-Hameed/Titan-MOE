import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const CATEGORIES = ["empty-slot", "append", "rewrite", "small"];
const SIM_RE = /sim_best\s*=\s*([\d.]+).*?f_keep\s*=\s*([\d.]+)/;
const TIMING_RE = /prompt eval time\s*=\s*([\d.]+)\s*ms\s*\/\s*(\d+)\s*tokens/;

export function parseRecords(logText) {
  const records = [];
  let pending = null;
  for (const line of logText.split(/\r?\n/)) {
    const simMatch = line.match(SIM_RE);
    if (simMatch) {
      pending = { sim: Number(simMatch[1]), keep: Number(simMatch[2]) };
      continue;
    }
    const timingMatch = line.match(TIMING_RE);
    if (timingMatch) {
      records.push({
        sim: pending?.sim ?? null,
        keep: pending?.keep ?? null,
        promptTokens: Number(timingMatch[2]),
        promptMs: Number(timingMatch[1]),
      });
      pending = null;
    }
  }
  return records;
}

export function classify(rec) {
  if (rec.promptTokens < 5000) return "small";
  if (rec.sim === null) return "empty-slot";
  if (rec.keep >= 0.95) return "append";
  return "rewrite";
}

export function tally(records) {
  const sums = Object.fromEntries(
    CATEGORIES.map((c) => [c, { requests: 0, tokens: 0, ms: 0 }]),
  );
  for (const rec of records) {
    const bucket = sums[classify(rec)];
    bucket.requests += 1;
    bucket.tokens += rec.promptTokens;
    bucket.ms += rec.promptMs;
  }
  return Object.fromEntries(
    CATEGORIES.map((c) => [
      c,
      { requests: sums[c].requests, tokens: sums[c].tokens, minutes: sums[c].ms / 60000 },
    ]),
  );
}

export function formatReport(name, t) {
  let totalReqs = 0;
  let totalTokens = 0;
  let totalMin = 0;
  for (const c of CATEGORIES) {
    totalReqs += t[c].requests;
    totalTokens += t[c].tokens;
    totalMin += t[c].minutes;
  }
  const lines = [name];
  for (const c of CATEGORIES) {
    const row = t[c];
    const share = totalTokens === 0 ? 0 : (row.tokens / totalTokens) * 100;
    lines.push(
      `${c.padEnd(11)} ${String(row.requests).padStart(7)} reqs  ${String(row.tokens).padStart(10)} tok  ${share.toFixed(1).padStart(5)}%  ${row.minutes.toFixed(1).padStart(6)} min`,
    );
  }
  const totalShare = totalTokens === 0 ? 0 : 100;
  lines.push(
    `${"total".padEnd(11)} ${String(totalReqs).padStart(7)} reqs  ${String(totalTokens).padStart(10)} tok  ${totalShare.toFixed(1).padStart(5)}%  ${totalMin.toFixed(1).padStart(6)} min`,
  );
  return lines.join("\n");
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const args = process.argv.slice(2);
  if (args.length === 0) {
    process.stderr.write("usage: node audit/reread.mjs <log>...\n");
    process.exitCode = 1;
  } else {
    for (const file of args) {
      const text = readFileSync(file, "latin1");
      console.log(formatReport(file, tally(parseRecords(text))));
    }
  }
}
