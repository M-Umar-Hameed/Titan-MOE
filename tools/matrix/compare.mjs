// usage: node compare.mjs <patched.json> <stock.json>   first 50 tokens per prompt; near-tie = stock top prob < 0.6 and patched token in stock top-2
import { readFileSync } from "node:fs";

export function compare(p, s, n = 50) {
  return p.outputs.map((x, i) => {
    const y = s.outputs[i];
    for (let j = 0; j < n; j++) {
      if (j >= x.length || j >= y.length) return { prompt: i, result: x.length === y.length ? "match" : "short", at: j };
      if (x[j] === y[j]) continue;
      const top = s.probs[i][j] ?? [];
      const tie = top.length >= 2 && top[0][1] < 0.6 && top.slice(0, 2).some((t) => t[0] === x[j]);
      return { prompt: i, result: tie ? "tie" : "DIFF", at: j, patched: [x[j], (p.probs[i][j] ?? [])[0]?.[2]], stockTop2: top.slice(0, 2), patchedTop2: (p.probs[i][j] ?? []).slice(0, 2) };
    }
    return { prompt: i, result: "match" };
  });
}

if (process.argv[1]?.endsWith("compare.mjs")) {
  const [a, b] = process.argv.slice(2).map((f) => JSON.parse(readFileSync(f, "utf8")));
  const r = compare(a, b);
  console.log(JSON.stringify(r));
  console.log(r.map((x) => (x.result === "match" ? "match" : `${x.result}@${x.at}`)).join(", "));
}
