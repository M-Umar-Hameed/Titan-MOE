import http from "node:http";

export const modelTime = (r, promptTps, genTps) => r / promptTps + 1 / genTps;

const tps = (n, ms) => n / (ms / 1000);

export function summarize(t) {
  return {
    promptTokens: t.prompt_n,
    promptTps: tps(t.prompt_n, t.prompt_ms),
    genTokens: t.predicted_n,
    genTps: tps(t.predicted_n, t.predicted_ms),
  };
}

export const checkCold = (promptTokens, target) => promptTokens >= 0.95 * target;

export async function buildPrompt(text, targetTokens, countTokens, uniqueLine) {
  const head = uniqueLine + "\n";
  // ponytail: assumes at most 8 chars per token to bound the search; raise if the source text is sparser
  let lo = 0;
  let hi = Math.min(text.length, targetTokens * 8);
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if ((await countTokens(head + text.slice(0, mid))) <= targetTokens) lo = mid;
    else hi = mid - 1;
  }
  const prompt = head + text.slice(0, lo);
  const n = await countTokens(prompt);
  if (n < targetTokens * 0.98) throw new Error(`prompt too short: ${n} tokens for target ${targetTokens}`);
  return prompt;
}

export function fetchJson(url, body) {
  return new Promise((resolve, reject) => {
    let u;
    try {
      u = new URL(url);
      if (u.protocol !== "http:") throw new Error("only http is supported");
    } catch (e) {
      return reject(new Error(`${url} -> ${e.message}`));
    }
    const payload = body === undefined ? null : JSON.stringify(body);
    const headers = payload === null ? {} : { "content-type": "application/json", "content-length": Buffer.byteLength(payload) };
    const req = http.request(u, { method: payload === null ? "GET" : "POST", headers }, (res) => {
      const chunks = [];
      res.on("data", (c) => chunks.push(c));
      res.on("error", (e) => reject(new Error(`${url} -> ${e.code ?? e.message}`)));
      res.on("end", () => {
        if (res.statusCode !== 200) return reject(new Error(`${url} -> HTTP ${res.statusCode}`));
        try {
          resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
        } catch {
          reject(new Error(`${url} -> invalid JSON body`));
        }
      });
    });
    req.on("error", (e) => reject(new Error(`${url} -> ${e.code ?? e.message}`)));
    req.end(payload);
  });
}

export function toolCallOk(response) {
  const fn = response?.choices?.[0]?.message?.tool_calls?.[0]?.function;
  if (typeof fn?.name !== "string" || fn.name === "") return false;
  try {
    JSON.parse(fn.arguments);
    return true;
  } catch {
    return false;
  }
}
