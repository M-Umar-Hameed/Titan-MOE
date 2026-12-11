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
        if (res.statusCode !== 200) {
          const body = Buffer.concat(chunks).toString("utf8").slice(0, 200);
          return reject(new Error(`${url} -> HTTP ${res.statusCode}` + (body ? `: ${body}` : "")));
        }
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

const pair = (p, g) =>
  p == null ? { r46: null, r93: null } : { r46: modelTime(4.6, p, g), r93: modelTime(9.3, p, g) };

// cold: array of {size, promptTps, genTps, cold}; warm: {t700?, t3600?} of {promptTps, genTps, valid}
export function modelTimes(cold, warm) {
  const c = cold.find((x) => x.size === 32768 && x.cold === true);
  const w7 = warm.t700?.valid === true ? warm.t700 : null;
  const w36 = warm.t3600?.valid === true ? warm.t3600 : null;
  const cold32k = pair(c?.promptTps, c?.genTps);
  const warm700 = pair(w7?.promptTps, w7?.genTps);
  const warm3600 = pair(w36?.promptTps, w36?.genTps);
  const worstOf = (key) => {
    const vals = [cold32k, warm700, warm3600].map((x) => x[key]).filter((v) => v != null);
    return vals.length ? Math.max(...vals) : null;
  };
  return { cold32k, warm700, warm3600, worst: { r46: worstOf("r46"), r93: worstOf("r93") } };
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
