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

export async function fetchJson(url, body) {
  let res;
  try {
    res = await fetch(url, body === undefined ? {} : {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (e) {
    throw new Error(`${url} -> ${e.cause?.code ?? e.message}`);
  }
  if (res.status !== 200) throw new Error(`${url} -> HTTP ${res.status}`);
  return res.json();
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
