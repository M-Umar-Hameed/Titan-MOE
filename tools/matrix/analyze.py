# usage: py analyze.py   reads results/model-matrix/headers.jsonl and <short>/*.json, prints the measured buffer table as JSON lines
import json, re, glob, os
R = "F:/ai-models/titan-moe/results/model-matrix"
heads = {json.loads(l)["short"]: json.loads(l) for l in open(f"{R}/headers.jsonl") if l.strip()}

def buffers(lines):
    seen = set()
    b = {"model": 0, "kv": 0, "rs": 0, "compute": 0, "host_compute": 0, "n_kv_lines": 0, "n_compute_lines": 0}
    for l in lines:
        m = re.search(r"(CUDA0|CUDA_Host|CPU_Mapped|CPU)\s+(model|KV|RS|compute|output) buffer size =\s+([\d.]+) MiB", l)
        if not m: continue
        dev, kind, mib = m.group(1), m.group(2), float(m.group(3))
        if dev == "CUDA0":
            k = {"model": "model", "KV": "kv", "RS": "rs", "compute": "compute"}.get(kind)
            if kind == "compute":
                if round(mib) in seen: continue
                seen.add(round(mib))
            if k: b[k] += mib
            if kind == "KV": b["n_kv_lines"] += 1
            if kind == "compute": b["n_compute_lines"] += 1
        elif dev == "CUDA_Host" and kind == "compute":
            b["host_compute"] += mib
    return b

rows = []
for short in heads:
    for f in sorted(glob.glob(f"{R}/{short}/*.json")):
        d = json.load(open(f))
        if "harness" in d["label"]: continue
        ctx = int(d["args"][d["args"].index("-c") + 1])
        b = buffers(d.get("bufferLines", []))
        b["extra"] = sum(float(m) for m in re.findall(r"h_nextn buffer size =\s+([\d.]+)", "\n".join(d.get("bufferLines", []))))
        a = d["args"]; b["cache"] = float(a[a.index("--moe-cache-mib") + 1]) if "--moe-cache-mib" in a else 0
        b["mtp"] = "draft-mtp" in a; b["cmoe"] = "-cmoe" in a; b["offload"] = "-cmoe" in a or any("exps=CUDA_Host" in x for x in a)
        rows.append({"short": short, "label": d["label"], "ctx": ctx, **b, "sum": round(b["model"] + b["kv"] + b["rs"] + b["compute"] + b["extra"] + b["cache"]),
                     "peak": d.get("peakAboveIdleMiB"), "idle": d.get("idleVramMiB"), "load": d.get("loadSec"),
                     "pp16k": d.get("cold16k", {}).get("promptTps"), "tg16k": d.get("cold16k", {}).get("genTps"), "tgShort": d.get("shortGenTps"),
                     "proc": d.get("after16kProc") or d.get("afterLoadProc"), "error": d.get("error")})

MiB = 2**20
def pad(x, n=256): return -(-x // n) * n

def predict(h, ctx, ub=2048, offload=False, cache=0, mtp=False, ub_d=512, cmoe=False, stock=False):
    """VRAM in MiB the server needs on the GPU, from the GGUF header alone."""
    k, a = h["keys"], h["arch"]
    g = lambda key, d=None: k.get(f"{a}.{key}", d)
    L, E = h["n_layer"], h["n_embd"]
    nextn = g("nextn_predict_layers") or 0
    nh = h["n_head"]; nh = max(nh) if isinstance(nh, list) else nh
    kv = h["n_head_kv"]; kv = kv if isinstance(kv, list) else [kv] * L
    kl = h["key_length"] or E // nh; vl = h["value_length"] or E // nh
    kls, vls = g("attention.key_length_swa", kl), g("attention.value_length_swa", vl)
    swa, pat, fai = h["sliding_window"], h["swa_pattern"], h["full_attention_interval"]
    if a == "gpt-oss" and not pat:
        pat = [i % 2 == 0 for i in range(L)]  # llama.cpp hard-codes this pattern for gpt-oss
    comp = g("attention.compress_ratios")
    def layer_kv(i, n_ctx):
        if (fai and (i + 1) % fai != 0 and i < L - nextn) or kv[i] == 0:
            return 0
        if pat and pat[i] and swa:
            return min(n_ctx, pad(swa + ub)) * kv[i] * (kls + vls) * 2
        b = n_ctx * kv[i] * (kl + vl) * 2
        if comp and comp[i]:
            b += n_ctx // comp[i] * kv[i] * (kl + vl) * 2
        return b
    kv_b = sum(layer_kv(i, ctx) for i in range(L - nextn))
    rs_b = 0
    if fai:
        n_rec = sum(1 for i in range(L - nextn) if (i + 1) % fai != 0)
        dt, ds, conv, inner, grp = g("ssm.time_step_rank"), g("ssm.state_size"), g("ssm.conv_kernel"), g("ssm.inner_size"), g("ssm.group_count")
        rs_b = n_rec * (dt * ds * ds * 4 + (conv - 1) * (inner + 2 * grp * ds) * 4)
    w = h["total_bytes"] - (h["embd_bytes"] if h["has_output"] else h["embd_bytes"] - h["tok_embd_bytes"]) - (h["expert_bytes"] if offload else 0)
    ff = g("feed_forward_length") or 0
    ff = max(ff) if isinstance(ff, list) else ff
    moe = bool(h["expert_count"])
    if moe:
        ff = (g("expert_feed_forward_length") or ff) * g("expert_used_count")
    eh = E * (g("hyper_connection.count") or 1)
    cb = ub * ctx * 2 + ub * 4 * ((6 if moe else 4) * ff + 2 * eh)
    if g("attention.indexer.head_count") and comp:
        cb += ub * (ctx // min(c for c in comp if c)) * 4
    big = max(sh[0] * sh[1] for n, t, sh in h["tensor_shapes"] if len(sh) == 2 and not n.endswith(("output.weight", "token_embd.weight")))
    o = 160 * MiB + 2 * big * 2 + (192 * MiB if cmoe or (stock and moe) else 0)
    m = 0
    if mtp:
        m = sum(layer_kv(i, ctx) for i in range(L - nextn, L)) + ub_d * ctx * 2 + ub_d * 4 * ((6 if moe else 4) * ff + 2 * eh) + ub * eh * 4 + rs_b * 0.1 + 256 * MiB
    parts = {"w": w, "kv": kv_b, "rs": rs_b, "cb": cb, "o": o, "mtp": m, "cache": cache * MiB}
    parts = {x: y / MiB for x, y in parts.items()}
    parts["total"] = sum(parts.values())
    return parts

def table():
    for r in rows:
        h = heads[r["short"]]
        yield r, predict(h, r["ctx"], offload=r["offload"], cache=r["cache"], mtp=r["mtp"], cmoe=r["cmoe"], stock=r["label"].startswith("s"))

if __name__ == "__main__":
    for r, p in table():
        print(r["short"][:13].ljust(13), r["label"].ljust(13), "W %5.0f/%5.0f KV %6.0f/%6.0f RS %3.0f/%3.0f CB %4.0f/%4.0f MTP %4.0f O %3.0f/%5.0f pred %6.0f peak %5s err %s %s" % (
            p["w"], r["model"], p["kv"], r["kv"], p["rs"], r["rs"], p["cb"], r["compute"], p["mtp"], p["o"], (r["peak"] or 0) - r["sum"], p["total"], r["peak"],
            r["peak"] and round(p["total"] - r["peak"]), (r["error"] or "")[:40]))
