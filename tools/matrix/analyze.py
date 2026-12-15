# usage: py analyze.py   reads results/model-matrix/headers.jsonl and <short>/*.json, prints the measured buffer table as JSON lines
import json, re, glob, os
R = "F:/ai-models/titan-moe/results/model-matrix"
heads = {json.loads(l)["short"]: json.loads(l) for l in open(f"{R}/headers.jsonl") if l.strip()}

def buffers(lines):
    b = {"model": 0, "kv": 0, "rs": 0, "compute": 0, "host_compute": 0, "n_kv_lines": 0, "n_compute_lines": 0}
    for l in lines:
        m = re.search(r"(CUDA0|CUDA_Host|CPU_Mapped|CPU)\s+(model|KV|RS|compute|output) buffer size =\s+([\d.]+) MiB", l)
        if not m: continue
        dev, kind, mib = m.group(1), m.group(2), float(m.group(3))
        if dev == "CUDA0":
            k = {"model": "model", "KV": "kv", "RS": "rs", "compute": "compute"}.get(kind)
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
        rows.append({"short": short, "label": d["label"], "ctx": ctx, **b, "sum": round(b["model"] + b["kv"] + b["rs"] + b["compute"]),
                     "peak": d.get("peakAboveIdleMiB"), "idle": d.get("idleVramMiB"), "load": d.get("loadSec"),
                     "pp16k": d.get("cold16k", {}).get("promptTps"), "tg16k": d.get("cold16k", {}).get("genTps"), "tgShort": d.get("shortGenTps"),
                     "proc": d.get("after16kProc") or d.get("afterLoadProc"), "error": d.get("error")})
if __name__ == "__main__":
    for r in rows:
        print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}))
