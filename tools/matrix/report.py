# usage: py report.py > tables.md   markdown tables for docs/model-matrix.md from headers.jsonl and the run JSONs
import json, os, re, glob, sys
sys.path.insert(0, os.path.dirname(__file__))
import analyze as A

R = A.R
QUANT_MMVQ = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "MXFP4", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
              "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS"}
f1 = lambda x: "" if x is None else f"{x:.1f}"

def coverage(h):
    mm, mmid = {}, {}
    for name, ty, shape in h["tensor_shapes"]:
        if name.endswith("token_embd.weight") and h["has_output"]:
            continue  # only read by GET_ROWS
        if "norm" in name or len(shape) < 2 or ty in ("F32",):
            continue
        d = mmid if len(shape) == 3 else mm
        d.setdefault(ty, set()).add(shape[0])
    k, a = h["keys"], h["arch"]
    nh = h["n_head"]; nh = max(nh) if isinstance(nh, list) else nh
    L = h["n_layer"]; kv = h["n_head_kv"]; kv = kv if isinstance(kv, list) else [kv] * L
    kl = h["key_length"] or h["n_embd"] // nh; vl = h["value_length"] or kl
    pat = h["swa_pattern"] if h["sliding_window"] else None
    if a == "gpt-oss":
        pat = [i % 2 == 0 for i in range(L)]
    shapes = set()
    for i in range(L):
        if not kv[i] or (h["full_attention_interval"] and (i + 1) % h["full_attention_interval"] and i < L - (h["nextn_predict_layers"] or 0)):
            continue
        dk, dv = (k.get(f"{a}.attention.key_length_swa", kl), k.get(f"{a}.attention.value_length_swa", vl)) if pat and pat[i] else (kl, vl)
        shapes.add((dk, dv, nh // kv[i]))
    fa = [f"D{dk}/{dv} gqa{g}" + (" (0006/0007)" if dk == dv == 256 and g % 8 == 0 else "") for dk, dv, g in sorted(shapes)]
    fmt = lambda d: ", ".join(f"{t} k={'/'.join(str(x) for x in sorted(ks))}" + ("" if t in QUANT_MMVQ else " (stock path)") for t, ks in sorted(d.items()))
    return fmt(mm), fmt(mmid), "; ".join(fa)

def runs(short):
    out = {}
    for f in glob.glob(f"{R}/{short}/*.json"):
        d = json.load(open(f)); out[d["label"]] = d
    return out

def main():
    rows = {(r["short"], r["label"]): (r, p) for r, p in A.table()}
    print("### Headers\n")
    print("| Model | Arch | Dense/MoE | Layers | Head size K/V | Heads / KV heads | MTP head | Tensor types (count) | Tensor MiB |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s, h in A.heads.items():
        nh = h["n_head"]; kv = h["n_head_kv"]
        kvs = "/".join(str(x) for x in sorted({x for x in (kv if isinstance(kv, list) else [kv]) if x}))
        mtp = "yes" if any("nextn" in t[0] for t in h["tensor_shapes"]) else ("key only, no tensors" if h["nextn_predict_layers"] else "no")
        moe = f"MoE {h['expert_count']}x{h['expert_used_count']}" if h["expert_count"] else "dense"
        kl = h["key_length"] or h["n_embd"] // (max(nh) if isinstance(nh, list) else nh)
        ksw = h["keys"].get(f"{h['arch']}.attention.key_length_swa")
        types = ", ".join(f"{t} {c}" for t, (c, b) in h["types"].items())
        print(f"| {s} | {h['arch']} | {moe} | {h['n_layer']} | {kl}/{h['value_length'] or kl}{f' (SWA {ksw})' if ksw else ''} | {nh}/{kvs} | {mtp} | {types} | {h['total_bytes']/2**20:.0f} |")

    print("\n### VRAM: measured buffers, peak and predicted (MiB; peak is nvidia-smi above idle)\n")
    print("| Model | Run | Model buf | KV | RS | Compute | MoE cache | Peak | Predicted | Pred - peak | 16K prompt tok/s | Pages |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (s, l), (r, p) in rows.items():
        sh = (r["proc"] or {}).get("sharedMiB") or 0
        pages = "yes" if (r["error"] and ("paging" in r["error"] or "ECONN" in r["error"])) or (not r["offload"] and sh > r["host_compute"] + 150) else ""
        print(f"| {s} | {l} | {r['model']:.0f} | {r['kv']:.0f} | {r['rs']:.0f} | {r['compute']:.0f} | {r['cache']:.0f} | {r['peak']} | {p['total']:.0f} | {p['total'] - (r['peak'] or 0):+.0f} | {f1(r['pp16k'])} | {pages} |")

    print("\n### Speed and output, patched vs stock (same flags, -c 32768 unless noted)\n")
    print("| Model | 16K prompt tok/s p / s | gen after 16K p / s | short gen p / s | Output (5 prompts, first 50 tokens) |")
    print("|---|---|---|---|---|")
    for s in A.heads:
        rr = runs(s)
        for pl, sl, cf in (("p32768", "s32768", "compare.txt"), ("p20480", "s20480", "compare-20480.txt"), ("p32768-nomtp", "s32768-nomtp", "compare-nomtp.txt"), ("p32768-rep", "s32768-rep", "compare-rep.txt"), ("p32768-gpu", "s32768-gpu", "compare-gpu.txt"), ("p4096-gpu", "s4096-gpu", "compare-gpu.txt")):
            if pl not in rr or sl not in rr: continue
            pp, ss = rr[pl], rr[sl]
            c = open(f"{R}/{s}/{cf}").read().strip().splitlines()[-1] if os.path.exists(f"{R}/{s}/{cf}") else ""
            g = lambda d, k: (d.get("cold16k") or {}).get(k)
            print(f"| {s} {pl[1:]} | {f1(g(pp,'promptTps'))} / {f1(g(ss,'promptTps'))} | {f1(g(pp,'genTps'))} / {f1(g(ss,'genTps'))} | {f1(pp.get('shortGenTps'))} / {f1(ss.get('shortGenTps'))} | {c} |")

    print("\n### Kernel shapes the patches touch (from the tensor list)\n")
    print("| Model | MUL_MAT weight types, k (0003 at 1 token) | MUL_MAT_ID expert types, k (0003 at 1 token, 0004 batches) | FLASH_ATTN_EXT head sizes, GQA | Graph-op self-test MUL_MAT+MUL_MAT_ID+FLASH_ATTN_EXT OK, patched / stock |")
    print("|---|---|---|---|---|")
    for s, h in A.heads.items():
        mm, mmid, fa = coverage(h)
        kt = []
        for b in "ps":
            f = f"{R}/{s}/kernels-{b}.txt"
            if not os.path.exists(f):
                kt.append("n/r"); continue
            t = re.sub(r"\x1b\[[0-9;]*m", "", open(f, errors="ignore").read())
            res = re.findall(r"^\s*(MUL_MAT|MUL_MAT_ID|FLASH_ATTN_EXT)\(.*\): (OK|FAIL)\s*$", t, re.M)
            allm = re.findall(r"(\d+)/(\d+) tests passed", t)
            kt.append(f"{sum(r[1] == 'OK' for r in res)}/{len(res)} (all ops {allm[-1][0]}/{allm[-1][1]})" if allm else f"{sum(r[1] == 'OK' for r in res)}/{len(res)}, then a CUDA error on a replayed op (both builds)")
        print(f"| {s} | {mm} | {mmid or '-'} | {fa} | {' / '.join(kt)} |")

if __name__ == "__main__":
    main()
