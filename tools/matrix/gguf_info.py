# usage: py gguf_info.py <first shard> [--keys]   prints a JSON summary of the GGUF header (all shards)
import sys, json, re, glob, collections
sys.path.insert(0, "F:/ai-models/titan-moe/src/llama.cpp/gguf-py")
from gguf import GGUFReader

def val(f):
    v = f.contents()
    return v

def shards(p):
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", p)
    return sorted(glob.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf")) if m else [p]

def info(path, dump_keys=False):
    kv, tensors = {}, []
    for s in shards(path):
        r = GGUFReader(s)
        for f in r.fields.values():
            if f.name.startswith("tokenizer.ggml.") and f.name not in ("tokenizer.ggml.model",):
                continue
            try:
                kv[f.name] = val(f)
            except Exception:
                pass
        tensors += [(t.name, t.tensor_type.name, int(t.n_bytes), [int(x) for x in t.shape]) for t in r.tensors]
    arch = kv["general.architecture"]
    g = lambda k, d=None: kv.get(f"{arch}.{k}", d)
    types = collections.Counter()
    by_type_bytes = collections.Counter()
    expert_bytes = 0
    for n, ty, b, sh in tensors:
        types[ty] += 1; by_type_bytes[ty] += b
        if "_exps" in n or "_chexps" in n: expert_bytes += b
    total = sum(t[2] for t in tensors)
    out = {
        "file": path, "arch": arch, "name": kv.get("general.name"),
        "n_layer": g("block_count"), "n_embd": g("embedding_length"), "n_head": g("attention.head_count"),
        "n_head_kv": g("attention.head_count_kv"), "key_length": g("attention.key_length"), "value_length": g("attention.value_length"),
        "key_length_mla": g("attention.key_length_mla"), "value_length_mla": g("attention.value_length_mla"), "kv_lora_rank": g("attention.kv_lora_rank"),
        "sliding_window": g("attention.sliding_window"), "swa_pattern": g("attention.sliding_window_pattern"),
        "full_attention_interval": g("full_attention_interval"),
        "expert_count": g("expert_count"), "expert_used_count": g("expert_used_count"),
        "nextn_predict_layers": g("nextn_predict_layers"), "context_length": g("context_length"),
        "file_type": kv.get("general.file_type"),
        "total_bytes": total, "expert_bytes": expert_bytes,
        "types": {k: [types[k], by_type_bytes[k]] for k in sorted(types)},
        "tok_embd_bytes": next((t[2] for t in tensors if t[0] == "token_embd.weight"), 0),
        "embd_bytes": sum(t[2] for t in tensors if t[0].endswith("token_embd.weight")),
        "has_output": any(t[0] == "output.weight" for t in tensors),
        "tensor_shapes": sorted({(re.sub(r"blk\.\d+\.", "blk.N.", t[0]), t[1], tuple(t[3])) for t in tensors if len(t[3]) >= 2}),
        "n_vocab": next((t[3][1] for t in tensors if t[0] == "token_embd.weight"), None),
    }
    if dump_keys:
        out["keys"] = {k: (v if not isinstance(v, list) or len(v) < 80 else f"list[{len(v)}]") for k, v in kv.items() if not k.startswith("tokenizer.chat_template")}
    return out

if __name__ == "__main__":
    print(json.dumps(info(sys.argv[1], "--keys" in sys.argv), default=str))
