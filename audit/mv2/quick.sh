#!/bin/bash
# quick speed of a model: 2 short coding answers and one 2,000 token prompt. usage: quick.sh <label> <bin dir> <model> <Q2M> [server args]
l=$1; b=$2; m=$3; export GGML_CUDA_Q2M=$4; shift 4
o=F:/ai-models/titan-moe/results/quick; mkdir -p $o
t0=$(date +%s)
"$b/llama-server.exe" -m "$m" --host 127.0.0.1 --port 8096 -np 1 -ngl 99 -fa on --jinja "$@" > $o/$l.log 2>&1 &
p=$!
for i in $(seq 1 600); do curl -sf -m 2 http://127.0.0.1:8096/health 2>/dev/null | grep -q ok && break; kill -0 $p 2>/dev/null || break; sleep 1; done
echo "$l: loaded after $(( $(date +%s) - t0 )) s, card $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
python - "$l" <<'PY'
import json,sys,urllib.request
def ask(prompt,n):
    r=urllib.request.Request("http://127.0.0.1:8096/completion",json.dumps({"prompt":prompt,"n_predict":n,"temperature":0,"cache_prompt":False}).encode(),{"content-type":"application/json"})
    d=json.load(urllib.request.urlopen(r,timeout=280)); t=d["timings"]; return d["content"],t
code=open("G:/Github/tickets/src/forge/checks.ts",encoding="utf-8").read()
for name,p,n in [("short 1","Write a Python function that checks whether a string is a palindrome, ignoring case and spaces.\n\n```python\n",120),("short 2","// TypeScript: debounce(fn, ms)\nexport function debounce",120),("2k prompt","File checks.ts:\n"+code[:7600]+"\n\nExplain in three sentences what runChecks does.\n",60)]:
    c,t=ask(p,n); print(f'  {name}: prompt {t["prompt_n"]} tokens {t["prompt_per_second"]:.1f}/s, answer {t["predicted_n"]} tokens {t["predicted_per_second"]:.2f}/s'+(f', draft {t.get("draft_n_accepted")}/{t.get("draft_n")}' if t.get("draft_n") else ""))
    print("     ",json.dumps(c[:150]))
PY
kill $p; wait $p 2>/dev/null
grep -iE "error|failed|out of memory" $o/$l.log | head -3 | cut -c1-200
