#!/bin/bash
# gpt-oss-20b (MXFP4 experts, head 64, SWA, sinks) once downloaded: expert offload pair, then all on the GPU (over the limit)
root=/f/ai-models/titan-moe; m=$root/tools/matrix; o=$root/results/model-matrix/gpt-oss-20b
g=H:/gguf-test/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf
until grep -q gpt-oss-20b /h/gguf-test/dl.log; do sleep 20; done
py=python; mkdir -p $o
$py $m/gguf_info.py $g --keys | $py -c "import sys,json; d=json.load(sys.stdin); d['short']='gpt-oss-20b'; print(json.dumps(d))" >> $root/results/model-matrix/headers.jsonl
echo "gpt-oss-20b $g moe 0" >> $m/models.txt
MOE_CACHE=4096 bash $m/model.sh gpt-oss-20b $g moe 0 p65536 p32768 s32768
node $m/compare.mjs $o/p32768.json $o/s32768.json > $o/compare.txt; tail -1 $o/compare.txt
node $m/run.mjs --out $o --label p8192-gpu --bin $root/src/llama.cpp/build/bin --model $g -- -c 8192 -ub 2048 -fa on --parallel 1 --fit off -ngl all --jinja --cache-ram 0
touch $o/done
bash $m/kernels.sh gpt-oss
echo FOLLOWUP3 DONE
