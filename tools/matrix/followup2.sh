#!/bin/bash
# OLMoE prompt speed: same expert placement on both builds
root=/f/ai-models/titan-moe; m=$root/tools/matrix; o=$root/results/model-matrix/olmoe-1b-7b
g=H:/gguf-test/olmoe-1b-7b/olmoe-1b-7b-0924-instruct-q4_k_m.gguf
base="-c 32768 -ub 2048 -fa on --parallel 1 --fit off -ngl all --jinja --cache-ram 0 --moe-cache-mib 2048 --moe-cache-cpu-share 0 --override-kv olmoe.context_length=int:65536"
node $m/run.mjs --out $o --label s32768-ot --bin $root/src/llama.cpp-stock/build/bin --model $g -- $base -ot "\.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA_Host"
node $m/run.mjs --out $o --label p32768-cmoe --bin $root/src/llama.cpp/build/bin --model $g -- $base -cmoe
node $m/run.mjs --out $o --label p32768-gpu --bin $root/src/llama.cpp/build/bin --model $g -- -c 32768 -ub 2048 -fa on --parallel 1 --fit off -ngl all --jinja --cache-ram 0 --override-kv olmoe.context_length=int:65536
node $m/run.mjs --out $o --label s32768-gpu --bin $root/src/llama.cpp-stock/build/bin --model $g -- -c 32768 -ub 2048 -fa on --parallel 1 --fit off -ngl all --jinja --cache-ram 0 --override-kv olmoe.context_length=int:65536
node $m/compare.mjs $o/p32768-gpu.json $o/s32768-gpu.json > $o/compare-gpu.txt; tail -1 $o/compare-gpu.txt
