#!/bin/bash
# Re-measure the three MoE rows on the current build (patch 0004 restricted, 7a2c612): same runs and flags as the original matrix
root=/f/ai-models/titan-moe; m=$root/tools/matrix; R=$root/results/model-matrix
q=F:/ai-models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
bash $m/model.sh qwen4-35b $q qwen4 1 p65536 p32768 s32768
node $m/compare.mjs $R/qwen4-35b/p32768.json $R/qwen4-35b/s32768.json > $R/qwen4-35b/compare.txt 2>&1
bash $m/followup1.sh
node $m/compare.mjs $R/qwen4-35b/p32768-nomtp.json $R/qwen4-35b/s32768-nomtp.json > $R/qwen4-35b/compare-nomtp.txt 2>&1
node $m/compare.mjs $R/qwen4-35b/p32768-rep.json $R/qwen4-35b/s32768-rep.json > $R/qwen4-35b/compare-rep.txt 2>&1
EXTRA="--override-kv olmoe.context_length=int:65536" bash $m/model.sh olmoe-1b-7b H:/gguf-test/olmoe-1b-7b/olmoe-1b-7b-0924-instruct-q4_k_m.gguf moe 0
node $m/compare.mjs $R/olmoe-1b-7b/p32768.json $R/olmoe-1b-7b/s32768.json > $R/olmoe-1b-7b/compare.txt 2>&1
bash $m/followup2.sh
g=H:/gguf-test/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf; o=$R/gpt-oss-20b
MOE_CACHE=4096 bash $m/model.sh gpt-oss-20b $g moe 0 p65536 p32768 s32768
node $m/compare.mjs $o/p32768.json $o/s32768.json > $o/compare.txt 2>&1
for b in p s; do bin=$root/src/llama.cpp/build/bin; [ $b = s ] && bin=$root/src/llama.cpp-stock/build/bin
node $m/run.mjs --out $o --label ${b}4096-gpu --bin $bin --model $g --tokens 3500 -- -c 4096 -ub 2048 -fa on --parallel 1 --fit off -ngl all --jinja --cache-ram 0; done
node $m/compare.mjs $o/p4096-gpu.json $o/s4096-gpu.json > $o/compare-gpu.txt 2>&1
echo PARTA DONE
