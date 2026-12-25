#!/bin/bash
# speed of a Muse file on the TITAN X. usage: muse-run.sh <label> <file> <Q2M: 1|0> [context] [more server args]
l=$1; f=$2; export GGML_CUDA_Q2M=$3; c=${4:-32768}; shift 4
cd F:/ai-models/titan-moe/tools/matrix
node run.mjs --out F:/ai-models/titan-moe/results/muse --label "$l" --bin F:/ai-models/titan-moe/src/llama.cpp/build/bin --model "$f" -- -c $c -np 1 -ngl 99 -fa on --jinja "$@"
