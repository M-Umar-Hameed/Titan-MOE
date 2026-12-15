#!/bin/bash
# usage: model.sh <short> <gguf> <dense|moe|qwen4> <mtp 0|1> [runs...]   runs default: p65536 p32768 s32768
# p = patched build, s = stock build; writes results/model-matrix/<short>/
short=$1 model=$2 cls=$3 mtp=$4; shift 4
runs=${*:-p65536 p32768 s32768}
root=/f/ai-models/titan-moe
out=$root/results/model-matrix/$short
mkdir -p "$out"
mtpargs=""; [ "$mtp" = 1 ] && mtpargs="--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 512"
for r in $runs; do
  b=${r:0:1} c=${r:1}
  bin=$root/src/llama.cpp/build/bin; [ "$b" = s ] && bin=$root/src/llama.cpp-stock/build/bin
  case $cls in
    dense) args="-c $c -ub 2048 -fa on --parallel 1 --fit off -ngl all --jinja --cache-ram 0 $mtpargs" ;;
    moe) args="-c $c -ub 2048 -fa on --parallel 1 --fit off -ngl all --jinja --cache-ram 0 -ot \.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA_Host --moe-cache-mib ${MOE_CACHE:-2048} --moe-cache-cpu-share 0 $mtpargs" ;;
    qwen4) if [ "$b" = p ]; then
             args="--jinja -c $c -fa on --parallel 1 -ot \.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA_Host --moe-cache-mib 5632 --moe-cache-cpu-share 0 --cache-ram 2048 -ub 2048 $mtpargs"
           else
             args="--jinja -c $c -fa on --parallel 1 -cmoe --moe-cache-mib 5632 --moe-cache-cpu-share 0 --cache-ram 2048 -ub 2048 $mtpargs"
           fi ;;
  esac
  [ "$cls" = moe ] && [ "$b" = s ] && args=${args/-ot \\.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA_Host/-cmoe}
  node $root/tools/matrix/run.mjs --out "$out" --label "${r}${LABEL_SUFFIX}" --bin "$bin" --model "$model" -- $args $EXTRA
  sleep 5
done
