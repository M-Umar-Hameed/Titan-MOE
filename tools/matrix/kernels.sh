#!/bin/bash
# Per model: export the graph's unique ops (prompt ubatch 512 and 1-token decode, ctx 4096) and run them on CUDA0
# against the CPU reference with the patched and the stock test-backend-ops.
# usage: kernels.sh [name filter regex]   writes results/model-matrix/<short>/ops.txt, kernels-{p,s}.txt
root=/f/ai-models/titan-moe
while read -r short path cls mtp extra; do
  [ -z "$short" ] && continue
  [[ -n "$1" && ! "$short" =~ $1 ]] && continue
  out=$root/results/model-matrix/$short; mkdir -p "$out"
  [ -f "$out/ops.txt" ] || $root/src/llama.cpp/build/bin/test-export-graph-ops.exe -m "$path" -c 4096 -ub 512 -fa on $extra -o "$out/ops.txt" > "$out/export.log" 2>&1
  for b in p s; do
    bin=$root/src/llama.cpp/build/bin; [ $b = s ] && bin=$root/src/llama.cpp-stock/build/bin
    $bin/test-backend-ops.exe test -b CUDA0 --test-file "$out/ops.txt" > "$out/kernels-$b.txt" 2>&1
    echo "$short $b $(grep -E 'tests passed' "$out/kernels-$b.txt" | tail -1) fail=$(grep -c 'FAIL' "$out/kernels-$b.txt")"
  done
done < $root/tools/matrix/models.txt
