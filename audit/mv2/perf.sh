#!/bin/bash
# time of one matrix times 1, 2, 4 and 512 columns for every format, new kernels and stock kernels
cd F:/ai-models/titan-moe/src/llama.cpp/build/bin; o=F:/ai-models/titan-moe/audit/mv2
for m in all 0; do for t in ${1:-q2_0 q2_K q3_K iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs q4_K}; do
  GGML_CUDA_Q2M=$m timeout 100 ./test-backend-ops.exe perf -o MUL_MAT -b CUDA0 -p "type_a=$t,type_b=f32,m=(19968|6656),n=(1|2|4|512),k=(6656|19968)," 2>&1 | sed -E 's/\x1b\[[0-9;]*m//g; s/bs=\[.*scale_view=[0-9]\)//' | grep -E "us/run" | sed -E "s/^ */$m /"
done; done | tee $o/perf-$(date +%H%M).txt | awk '{print}' | cut -c1-150
