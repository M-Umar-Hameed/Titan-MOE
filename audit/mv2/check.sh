#!/bin/bash
# compares the kernels of mmvq-q2m.cu with the processor
cd F:/ai-models/titan-moe/src/llama.cpp/build/bin; o=F:/ai-models/titan-moe/audit/mv2
for t in ${1:-q2_0 q2_K q3_K iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs iq1_s iq1_m tq1_0}; do
  GGML_CUDA_Q2M=all timeout 60 ./test-backend-ops.exe test -o MUL_MAT -b CUDA0 -p "type_a=$t,type_b=f32,m=(256|1504),n=[0-9]+,k=(512|6656|19968|4096),bs" > $o/t-$t.log 2>&1
  sed -i -E 's/\x1b\[[0-9;]*m//g; s/bs=\[.*scale_view=[0-9]\)//' $o/t-$t.log
  echo "$t: $(grep -c ': OK' $o/t-$t.log) ok, $(grep -c 'type_a.*FAIL' $o/t-$t.log) fail  $(grep -oE '(ERR|NMSE) = [0-9.e-]+' $o/t-$t.log | sort -t= -k2 -g | tail -1) $(grep -iE 'error:|abort' $o/t-$t.log | head -1 | cut -c1-120)"
done
