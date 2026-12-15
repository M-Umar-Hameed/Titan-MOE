#!/bin/bash
# Qwen4 prompt 1 token 21 check: patched vs stock without drafting, plus a repeat with drafting
m=/f/ai-models/titan-moe/tools/matrix
q=F:/ai-models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
LABEL_SUFFIX=-nomtp bash $m/model.sh qwen4-35b $q qwen4 0 p32768 s32768
LABEL_SUFFIX=-rep bash $m/model.sh qwen4-35b $q qwen4 1 p32768 s32768
