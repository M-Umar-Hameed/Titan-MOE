#!/bin/bash
m=/f/ai-models/titan-moe/tools/matrix
bash $m/all.sh
bash $m/model.sh phi3.5-mini H:/gguf-test/phi3.5-mini/Phi-3.5-mini-instruct-IQ4_XS.gguf dense 0 p20480 s20480
node $m/compare.mjs /f/ai-models/titan-moe/results/model-matrix/phi3.5-mini/p20480.json /f/ai-models/titan-moe/results/model-matrix/phi3.5-mini/s20480.json > /f/ai-models/titan-moe/results/model-matrix/phi3.5-mini/compare-20480.txt; tail -1 /f/ai-models/titan-moe/results/model-matrix/phi3.5-mini/compare-20480.txt
bash $m/followup1.sh
bash $m/followup2.sh
echo PASS2 DONE
