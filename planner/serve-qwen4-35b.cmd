@echo off
rem Best config after Phase 2 item 2e: experts pinned in CUDA_Host, in-graph MoE cache, MTP draft depth 2 (cache 5632 leaves room for the draft context; 6144 and up pages VRAM).
rem 2026-12-18 (patches 0009, 0010): MTP layer experts in VRAM (pinned memory is capped near half the RAM), drafts score the first 131072 words, sampling on the GPU (-bs), cache 5136.
rem --cache-ram 2048 (2i) keeps the worker conversation in RAM across short side requests.
rem The start-up gate (2g) checks the card, the VRAM budget and the patched kernels first, and stops with a message if one fails.
set "LLAMA_MTP_DRAFT_VOCAB=131072"
node "%~dp0gate.mjs" --moe-cache-mib 5136 %* || exit /b 1
"%~dp0..\src\llama.cpp\build\bin\llama-server.exe" -m F:\ai-models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf --alias qwen4-35b-a3b --jinja -c 65536 -fa on --parallel 1 --host 127.0.0.1 --port 8080 -ot "blk\.40\.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA0,\.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA_Host" --moe-cache-mib 5136 --moe-cache-cpu-share 0 --cache-ram 2048 -ub 2048 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 512 -bs %*
