@echo off
rem Starts the Qwen4-35B-A3B server (OpenAI API on 127.0.0.1:8080). Same arguments as planner\serve-qwen4-35b.cmd.
rem Model: set TITAN_MODEL to the first .gguf shard, or edit the default below. Extra arguments are passed on.
setlocal
if not defined TITAN_MODEL set "TITAN_MODEL=F:\ai-models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
set "TITAN_TBO=%~dp0bin\test-backend-ops.exe"
set "LLAMA_MTP_DRAFT_VOCAB=131072"
node "%~dp0gate.mjs" --moe-cache-mib 5136 %* || exit /b 1
"%~dp0bin\llama-server.exe" -m "%TITAN_MODEL%" --alias qwen4-35b-a3b --jinja -c 65536 -fa on --parallel 1 --host 127.0.0.1 --port 8080 -ot "blk\.40\.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA0,\.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA_Host" --moe-cache-mib 5136 --moe-cache-cpu-share 0 --cache-ram 2048 -ub 2048 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 512 -bs %*
