@echo off
rem deepseek-9b on the patched build, same model-level arguments as the old bakeoff serve (deepseek-9b: --jinja -ngl 99 -ctk f16 -ctv f16) plus the common settings; no MTP head. Fit check by hand: docs/phase3-notes.md.
"%~dp0..\src\llama.cpp\build\bin\llama-server.exe" -m F:\ai-models\deepseek-v4-pro-qwen3.5-9b-uncensored\DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q4_K_M.gguf --alias deepseek-9b --jinja -c 65536 -fa on -ngl 99 -ctk f16 -ctv f16 --parallel 1 --host 127.0.0.1 --port 8080 --cache-ram 2048 -ub 2048 %*
