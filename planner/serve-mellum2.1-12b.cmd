@echo off
rem JetBrains Mellum2.1-12B-A2.5B-Thinking (mixture of experts, 2.5B active, Apache 2.0), Q4_K_M with its MTP head.
rem OpenAI API at http://127.0.0.1:8080/v1. All layers and 64K context on the graphics card (11.3 GB with the desktop).
rem --load-mode none: 1 GB of memory instead of 10.6 GB. --temp 0.2: Claude Code sends no temperature, and with the default 0.8 the worker wrote wrong file names.
rem Measured 2026-12-24 on the GTX TITAN X: 400 tokens per second read, 50 to 57 written, also with 16,000 tokens of code in the context.
"%~dp0..\src\llama.cpp\build\bin\llama-server.exe" -m F:\ai-models\mellum2.1-12b-a2.5b\Mellum2.1-12B-A2.5B-Thinking-MTP-Q4_K_M.gguf --alias mellum2.1-12b --jinja -c 65536 -fa on -ngl 99 --parallel 1 --host 127.0.0.1 --port 8080 --cache-ram 1024 -ub 2048 --spec-type draft-mtp --spec-draft-n-max 2 --temp 0.2 --top-p 0.95 --top-k 20 --load-mode none %*
