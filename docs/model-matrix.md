# Model matrix: every GGUF on this PC, patched vs stock (2026-12-15)

Purpose: the data for a general start-up gate (design G:/Github/tickets/docs/superpowers/specs/2026-12-15-local-model-engine-design.md, "Scope decision"): a VRAM footprint formula checked against measured peaks, the quant types and head sizes the patched kernels touch, and a token match against stock llama.cpp at the same pin.

Machine: GTX TITAN X (Maxwell, sm_52, 12,288 MiB, idle desktop 800-930 MiB), i5-12500, 32 GB RAM, Windows 11 (WDDM). Patched build: src/llama.cpp/build (pin 88405c1af + patches 0001-0007). Stock build: src/llama.cpp-stock (git worktree of the same pin, no patches, same compiler and flags, sm_52; tools/matrix/build-stock.cmd).

## Method

- tools/matrix/gguf_info.py reads the header (all shards): architecture, layers, heads, KV heads, head sizes, SWA, MTP tensors, tensor types and bytes. Output: results/model-matrix/headers.jsonl.
- tools/matrix/run.mjs, one server run: llama-server on 127.0.0.1:8091 with `-lv 4`; records idle VRAM, load time, nvidia-smi peak (500 ms samples), the server's buffer lines, the per-process dedicated and shared GPU memory (Windows counters), 5 short coding prompts at temperature 0 (first 50 tokens with top-2 probabilities, chat template, no prompt cache), then one cold 16,384-token prompt (forge source from G:/Github/tickets at 71bcd15) with 128 generated tokens. A 16K prompt not done after 300 s is stopped and counted as paging.
- Dense flags: `-c C -ub 2048 -fa on --parallel 1 --fit off -ngl all --jinja --cache-ram 0`, plus `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 512` when the model has MTP tensors. `--fit off` so the server never shrinks the context or moves layers on its own; the footprint is then the honest one.
- MoE: Qwen4-35B uses the current serve command (planner/serve-qwen4-35b.cmd flags with -c C); stock cannot place experts in CUDA_Host (that buffer type is patch 0002), so stock runs use the G0 stock flags (`-cmoe`, same cache, same MTP). OLMoE: experts in CUDA_Host with `--moe-cache-mib 2048` (patched) or `-cmoe` (stock), and a second pair fully on the GPU. gpt-oss-20b: experts in CUDA_Host with a 4,096 MiB cache (patched) or `-cmoe` (stock), plus a near-limit pair fully on the GPU at -c 4096 with a 3,500-token prompt.
- Runs per model: patched -c 65536, patched -c 32768, stock -c 32768. tools/matrix/compare.mjs compares patched against stock: a difference is a near-tie when stock's top probability is below 0.6 and the patched token is in stock's top 2; anything else is reported as a defect.
- Raw evidence per model and run: results/model-matrix/<model>/ (`<run>.json` with buffers, peak, speeds, tokens and top-2 probabilities; `<run>-server.log`; compare.txt).

## Models

Local (F:/ai-models): the 10 listed in the task. Downloaded to H:/gguf-test for coverage (public files, plain HTTPS). The line ran at about 1.1 MB/s, so the set was cut to small files that cover the gaps first:

| Short name | File | Size | Source |
|---|---|---|---|
| qwen2.5-0.5b | qwen2.5-0.5b-instruct-fp16.gguf | 1.27 GB | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-fp16.gguf |
| qwen3-0.6b | Qwen3-0.6B-BF16.gguf | 1.20 GB | https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-BF16.gguf |
| llama3.2-1b | Llama-3.2-1B-Instruct-Q8_0.gguf | 1.32 GB | https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf |
| phi3.5-mini | Phi-3.5-mini-instruct-IQ4_XS.gguf | 2.06 GB | https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/resolve/main/Phi-3.5-mini-instruct-IQ4_XS.gguf |
| llama3.2-3b | Llama-3.2-3B-Instruct-Q4_0.gguf | 1.92 GB | https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf |
| llama3.2-3b-q5 | Llama-3.2-3B-Instruct-Q5_K_M.gguf | 2.32 GB | https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q5_K_M.gguf |
| llama3.1-8b | Meta-Llama-3.1-8B-Instruct-IQ2_M.gguf | 2.95 GB | https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-IQ2_M.gguf |
| mistral7b | Mistral-7B-Instruct-v0.3-Q3_K_M.gguf | 3.52 GB | https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF/resolve/main/Mistral-7B-Instruct-v0.3-Q3_K_M.gguf |
| olmoe-1b-7b | olmoe-1b-7b-0924-instruct-q4_k_m.gguf | 4.21 GB | https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/main/olmoe-1b-7b-0924-instruct-q4_k_m.gguf |
| gpt-oss-20b | gpt-oss-20b-MXFP4.gguf | 12.11 GB | https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf |

Not done: Qwen2.5-14B-Instruct Q5_K_M (10.5 GB, https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q5_K_M.gguf) was dropped at 0.85 GB after about 2.5 hours of download remained; gpt-oss-20b fully on the GPU (10.9 GB of weights) serves as the near-limit case instead. Total downloaded: 31.0 GB.

Two models need `--override-kv <arch>.context_length=int:65536` (qwen2.5-0.5b says 8192, OLMoE 4096; the server caps the slot at the training context, so the 16K prompt would not fit). This changes only the slot cap for the memory and speed runs.

## Results

### Headers

| Model | Arch | Dense/MoE | Layers | Head size K/V | Heads / KV heads | MTP head | Tensor types (count) | Tensor MiB |
|---|---|---|---|---|---|---|---|---|
| lfm3-1.7b | lfm3 | dense | 24 | 128/128 | 16/4 | no | F32 133, Q4_K 136, Q6_K 18 | 1041 |
| qwen3-0.6b | qwen3 | dense | 28 | 128/128 | 16/8 | no | BF16 197, F32 113 | 1137 |
| qwen2.5-0.5b | qwen2 | dense | 24 | 64/64 | 14/2 | no | F16 170, F32 121 | 1202 |
| llama3.2-1b | llama | dense | 16 | 64/64 | 32/8 | no | F32 34, Q8_0 113 | 1252 |
| llama3.2-3b | llama | dense | 28 | 128/128 | 24/8 | no | F32 58, Q4_0 193, Q4_1 3, Q6_K 1 | 1825 |
| phi3.5-mini | phi3 | dense | 32 | 96/96 | 32/32 | no | F32 67, IQ4_XS 129, Q6_K 1 | 1964 |
| llama3.1-8b | llama | dense | 32 | 128/128 | 32/8 | no | F32 66, IQ2_S 156, IQ3_S 37, Q4_K 32, Q5_K 1 | 2804 |
| mistral7b | llama | dense | 32 | 128/128 | 32/8 | no | F32 65, Q3_K 129, Q4_K 92, Q5_K 4, Q6_K 1 | 3359 |
| twil-8b | granite | dense | 40 | 128/128 | 32/8 | no | F32 81, Q4_K 241, Q6_K 41 | 5097 |
| oxcoder-9b | qwen35 | dense | 32 | 256/256 | 16/4 | no | F32 177, Q4_K 217, Q6_K 33 | 5358 |
| omnicoder-2-9b | qwen35 | dense | 32 | 256/256 | 16/4 | no | F32 177, Q4_K 217, Q6_K 33 | 5358 |
| qwopus3.5-9b | qwen35 | dense | 32 | 256/256 | 16/4 | no | F32 177, Q4_K 217, Q6_K 33 | 5358 |
| dsv4-qwen3.5-9b | qwen35 | dense | 33 | 256/256 | 16/4 | yes | F32 184, Q4_K 223, Q6_K 35 | 5502 |
| dsv4-qwen3.5-9b-unc | qwen35 | dense | 33 | 256/256 | 16/4 | key only, no tensors | F32 177, Q4_K 217, Q6_K 33 | 5358 |
| defiant-fable-9b | qwen35 | dense | 33 | 256/256 | 16/4 | yes | BF16 1, F32 184, Q4_K 223, Q6_K 34 | 6646 |
| gemma-4-12b | gemma4 | dense | 48 | 512/512 (SWA 256) | 16/1/8 | no | F32 338, Q4_K 285, Q6_K 44 | 6777 |
| qwen4-35b | qwen4exp | MoE 256x8 | 41 | 256/256 | 16/2 | yes | BF16 24, F16 1, F32 335, IQ3_S 48, IQ4_NL 2, IQ4_XS 32, Q4_K 57, Q6_K 1, Q8_0 412 | 29440 |
| olmoe-1b-7b | olmoe | MoE 64x8 | 16 | 128/128 | 16/16 | no | F32 81, Q4_K 97, Q6_K 17 | 4017 |
| dsv4-qwen3.5-9b-unc-nomtp | qwen35 | dense | 33 | 256/256 | 16/4 | key only, no tensors | F32 177, Q4_K 217, Q6_K 33 | 5358 |
| llama3.2-3b-q5 | llama | dense | 28 | 128/128 | 24/8 | no | F32 58, Q5_K 168, Q6_K 29 | 2207 |
| gpt-oss-20b | gpt-oss | MoE 32x4 | 24 | 64/64 | 64/8 | no | F32 289, MXFP4 72, Q8_0 98 | 11536 |

### VRAM: measured buffers, peak and predicted (MiB; peak is nvidia-smi above idle)

| Model | Run | Model buf | KV | RS | Compute | MoE cache | Peak | Predicted | Pred - peak | 16K prompt tok/s | Pages |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lfm3-1.7b | p32768 | 1041 | 406 | 1 | 381 | 0 | 2008 | 2067 | +59 | 883.2 |  |
| lfm3-1.7b | p65536 | 1041 | 790 | 1 | 509 | 0 | 2542 | 2579 | +37 | 889.6 |  |
| lfm3-1.7b | s32768 | 1041 | 406 | 1 | 381 | 0 | 2009 | 2067 | +58 | 881.2 |  |
| qwen3-0.6b | p32768 | 1137 | 3584 | 0 | 216 | 0 | 5106 | 5133 | +27 | 942.9 |  |
| qwen3-0.6b | p65536 | 1137 | 7168 | 0 | 344 | 0 | 8807 | 8845 | +38 | 943.4 |  |
| qwen3-0.6b | s32768 | 1137 | 3584 | 0 | 216 | 0 | 5078 | 5133 | +55 | 941.9 |  |
| qwen2.5-0.5b | p32768 | 942 | 384 | 0 | 270 | 0 | 1733 | 1797 | +64 | 1777.3 |  |
| qwen2.5-0.5b | p65536 | 942 | 768 | 0 | 398 | 0 | 2250 | 2309 | +59 | 1772.0 |  |
| qwen2.5-0.5b | s32768 | 942 | 384 | 0 | 270 | 0 | 1733 | 1797 | +64 | 1777.1 |  |
| llama3.2-1b | p32768 | 1252 | 1024 | 0 | 384 | 0 | 2839 | 2916 | +77 | 909.6 |  |
| llama3.2-1b | p65536 | 1252 | 2048 | 0 | 512 | 0 | 3987 | 4068 | +81 | 909.4 |  |
| llama3.2-1b | s32768 | 1252 | 1024 | 0 | 384 | 0 | 2832 | 2916 | +84 | 910.7 |  |
| llama3.2-3b | p32768 | 1825 | 3584 | 0 | 416 | 0 | 6036 | 6097 | +61 | 331.9 |  |
| llama3.2-3b | p65536 | 1825 | 7168 | 0 | 544 | 0 | 9750 | 9809 | +59 | 333.5 |  |
| llama3.2-3b | s32768 | 1825 | 3584 | 0 | 416 | 0 | 6035 | 6097 | +62 | 334.4 |  |
| phi3.5-mini | p20480 | 1914 | 7680 | 0 | 368 | 0 | 10272 | 10330 | +58 | 228.1 |  |
| phi3.5-mini | p32768 | 1914 | 12288 | 0 | 416 | 0 | 11225 | 14986 | +3761 | 18.8 | yes |
| phi3.5-mini | p65536 | 1914 | 24576 | 0 | 544 | 0 | 11107 | 27402 | +16295 |  | yes |
| phi3.5-mini | s20480 | 1914 | 7680 | 0 | 368 | 0 | 10261 | 10330 | +69 | 228.1 |  |
| phi3.5-mini | s32768 | 1914 | 12288 | 0 | 416 | 0 | 11206 | 14986 | +3780 |  | yes |
| llama3.1-8b | p32768 | 2589 | 4096 | 0 | 592 | 0 | 7631 | 7709 | +78 | 158.5 |  |
| llama3.1-8b | p65536 | 2589 | 8192 | 0 | 720 | 0 | 11342 | 11933 | +591 | 18.0 | yes |
| llama3.1-8b | s32768 | 2589 | 4096 | 0 | 592 | 0 | 7625 | 7709 | +84 | 158.6 |  |
| mistral7b | p32768 | 3304 | 4096 | 0 | 592 | 0 | 8330 | 8424 | +94 | 158.2 |  |
| mistral7b | p65536 | 3304 | 8192 | 0 | 720 | 0 | 11564 | 12648 | +1084 |  | yes |
| mistral7b | s32768 | 3304 | 4096 | 0 | 592 | 0 | 8329 | 8424 | +95 | 157.6 |  |
| twil-8b | p32768 | 4876 | 5120 | 0 | 556 | 0 | 10865 | 10948 | +83 | 133.8 |  |
| twil-8b | p65536 | 4876 | 10240 | 0 | 684 | 0 | 11522 | 16196 | +4674 |  | yes |
| twil-8b | s32768 | 4876 | 5120 | 0 | 556 | 0 | 10863 | 10948 | +85 | 133.5 |  |
| oxcoder-9b | p32768 | 4812 | 1024 | 50 | 544 | 0 | 6735 | 6815 | +80 | 190.3 |  |
| oxcoder-9b | p65536 | 4812 | 2048 | 50 | 672 | 0 | 7905 | 7967 | +62 | 189.9 |  |
| oxcoder-9b | s32768 | 4812 | 1024 | 50 | 544 | 0 | 6730 | 6815 | +85 | 190.9 |  |
| omnicoder-2-9b | p32768 | 4812 | 1024 | 50 | 544 | 0 | 6735 | 6815 | +80 | 190.2 |  |
| omnicoder-2-9b | p65536 | 4812 | 2048 | 50 | 672 | 0 | 7900 | 7967 | +67 | 190.0 |  |
| omnicoder-2-9b | s32768 | 4812 | 1024 | 50 | 544 | 0 | 6753 | 6815 | +62 | 190.3 |  |
| qwopus3.5-9b | p32768 | 4812 | 1024 | 50 | 544 | 0 | 6736 | 6815 | +79 | 190.4 |  |
| qwopus3.5-9b | p65536 | 4812 | 2048 | 50 | 672 | 0 | 7919 | 7967 | +48 | 190.2 |  |
| qwopus3.5-9b | s32768 | 4812 | 1024 | 50 | 544 | 0 | 6728 | 6815 | +87 | 190.3 |  |
| dsv4-qwen3.5-9b | p32768 | 4956 | 1152 | 54 | 640 | 0 | 7366 | 7524 | +158 | 181.7 |  |
| dsv4-qwen3.5-9b | p65536 | 4956 | 2304 | 54 | 780 | 0 | 8639 | 8836 | +197 | 181.9 |  |
| dsv4-qwen3.5-9b | s32768 | 4956 | 1152 | 54 | 640 | 0 | 7350 | 7524 | +174 | 181.6 |  |
| dsv4-qwen3.5-9b-unc | p32768 | 4812 | 1152 | 54 | 544 | 0 | 6537 | 7380 | +843 |  |  |
| dsv4-qwen3.5-9b-unc | p65536 | 4812 | 2304 | 54 | 672 | 0 | 7951 | 8692 | +741 |  |  |
| dsv4-qwen3.5-9b-unc | s32768 | 4812 | 1152 | 54 | 544 | 0 | 6546 | 7380 | +834 |  |  |
| defiant-fable-9b | p32768 | 6101 | 1152 | 54 | 640 | 0 | 8498 | 8668 | +170 | 181.1 |  |
| defiant-fable-9b | p65536 | 6101 | 2304 | 54 | 780 | 0 | 9782 | 9980 | +198 | 180.4 |  |
| defiant-fable-9b | s32768 | 6101 | 1152 | 54 | 640 | 0 | 8503 | 8668 | +165 | 181.6 |  |
| gemma-4-12b | p32768 | 6777 | 1472 | 0 | 650 | 0 | 9245 | 9302 | +57 | 106.6 |  |
| gemma-4-12b | p65536 | 6777 | 1984 | 0 | 778 | 0 | 9884 | 9942 | +58 | 106.6 |  |
| gemma-4-12b | s32768 | 6777 | 1472 | 0 | 650 | 0 | 9232 | 9302 | +70 | 106.6 |  |
| qwen4-35b | p32768-nomtp | 2324 | 800 | 63 | 507 | 5632 | 9662 | 9619 | -43 | 260.7 |  |
| qwen4-35b | p32768-rep | 2357 | 880 | 68 | 744 | 5632 | 10198 | 10138 | -60 | 244.0 |  |
| qwen4-35b | p32768 | 2357 | 880 | 68 | 744 | 5632 | 10133 | 10138 | +5 | 244.0 |  |
| qwen4-35b | p65536 | 2357 | 1760 | 68 | 932 | 5632 | 10962 | 11242 | +280 | 244.8 |  |
| qwen4-35b | s32768-nomtp | 2324 | 800 | 63 | 507 | 5632 | 9608 | 9811 | +203 | 219.5 |  |
| qwen4-35b | s32768-rep | 2357 | 880 | 68 | 744 | 5632 | 10105 | 10330 | +225 | 206.2 |  |
| qwen4-35b | s32768 | 2357 | 880 | 68 | 744 | 5632 | 10181 | 10330 | +149 | 205.9 |  |
| olmoe-1b-7b | p32768-cmoe | 241 | 4096 | 0 | 489 | 2048 | 7208 | 7297 | +89 | 775.4 |  |
| olmoe-1b-7b | p32768-gpu | 3961 | 4096 | 0 | 448 | 0 | 8831 | 8777 | -54 | 793.8 |  |
| olmoe-1b-7b | p32768 | 241 | 4096 | 0 | 489 | 2048 | 7196 | 7105 | -91 | 773.1 |  |
| olmoe-1b-7b | p65536 | 241 | 8192 | 0 | 617 | 2048 | 11158 | 11329 | +171 | 741.8 |  |
| olmoe-1b-7b | s32768-gpu | 3961 | 4096 | 0 | 448 | 0 | 8828 | 8969 | +141 | 791.7 |  |
| olmoe-1b-7b | s32768-ot | 0 | 0 | 0 | 0 | 2048 | 0 | 7297 | +7297 |  |  |
| olmoe-1b-7b | s32768 | 241 | 4096 | 0 | 489 | 2048 | 7191 | 7297 | +106 | 765.0 |  |
| dsv4-qwen3.5-9b-unc-nomtp | p32768 | 4812 | 1024 | 50 | 544 | 0 | 6736 | 6815 | +79 | 190.3 |  |
| dsv4-qwen3.5-9b-unc-nomtp | p65536 | 4812 | 2048 | 50 | 672 | 0 | 7913 | 7967 | +54 | 189.5 |  |
| dsv4-qwen3.5-9b-unc-nomtp | s32768 | 4812 | 1024 | 50 | 544 | 0 | 6753 | 6815 | +62 | 190.4 |  |
| llama3.2-3b-q5 | p32768 | 2207 | 3584 | 0 | 416 | 0 | 6413 | 6479 | +66 | 329.0 |  |
| llama3.2-3b-q5 | p65536 | 2207 | 7168 | 0 | 544 | 0 | 10144 | 10191 | +47 | 330.5 |  |
| llama3.2-3b-q5 | s32768 | 2207 | 3584 | 0 | 416 | 0 | 6409 | 6479 | +70 | 333.2 |  |
| gpt-oss-20b | p32768 | 1242 | 822 | 0 | 564 | 4096 | 7258 | 7078 | -180 | 281.4 |  |
| gpt-oss-20b | p4096-gpu | 10949 | 150 | 0 | 408 | 0 | 11305 | 11905 | +600 | 112.9 | yes |
| gpt-oss-20b | p65536 | 1242 | 1590 | 0 | 692 | 4096 | 8099 | 7974 | -125 | 288.9 |  |
| gpt-oss-20b | p8192-gpu | 10949 | 246 | 0 | 424 | 0 | 11576 | 12017 | +441 |  |  |
| gpt-oss-20b | s32768 | 1242 | 822 | 0 | 564 | 4096 | 7016 | 7270 | +254 | 286.3 |  |
| gpt-oss-20b | s4096-gpu | 10949 | 150 | 0 | 408 | 0 | 11617 | 12097 | +480 | 13.7 | yes |

### Speed and output, patched vs stock (same flags, -c 32768 unless noted)

| Model | 16K prompt tok/s p / s | gen after 16K p / s | short gen p / s | Output (5 prompts, first 50 tokens) |
|---|---|---|---|---|
| lfm3-1.7b 32768 | 883.2 / 881.2 | 84.8 / 64.5 | 94.3 / 70.1 | match, match, match, match, match |
| qwen3-0.6b 32768 | 942.9 / 941.9 | 43.0 / 41.3 | 70.9 / 68.5 | match, match, match, match, match |
| qwen2.5-0.5b 32768 | 1777.3 / 1777.1 | 68.2 / 65.7 | 96.3 / 92.7 | match, match, match, match, match |
| llama3.2-1b 32768 | 909.6 / 910.7 | 85.0 / 73.1 | 113.5 / 98.1 | match, match, match, match, match |
| llama3.2-3b 32768 | 331.9 / 334.4 | 29.0 / 24.9 | 72.8 / 53.0 | match, match, match, match, match |
| phi3.5-mini 32768 | 18.8 /  | 3.4 /  | 44.7 / 36.2 | match, match, match, match, match |
| phi3.5-mini 20480 | 228.1 / 228.1 | 19.7 / 17.4 | 64.3 / 45.8 | match, match, match, match, match |
| llama3.1-8b 32768 | 158.5 / 158.6 | 19.2 / 16.2 | 25.7 / 20.8 | match, match, match, match, match |
| mistral7b 32768 | 158.2 / 157.6 | 22.0 / 18.8 | 31.1 / 25.0 | match, match, match, match, match |
| twil-8b 32768 | 133.8 / 133.5 | 17.7 / 13.7 | 25.3 / 17.9 | match, match, match, match, match |
| oxcoder-9b 32768 | 190.3 / 190.9 | 23.0 / 17.0 | 25.2 / 18.2 | match, match, match, match, match |
| omnicoder-2-9b 32768 | 190.2 / 190.3 | 23.0 / 17.0 | 25.2 / 18.2 | match, match, match, match, match |
| qwopus3.5-9b 32768 | 190.4 / 190.3 | 23.0 / 17.0 | 25.1 / 18.2 | match, match, match, match, match |
| dsv4-qwen3.5-9b 32768 | 181.7 / 181.6 | 25.3 / 24.0 | 27.3 / 25.8 | match, match, match, match, match |
| dsv4-qwen3.5-9b-unc 32768 |  /  |  /  |  /  | Node.js v24.18.0 |
| defiant-fable-9b 32768 | 181.1 / 181.6 | 17.7 / 17.2 | 23.2 / 22.7 | match, match, match, match, match |
| gemma-4-12b 32768 | 106.6 / 106.6 | 14.9 / 11.0 | 17.2 / 12.4 | match, match, match, match, match |
| qwen4-35b 32768 | 244.0 / 205.9 | 33.0 / 29.2 | 32.4 / 29.3 | tie@8, DIFF@21, match, tie@17, tie@36 |
| qwen4-35b 32768-nomtp | 260.7 / 219.5 | 27.0 / 20.4 | 28.3 / 21.9 | match, match, tie@30, match, match |
| qwen4-35b 32768-rep | 244.0 / 206.2 | 31.8 / 29.2 | 31.9 / 29.6 | tie@8, DIFF@21, match, tie@17, tie@36 |
| olmoe-1b-7b 32768 | 773.1 / 765.0 | 59.4 / 49.0 | 84.3 / 61.6 | tie@33, tie@13, match, match, match |
| olmoe-1b-7b 32768-gpu | 793.8 / 791.7 | 62.6 / 51.9 | 133.2 / 97.8 | tie@33, tie@13, match, match, match |
| dsv4-qwen3.5-9b-unc-nomtp 32768 | 190.3 / 190.4 | 23.1 / 17.0 | 25.3 / 18.2 | match, match, match, match, match |
| llama3.2-3b-q5 32768 | 329.0 / 333.2 | 26.0 / 22.2 | 53.1 / 39.8 | match, match, match, match, match |
| gpt-oss-20b 32768 | 281.4 / 286.3 | 22.8 / 19.4 | 21.6 / 18.5 | match, match, match, tie@43, tie@3 |
| gpt-oss-20b 4096-gpu | 112.9 / 13.7 | 44.9 / 32.7 | 48.3 / 34.8 | match, match, match, match, tie@31 |

### Kernel shapes the patches touch (from the tensor list)

| Model | MUL_MAT weight types, k (0003 at 1 token) | MUL_MAT_ID expert types, k (0003 at 1 token, 0004 batches) | FLASH_ATTN_EXT head sizes, GQA | Graph-op self-test MUL_MAT+MUL_MAT_ID+FLASH_ATTN_EXT OK, patched / stock |
|---|---|---|---|---|
| lfm3-1.7b | Q4_K k=2048/7680, Q6_K k=2048/7680 | - | D128/128 gqa4 | 22/22 (all ops 69/76) / 22/22 (all ops 69/76) |
| qwen3-0.6b | BF16 k=1024/2048/3072 (stock path) | - | D128/128 gqa2 | 14/14 (all ops 44/44) / 14/14 (all ops 44/44) |
| qwen2.5-0.5b | F16 k=896/4864 (stock path) | - | D64/64 gqa7 | 12/12 (all ops 37/37) / 12/12 (all ops 37/37) |
| llama3.2-1b | Q8_0 k=2048/8192 | - | D64/64 gqa4 | 12/12 (all ops 34/34) / 12/12 (all ops 33/34) |
| llama3.2-3b | Q4_0 k=3072/8192, Q4_1 k=8192, Q6_K k=3072 | - | D128/128 gqa3 | 14/14 (all ops 36/36) / 14/14 (all ops 35/36) |
| phi3.5-mini | IQ4_XS k=3072/8192, Q6_K k=3072 | - | D96/96 gqa1 | 12/12 (all ops 36/36) / 12/12 (all ops 35/36) |
| llama3.1-8b | IQ2_S k=4096/14336, IQ3_S k=4096/14336, Q4_K k=4096, Q5_K k=4096 | - | D128/128 gqa4 | 18/18 (all ops 40/40) / 18/18 (all ops 40/40) |
| mistral7b | Q3_K k=4096, Q4_K k=4096/14336, Q5_K k=4096/14336, Q6_K k=4096 | - | D128/128 gqa4 | 20/20 (all ops 42/42) / 20/20 (all ops 42/42) |
| twil-8b | Q4_K k=4096/12800, Q6_K k=4096/12800 | - | D128/128 gqa4 | 16/16 (all ops 42/42) / 16/16 (all ops 42/42) |
| oxcoder-9b | Q4_K k=4096/12288, Q6_K k=4096/12288 | - | D256/256 gqa4 | 22/22 (all ops 90/96) / 22/22 (all ops 90/96) |
| omnicoder-2-9b | Q4_K k=4096/12288, Q6_K k=4096/12288 | - | D256/256 gqa4 | 22/22 (all ops 90/96) / 22/22 (all ops 90/96) |
| qwopus3.5-9b | Q4_K k=4096/12288, Q6_K k=4096/12288 | - | D256/256 gqa4 | 22/22 (all ops 90/96) / 22/22 (all ops 90/96) |
| dsv4-qwen3.5-9b | Q4_K k=4096/8192/12288, Q6_K k=4096/12288 | - | D256/256 gqa4 | 22/22 (all ops 90/96) / 22/22 (all ops 90/96) |
| dsv4-qwen3.5-9b-unc | Q4_K k=4096/12288, Q6_K k=4096/12288 | - | D256/256 gqa4 | 22/22 (all ops 90/96) / 22/22 (all ops 90/96) |
| defiant-fable-9b | BF16 k=4096 (stock path), Q4_K k=4096/8192/12288, Q6_K k=4096/12288 | - | D256/256 gqa4 | 22/22 (all ops 90/96) / 22/22 (all ops 90/96) |
| gemma-4-12b | Q4_K k=3840/4096/8192/15360, Q6_K k=3840/15360 | - | D256/256 gqa2; D512/512 gqa16 | 26/26 (all ops 79/79) / 26/26 (all ops 79/79) |
| qwen4-35b | BF16 k=2048 (stock path), F16 k=4 (stock path), Q4_K k=256/512/2048/4096/8192, Q6_K k=2048, Q8_0 k=256/512/2048/4096/8192 | IQ3_S k=2048, IQ4_XS k=2048, Q4_K k=512/2048 | D256/256 gqa8 (0006/0007) | 39/39, then a CUDA error on a replayed op (both builds) / 39/39, then a CUDA error on a replayed op (both builds) |
| olmoe-1b-7b | Q4_K k=2048, Q6_K k=2048 | Q4_K k=1024/2048, Q6_K k=1024 | D128/128 gqa1 | 16/16 (all ops 48/48) / 16/16 (all ops 48/48) |
| dsv4-qwen3.5-9b-unc-nomtp | Q4_K k=4096/12288, Q6_K k=4096/12288 | - | D256/256 gqa4 | 22/22 (all ops 90/96) / 22/22 (all ops 90/96) |
| llama3.2-3b-q5 | Q5_K k=3072/8192, Q6_K k=3072/8192 | - | D128/128 gqa3 | 16/16 (all ops 38/38) / 16/16 (all ops 38/38) |
| gpt-oss-20b | Q8_0 k=2880/4096 | MXFP4 k=2880 | D64/64 gqa8 | 18/18 (all ops 63/63) / 18/18 (all ops 63/63) |

Notes on the tables:

- The KV and Compute columns are the server's own buffer lines summed, including the MTP draft context where drafting is on (so they exceed the main-context terms of the formula for those models). Predicted is the formula below.
- "Peak" is the nvidia-smi maximum during the run minus the idle reading before the server started. "Pages" means the 16K prompt collapsed (18-19 tok/s, or no result after 300 s / the driver reset the context) and the process' shared GPU memory rose past its pinned host buffers: Windows had paged device memory. Where a run pages, the peak is the card's limit, not the footprint.
- Speed: patched and stock read prompts at the same speed on every dense model (within 1 percent): dense prompt work on Maxwell goes through dequantize + cuBLAS, which no patch changes. Generation after 16K is where the patches act: +13 to +36 percent on the quantized dense models without drafting (phi3.5 +13, llama3.2-1b/3b +16, mistral7b +17, llama3.1-8b +19, twil-8b +29, lfm3 +31, Qwen3.5 9B +35, gemma-4-12b +35), +3 to +5 percent with MTP drafting (dsv4-qwen3.5-9b, defiant-fable: the 2-3 token verify batches use the stock mat-vec path, and defiant-fable's BF16 output layer is not MMVQ). F16/BF16 models (qwen2.5-0.5b, qwen3-0.6b) gain 4 percent: those mat-vecs are not MMVQ and no patch touches them.
- Qwen4-35B: patched numbers are the serve command (experts in CUDA_Host, pinned by patch 0002); stock cannot place experts there, so its numbers are with `-cmoe` (pageable host memory), which also explains part of the prompt gap (re-measured 2026-12-15: 244 against 206 tok/s, 19 percent; before, 239 against 210).
- gpt-oss-20b fully on the GPU (10,949 MiB of weights, -c 4096) is the near-limit case: predicted 11,905 MiB against 11,910 free (idle 378 MiB at the first run), so the gate (+64 MiB) refuses it. It did load, but the card was within 230 MiB of full and prompt reading fell to 125 tok/s patched and 24 tok/s stock, against 257 / 297 tok/s with the experts in host memory: the refusal is right. Re-measured 2026-12-15 on the build with 0004 restricted (idle 824 / 537 MiB): 113 patched (271 MiB of shared GPU memory used, so it paged a little) and 14 stock, against 281 / 286 with the experts in host memory. With experts in CUDA_Host and a 4,096 MiB cache it fits at 64K (8,099 MiB peak). The `p8192-gpu` row is an earlier run whose 16K prompt did not fit its 8K context; only its footprint counts.
- Phi-3.5-mini has 32 KV heads of size 96 (no GQA): 384 KiB of KV per token, 12 GiB at 32K. It pages at 32K and 64K; at 20K (the largest context that fits) it runs normally. With `--fit off` the server allocated a 24 GiB KV buffer on the 12 GiB card without complaint; the 16K prompt then ran for 10 minutes and ended in "the launch timed out and was terminated" (TDR). The gate must catch this; the server does not.

## Output check (item 4)

Every dense model matches stock on all 5 prompts (first 50 tokens), with and without MTP drafting. Differences:

| Model | Prompt, token | Stock top 2 (top 3) | Patched | Verdict |
|---|---|---|---|---|
| qwen4-35b (MTP 2) | 0, 8 | " whether" 0.530, " if" 0.443 | " if" 0.528 | near-tie |
| qwen4-35b (MTP 2) | 1, 21 | " with" 0.345, " and" 0.322 (third "." 0.285) | "." 0.370 | DIFF under the rule: patched token is stock's third |
| qwen4-35b (MTP 2) | 3, 17 | "," 0.467, "." 0.413 | "." 0.453 | near-tie |
| qwen4-35b (MTP 2) | 4, 36 | " typeof" 0.483, " `" 0.434 | " `" 0.465 | near-tie |
| qwen4-35b (no drafting) | 2, 30 | " \n" 0.399, "\n" 0.328 | "\n" 0.407 | near-tie; prompts 0, 1, 3, 4 match |
| olmoe-1b-7b (both placements) | 0, 33 | "string" 0.510, "s" 0.460 | "s" 0.517 | near-tie |
| gpt-oss-20b (experts in host memory) | 3, 43 | " compute" 0.228, " sum" 0.216 | " sum" 0.234 | near-tie |
| gpt-oss-20b (experts in host memory) | 4, 3 | "We" 0.457, "The" 0.454 | "The" 0.460 | near-tie |
| gpt-oss-20b (all on the GPU) | 4, 31 | " a" 0.236, " code" 0.234 | " code" 0.238 | near-tie |
| olmoe-1b-7b (both placements) | 1, 13 | " by" 0.498, " until" 0.269 | " until" 0.409 | near-tie under the rule, but a 0.23 gap flipped |

The Qwen4 prompt 1 difference is reproducible (a second pair of runs gave the same tokens; each build matches itself) and appears only with MTP drafting: without drafting the same prompt matches stock. It is a three-way tie (0.345 / 0.322 / 0.285); the earlier tokens are computed in different batch shapes when the two builds accept different drafts, and patch 0007 serves the 2-3 token verify batches in the patched build. Under the rule as written it is a defect; it is not a kernel error (test-backend-ops passes the FLASH_ATTN_EXT decode cases at 1, 2 and 7 tokens and the replayed Qwen4 decode op). Raw probabilities: results/model-matrix/qwen4-35b/probe-p1-t21.txt.

The OLMoE prompt 1 flip passes the rule but is large: patch 0004 sends MoE prompt batches through MMQ, which quantizes the activations to q8_1, where stock on Maxwell uses dequantize + cuBLAS with f16/f32 activations. That is the same numeric path stock uses on Pascal and newer, but on Maxwell it is a change of numerics, not just of speed.

## Patch defects found

1. Patch 0004 (MMQ for MoE on Maxwell) made OLMoE prompt reading 36 percent slower: 491 against 766 tok/s with experts in host memory, 508 against 790 fully on the GPU; gpt-oss-20b 13 percent (257 against 297). Fixed 2026-12-15 (docs/phase3-notes.md, "Patch 0004 restricted"): Q2_K/Q4_K/Q5_K/Q6_K MMQ on Maxwell turns 1.5-2.7x slower than dequantize + cuBLAS once each expert gets many tokens, and OLMoE's -ub 2048 batches give 256 per expert; 0004 now uses MMQ only while tokens < k x n_experts (k 4 for Q2_K, 8 for Q4_K/Q5_K/Q6_K, 64 otherwise). Rerun: OLMoE 776 against 768 tok/s, gpt-oss 291 against 297 (292 with the same -cmoe placement), Qwen4 worst r46 0.0641 to 0.0608. Full matrix re-measure on the restricted build (2026-12-15, tables above): OLMoE 773 against 765 tok/s (794 / 792 fully on the GPU), gpt-oss-20b 281 against 286, Qwen4 244 against 206 (stock uses -cmoe); generation after 16K and the output check are unchanged (the same near-ties and the same Qwen4 DIFF@21). The earlier isolated numbers (mmid-perf.txt: Qwen4 expert matmuls slower with MMQ) were an artefact of the replayed ops: test_generic_op routes every token to experts 0-7, 512 tokens per expert. With random routing Qwen4's IQ3_S/IQ4_XS expert matmuls are 2-5x faster with MMQ at 128-2048 tokens. Decode (1 token) is faster with the patches on both (0003): 76-102 us against 94-122 us per OLMoE expert matmul.
2. The Qwen4 MTP output difference above (rule violation, three-way tie, drafting only).

No kernel miscompute: on the replayed graph ops of every model, every MUL_MAT, MUL_MAT_ID and FLASH_ATTN_EXT case passes on the patched build (table above). The other failures in those runs (CPY, FILL, GET_ROWS, SSM_CONV, GATED_DELTA_NET on recurrent-state views with random data producing NaN; a ROPE case 1e-10 over its limit; ARGSORT/TOP_K ties) are the same or stock-only on the stock build, so they come from replaying ops out of context, not from the patches. One replayed Qwen4 prompt attention op (8-token groups x 64, mask wider than K) ends in an illegal memory access on both builds, so the Qwen4 prompt attention (0006) is covered only by the built-in cases.

Not a patch issue but a gate case: DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED says `nextn_predict_layers = 1` but has no MTP tensors. With `--spec-type draft-mtp` both builds abort at load (`GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj")`). Without drafting it runs and matches.

## Footprint formula (item 6)

All sizes in MiB, from the GGUF header and the server arguments (tools/matrix/analyze.py, predict()):

    VRAM = W + KV + RS + CB + O + MTP + cache

- W, weights on the GPU: tensor bytes, minus the embedding tables read by GET_ROWS (token_embd, per_layer_token_embd; token_embd stays when the model has no output.weight and uses it as the output layer), minus the expert tensors when they are offloaded (-ot ...exps=CUDA_Host or -cmoe). Matches the server's CUDA0 model buffer exactly on all 21 models.
- KV (f16): sum over attention layers of n_kv_heads x (d_k + d_v) x 2 bytes x n_ctx_layer. Full-attention layers use ctx; SWA layers use min(ctx, pad256(window + ubatch)) (gpt-oss has no pattern key; llama.cpp makes every second layer SWA); hybrid models (full_attention_interval) have attention only on every n-th layer; Qwen4's compressed layers add ctx/ratio. MTP layers are not in the main context. Matches the KV buffer exactly on all models.
- RS (recurrent state, Qwen3.5/Qwen4 delta-net): n_recurrent x (time_step_rank x state^2 x 4 + (conv_kernel - 1) x (inner + 2 x groups x state) x 4). Exact without drafting; drafting adds about 8 percent (covered by the MTP term).
- CB, compute buffer: ub x ctx x 2 (the f16 mask) + ub x 4 x (c x ff + 2 x E x hc), with c = 4 dense, 6 MoE; ff = feed_forward_length, or expert_used x expert_ff for MoE; hc = hyper-connection count (Qwen4: 4, else 1); plus ub x ctx/ratio x 4 for an attention indexer (Qwen4). Upper bound: 0-80 MiB above the measured buffer.
- O, overhead outside the logged buffers (CUDA context, cuBLAS, the pool for f16 dequantized weights): 160 + 4 x (largest weight matrix elements, output and embeddings excluded) / 2^20, plus 192 for MoE when the expert matmuls do not use MMQ (stock, or `-cmoe` placement).
- MTP (draft-mtp): draft KV of the nextn layers + ub_d x ctx x 2 + ub_d x 4 x (c x ff + 2 x E x hc) + ub x E x hc x 4 (h_nextn) + 0.1 x RS + 256, with ub_d = --spec-draft-n-ubatch.
- cache: --moe-cache-mib.

Predicted minus measured peak over the 63 runs that fit (no paging, peak more than 400 MiB below the card's total; the 2026-12-15 re-measure of the three MoE models replaced 18 of them): -180 to +280 MiB, mean +78. The buffers the server reports are identical to the first measurement, but nvidia-smi peaks were 50 to 320 MiB higher on the patched MoE runs (desktop idle 650-980 MiB against 460-500 before, and the server's own dedicated memory read 70-165 MiB higher), so six patched MoE rows now sit 5 to 180 MiB over the prediction: gpt-oss-20b -180 / -125, olmoe -91 / -54, qwen4 -60 / -43. Before the re-measure the formula never under-predicted; with that spread the +64 MiB gate margin does not cover a run next to the card's limit, and a margin of 256 MiB would. The runs at the card's limit (gpt-oss-20b fully on the GPU) were +441 in the first run and now page. Worst over-prediction among the fitting runs: qwen4-35b patched at 64K (+280), gpt-oss-20b stock (+254), qwen4-35b stock (+225 to +203); smallest non-negative: qwen4-35b patched at 32K (+5). Every run that paged was predicted above the free VRAM (phi3.5 32K/64K, llama3.1-8b 64K, mistral7b 64K, twil-8b 64K: predicted 11,933-27,402 MiB against 11,358-11,488 free); every run predicted below the free VRAM ran without paging, including twil-8b at 32K (predicted 10,948, peak 10,865, about 600 MiB left).

## Proposed gate rules (per model class)

1. Card: compute capability 5.2 or 5.3 (unchanged). Pascal stays refused.
2. Header: refuse an architecture that is not in this matrix (validated: llama, qwen2, qwen3, qwen35, qwen4exp, phi3, granite, gemma4, lfm3, olmoe, gpt-oss) unless the owner opts in; drop MTP drafting with a message when nextn_predict_layers > 0 but no `nextn` tensors exist (the server would abort); warn when ctx exceeds the training context.
3. VRAM, all classes: predicted (formula above) + 64 MiB <= free VRAM at start. The formula's own slack is at least 27 MiB, so at least 91 MiB stays free. On failure print the largest ctx (dense) or --moe-cache-mib (MoE) that fits, computed with the same formula. For the current Qwen4 serve command at 64K this gives 11,242 + 64 = 11,306 MiB against 11,358 free: passes, as the fixed 5,450 + 128 rule did.
   - Dense, no MTP: W + KV + RS + CB + O.
   - Dense with MTP: add the MTP term (dsv4 at 64K: 8,836 predicted, 8,639 peak).
   - MoE with experts offloaded: W excludes experts, add the cache; the 192 MiB term when the placement is -cmoe.
   - Models whose KV dominates (no GQA, e.g. Phi-3.5: 384 KiB/token; Llama/Mistral 8B: 128 KiB/token) will be refused at 64K and admitted at a smaller ctx; the message should say so.
4. Kernel self-test per model: the cases for the model's own types and shapes, not Qwen4's. From the tensor list: MUL_MAT for each quantized weight type at n = 1 (patch 0003; F16/BF16/F32 weights skip it), MUL_MAT_ID for each expert type at n = 1 and at a prompt batch (0003, 0004), FLASH_ATTN_EXT at D 256 with GQA a multiple of 8 only (0006/0007; none of the other models dispatches there: Qwen3.5 has GQA 4, Gemma 4 GQA 2 at D 256 and D 512 at GQA 16, gpt-oss D 64 at GQA 8). MXFP4 (gpt-oss experts) goes through 0003 at 1 token and 0004 in batches and is not in the current gate's cases. The replay route used here (test-export-graph-ops + test-backend-ops --test-file, filtered to these three ops) works for every model and passes on all of them; the gate should filter to those ops because other replayed ops fail on stock too.
5. MoE other than Qwen4: patch 0004 is now restricted to the batches where MMQ wins (item 1 of the defects), so OLMoE and gpt-oss read prompts within 3 percent of stock; MoE models with other expert types are still unmeasured. Below about 32 tokens MMQ remains up to 1.4x (MXFP4 2.6x) slower on those two models.

## Not measured

- Qwen2.5-14B (not downloaded, see Models). A Mistral/Ministral model other than Mistral-7B v0.3 (Ministral 8B is the same llama graph).
- Prompts longer than 16K at 64K context (the KV and compute buffers are allocated at start, so the peak does not grow with the prompt; generation speed at 48K+ was measured for Qwen4 only in Phase 2).
- Other cards; a cold start after reboot.
