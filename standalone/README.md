# titan-moe standalone: Qwen4-35B-A3B on old NVIDIA GPUs

llama.cpp (pinned 88405c1af) with patches 0001-0007 (patches\), serving Qwen4-35B-A3B over an OpenAI-compatible API on 127.0.0.1:8080.

## Requirements

- Windows 10/11, 64-bit.
- NVIDIA driver recent enough for CUDA 12.9 (the CUDA runtime DLLs ship in bin\; no CUDA toolkit needed to run).
- Node.js 18 or newer on PATH (runs the start-up gate and the benchmarks).
- GPU with 12 GB VRAM, about 11.3 GB free (the default MoE cache needs 5632 + 5450 + 128 MiB). Less VRAM: pass a smaller --moe-cache-mib (the gate prints the largest value that fits).
- RAM: 32 GB. The experts (about 17 GB) are pinned in host memory; minimum free RAM seen was 274 MB with the serve command.
- Model: Qwen4-35B-A3B, Unsloth UD-Q3_K_XL GGUF, two files (Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf and -00002-of-00002.gguf), kept in the same folder. Search for "unsloth Qwen4-35B-A3B GGUF" on Hugging Face.

## Binaries

bin\ (not in git) holds llama-server.exe, test-backend-ops.exe and their DLLs, built for compute capability 5.0, 5.2, 6.0 and 6.1. To make it:

1. Run ..\build.cmd once (clones llama.cpp at the pin and applies the patches; needs VS 2022 Build Tools, CUDA 12.9, CMake, Ninja).
2. Run dist.cmd (builds into src\llama.cpp\build-dist, copies the binaries, the CUDA runtime DLLs, gate.mjs and the bench scripts here).

## Start

    set TITAN_MODEL=D:\models\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
    serve.cmd

TITAN_MODEL is the first shard (default: F:\ai-models\qwen4-35b-a3b\...). Extra arguments go to the gate and the server (the last --moe-cache-mib wins). The server is ready when http://127.0.0.1:8080/health returns ok; the API is /v1/chat/completions, model name qwen4-35b-a3b.

## What the gate checks (about 1.7 s, runs before the server)

1. Card: compute capability 5.2 or 5.3. Failure: "<card> has compute capability X; this build is for 5.2 (Maxwell). Build for your card first (DESIGN 2h)."
2. VRAM: --moe-cache-mib + 5450 MiB + 128 MiB margin must fit in free VRAM, because past the free memory Windows pages device memory and generation drops to about 20 tok/s. Failure: "--moe-cache-mib N needs M MiB of VRAM, F MiB is free (U MiB in use by other programs). Use --moe-cache-mib K or less, or close programs that use the GPU." The 5450 figure holds for the default -c 65536, -ub 2048 and MTP 2 settings.
3. Self-test: the patched kernels against the CPU reference with test-backend-ops (17 cases: mat-vec, MoE mat-vec and MMQ, head-size-256 attention). Failure: "<op> kernels differ from the CPU reference or did not run" followed by the test output.

## Other cards (cc 5.0, 6.0, 6.1)

Patches 0001-0007 compile cleanly for 50, 52, 60 and 61, but only cc 5.2 (GTX TITAN X) has been run. The new kernels (patches 0003, 0004, 0006, 0007) dispatch only below cc 6.0, so Pascal cards (6.0, 6.1) run the stock llama.cpp paths except where upstream already enables them, and the gains below do not apply to them. The gate accepts only cc 5.2 and 5.3, so on any other card it stops at check 1. Using another card means editing the regex in gate.mjs, and the result is unverified: run the self-test and the benchmarks first, and tune --moe-cache-mib to the card's VRAM.

## Benchmarks

With the server running (they write JSON to ..\results\; they read example source from the git history of G:/Github/tickets at 71bcd15, so they need that repository):

    node bench\code-gen.mjs --label mine
    node bench\agent-turns.mjs --label mine

Self-test alone: set TITAN_TBO=bin\test-backend-ops.exe, then node gate.mjs --moe-cache-mib 5632.

## Measured on the GTX TITAN X (Maxwell, sm_52, 12 GB), i5-12500, 32 GB RAM

From docs\G1-report.md and docs\phase2-notes.md:

- Model time per generated token, worst r46 / r93: stock best 0.0911 / 0.1318, patches 0001-0007 (s12) 0.0660 / 0.0936, with MTP depth 2 and cache 5632 (s15) 0.0641 / 0.0949.
- Generation without drafting (s12): 28.8 / 27.4 / 25.9 / 24.4 tok/s at 4K / 16K / 32K / 48K. With MTP 2 (s15): 32.2 / 34.2 / 33.2 / 29.0 tok/s.
- Prompt reading (s12): cold 32K 231 tok/s, warm +700 170 tok/s, warm +3600 178 tok/s. With MTP 2 (s15): cold 32K 211, warm +700 151, warm +3600 161.
- Coding generation (code-gen geomean): 29.11 tok/s base, 34.17 with MTP 2 (34.91 with the gate in the serve command).
- Peak VRAM 11,943 MiB; minimum free RAM 274 MB.
- 15-ticket replay (hidden tests): titan 0001-0007 8 of 15 in 219.7 min; with MTP 2 7 of 15 in 178.2 min; OxCoder-9B 6 of 15 in 965.1 min; OmniCoder-2-9B 6 of 15 in 1103.4 min.
- Answers match the stock build under the near-tie rule (G1-report.md section 3). With drafting, temperature-0 output is not bit-reproducible run to run.
- Not measured: cc 5.0, 6.0 and 6.1 runs; an 8-hour soak; a cold start after a reboot.
