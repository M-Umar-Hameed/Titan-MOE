# Gate G0 report: Phase 0 baseline and profile

Date: 2026-12-13. Machine: GTX TITAN X (Maxwell, sm_52, 12 GB), i5-12500, 32 GB RAM. llama.cpp build 13171 (88405c1af). Model: Qwen4-35B-A3B UD-Q3_K_XL.

## Best stock configuration

```
llama-server -m Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf -c 65536 -fa on --parallel 1 --jinja
  -cmoe --moe-cache-mib 6464 --moe-cache-cpu-share 0 --cache-ram 0 -ub 2048
```

Measured on an idle PC (run s3-c6464, 2026-12-12):

| | Qwen4-35B stock best | 9B reference | Result |
|---|---|---|---|
| Model time per token, R = 4.6 | 0.091 s | 0.094 s | passes, 3% faster |
| Model time per token, R = 9.3 | 0.132 s | 0.127 s | fails, 4% slower |
| Cold 32K prompt reading | 194 tok/s | | |
| Generation after 32K | 19.7 tok/s | | |
| Minimum free RAM | 3.0 GB | | |

The parity gate does not pass yet: it needs both values at or below the 9B numbers. The token-bucket screen and replay tickets are therefore not run at this gate.

## Sweep summary

Worst-case model time (r46 / r93), lower is better. "Valid" means the server ran, the tool call worked, and the exactness check passed (near-ties allowed).

| Step | Setting | r46 / r93 | Valid | Kept |
|---|---|---|---|---|
| a | `--fit on`, no expert cache | 0.116 / 0.172 | yes | |
| b | expert cache 6464 MiB, CPU share 0 | 0.102 / 0.153 | yes | yes |
| b | `--fit` with cache 2560 | 0.110 / 0.160 | no (diff on prompt 4) | |
| b | `--fit` with cache 4608 | 0.198 / 0.262 | yes | |
| c | `-ub 2048` | 0.092 / 0.133 | yes | yes |
| c | `-ub 4096` | 0.507 / 0.970 | yes | |
| d | MTP draft depth 3 / 5 / 7 | 0.85-0.91 / 1.66-1.76 | | |
| d | n-gram draft (cache 6464) | out of VRAM | no | |
| d2 | MTP depth 5, cache 4608 | 0.134 / 0.169 | yes | |
| d2 | MTP depth 5, cache 3072 | 0.217 / 0.259 | yes | |
| d2 | n-gram, cache 4608 | 0.646 / 0.911 | yes | |
| d2 | DFlash drafter, cache 4608 | 1.076 / 1.963 | no (diff on prompt 4) | |
| e | load mode | skipped: pinned experts do not fit in 32 GB with the word table | | |
| f | control (step c again, idle PC) | 0.091 / 0.132 | yes | yes |
| f | KV cache q8_0 | 0.107 / 0.148 | yes | |
| f | 6 threads | 0.091 / 0.131 | yes | |
| f | 12 threads | 0.091 / 0.131 | yes | |
| f | `--cache-ram 2048` | 0.090 / 0.131 | yes | |

Thread count and `--cache-ram 2048` differ from the control by less than 1 percent, which is within run-to-run noise. `--cache-ram 2048` also costs about 1.8 GB of RAM (minimum free 1.3 GB against 3.1 GB). The stock best therefore keeps the defaults: no `-t`, `--cache-ram 0`.

Finding for Phase 1: speculative decoding does not help while the experts live in system RAM. Checking a draft of k tokens needs the union of the experts those tokens route to, so far more expert weights cross PCIe per accepted token than in plain generation. MTP accepted about 74 percent of drafts (mean length 4.5) and still made prompt reading about 13x slower at cache 6464 and generation no faster. DFlash accepted only 32 to 41 percent. Expert-aware draft checking (verify only drafts whose experts are already in VRAM) is a lead for later phases.

## Exactness record (step 0.5)

Five fixed prompts at temperature 0, first 50 tokens compared against the step a baseline. Every lossless setting kept in the stock best matches or ties:

| Run | Prompt 0 | Prompt 1 | Prompt 2 | Prompt 3 | Prompt 4 |
|---|---|---|---|---|---|
| s3-c6464 (stock best) | tie at 45 | tie at 28 | tie at 4 | match | match |
| KV q8_0 | match | match | tie at 4 | tie at 20 | tie at 41 |

Manual review of every tie: the baseline's top two candidates were within 0.08 of each other in each case, and the new run picked the second one.

- Prompt 0, token 45: " indexing" 0.34 against " negative" 0.30, after "note edge cases like".
- Prompt 1, token 28: `")` 0.46 against `"` 0.38, after "mutex (short for \"mutual exclusion".
- Prompt 2, token 4: " for" 0.53 against " a" 0.47, after "The user is asking".
- Prompt 3, token 20 (KV q8_0 only): " Provide" 0.45 against " I" 0.40.
- Prompt 4, token 41 (KV q8_0 only): "Method" 0.39 against "1" 0.38.

All are genuine near-ties under the owner's ruling of 2026-12-12. Two settings produced a real difference (prompt 4, token 13): `--fit` with cache 2560 and the DFlash drafter. Neither is part of the stock best.

## Profile of the stock best (step 0.7)

Method: llama-server under nvprof (CUDA 12.9 CUPTI), one 9,508-token prompt read and one 400-token generation, split by the idle gap between them. The profiler did not slow the run: 225 tok/s prompt reading and 21.1 tok/s generation under the profiler against 243 / 19.7 without it. The scripts and traces are in results\profile\ (profile-server.sh, analyze2.py, server.nvvp).

### Generation (47 ms per token)

| Share of wall time | What |
|---|---|
| 35% | GPU idle: CPU-side work between kernels. About 2,350 kernel launches per token, so launch and synchronisation overhead alone is in the order of 10 ms per token. |
| 43% | Quantized matrix-vector products (`mul_mat_vec_q`, all types: Q8_0, IQ3_S, Q4_K, Q6_K output head, IQ4_XS). Trunk and experts together; the trace does not separate them. |
| 7% | Recurrent and MoE routing kernels (gated delta net, top-k). |
| 12% | Other small kernels (activation quantization to Q8_1, elementwise, f32/bf16 mat-vec). |
| 3% | Expert upload (6.5 GiB over 400 tokens). |

### Prompt reading (225 tok/s at 9.5K tokens)

| Share of wall time | What |
|---|---|
| 45% | Dequantize to F32, then cuBLAS FP32 GEMM. Maxwell has no `dp4a`, so llama.cpp's quantized GEMM (MMQ) path is off and every large-batch product goes through F32. |
| 21% | GPU idle (CPU-side work, lazy word-table reads). |
| 14% | Expert upload: 58 GiB at about 9.4 GiB/s. Uploads and compute do not overlap at all (busy union equals kernel time plus copy time). |
| 10% | Attention and recurrent kernels (flash attention 6.7%, gated delta net 3%). |
| 10% | Other kernels. |

### Order of the kernel work

At R = 4.6, generation is about 68 percent of the model time; at R = 9.3 it is about half. The order that follows from the profile:

1. Generation launch overhead and GPU idle time (35%): CUDA graphs or a fused expert dispatch so a token is a few launches, not 2,350. This is scheduling, not a kernel.
2. Quantized matrix-vector product for Maxwell (43% of generation): the kernel the design expected for step 1.4.
3. Prompt reading: replace dequantize plus FP32 GEMM (45%) with a quantized GEMM that does not need `dp4a`.
4. Overlap expert upload with compute during prompt reading (14%).

Step 1.4 says to start with the top item of the profile. The top item is launch overhead, which is part 2 of the module (scheduling), not a kernel. Step 1.2's micro-benchmark will show how close the stock mat-vec kernel already is to the card's 336 GB/s; that decides whether item 2 or item 1 comes first.

## Not done at this gate

- Step 0.6 (harness cache audit): the tool is in audit\; its follow-up harness ticket is still to be filed.
- The token-bucket screen and replay tickets: they wait for the parity gate to pass.
