# Phase 1 notes

## 1.1 Source build (2026-12-13)

build.cmd builds src\llama.cpp at 88405c1af. Stock best config on the source build: worst model time 0.0935 s (R 4.6) and 0.134 s (R 9.3), against 0.091 / 0.132 for the prebuilt build 13171. Within the 5 percent limit; exactness pattern identical (ties at 45, 28, 4).

## 1.2 Kernel micro-benchmark

Method: test-export-graph-ops exports every op of the Qwen4 graph at real shapes (results\micro\qwen4-ops.txt, 241 unique ops); test-backend-ops runs them on CUDA0 in test mode (CPU reference) and perf mode. Commands: see results\build-tbo.cmd and results\micro\.

- Correctness: all 38 MUL_MAT / MUL_MAT_ID cases pass. The full op list crashes after FLASH_ATTN_EXT node_528 with an illegal memory access in the synthetic test; not seen in real runs.
- Reachable bandwidth: a plain F32 copy runs at 191 GB/s (57 percent of the 336 GB/s spec; the card also drives the display).
- Batch-1 mat-vec, large trunk matrices (Q8_0 / BF16, 2048 x 8192 and up): 126 to 139 GB/s, about 70 percent of the reachable 191 GB/s. Output head (Q6_K, 2048 x 248320): 97 GB/s.
- Batch-1 mat-vec, small matrices (2048 x 512 Q8_0, experts): 14 us per call, 15 to 22 percent of spec. Latency-bound, not bandwidth-bound. A trivial op costs about 5 us.
- Batch 2048 (prompt): cuBLAS FP32 GEMM after dequantize, about 3.2 TFLOPS on the largest trunk matrix (about half the FP32 peak).

The decode graph has 3,213 compute nodes per token. Maxwell gets the GENERIC mat-vec parameters and a byte-wise software dp4a.

## Scheduling findings

1. CUDA graphs are disabled for every card below Volta (ggml-cuda.cu, ggml_cuda_graph_set_enabled). patches\0001 allows them from cc 5.0. Result on the stock best config: generation 19.7 to 20.9 tok/s, worst model time 0.0879 / 0.128 (R 4.6 / 9.3). Exactness unchanged. The 9B gate is 0.094 / 0.127, so R 9.3 is now 1 percent off.
2. The decode graph has 42 splits, one per layer, because each layer's moe_cache.slot_map is an input set by the CPU after it reads that layer's routing. Every token therefore makes 40 GPU-to-CPU-to-GPU round trips, each of which drains the GPU and breaks the CUDA graph. This matches the 35 percent GPU idle time in generation (about 17 ms per token, about 0.4 ms per round trip).

## Proposed order

1. Remove the per-layer round trip: keep the expert-cache directory on the GPU so the slot map is computed there, and only fall back to the host for misses (or prefetch the next layer's likely experts from the current hidden state). This is a change to the cache scheduling in part 2 of the module.
2. Maxwell mat-vec kernel for small matrices (fewer, fatter launches; fused gate+up for the 8 active experts).
3. Prompt reading: fused dequantize in the GEMM, then overlapped expert upload.

## Removing the per-layer round trip (2026-12-13)

Owner ruling of 2026-12-13: test freely, discuss results later. Measurements that led here:

- With patch 0001, generation still had 40 gaps of 100 to 400 us per token (7 ms per token, about 175 us each). Inside them: cudaGraphLaunch 99 us (WDDM), cudaStreamSynchronize 38 us, three cudaMemcpyAsync about 12 us each. The cost is fixed overhead per stop, so making a stop cheaper (option C) has little to give.
- Upstream already has an in-graph lookup: for ubatches of up to 8 tokens the cache assigns slots and fills misses with GPU kernels, reading missing experts straight from pinned host memory. It switches on only when the experts are in the device's host buffer type (CUDA_Host). With mmap they never are, and `-lm none` would also pin the 11 GB word table (26 GB in total, more than this machine has).
- Patch 0002 lets `-ot` name host buffer types and keeps an explicit host-buffer override under mmap. With `-ot "\.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA_Host"` the experts (15.4 GB) are pinned while the word table stays mapped and lazy. The decode graph drops from 42 splits to 2.

Result (run s6-pinned-c6464, sweep6.log): worst model time 0.0856 s (R 4.6) and 0.1262 s (R 9.3), against the 9B gate 0.094 / 0.127. The parity gate passes. Cold 4K / 32K generation 25.1 / 22.1 tok/s, prompt reading unchanged (196 tok/s at 32K: ubatches above 8 tokens still use the old path). Exactness unchanged. Free RAM drops to almost zero while the server runs; the word table pages, and the speed still improves.

Profiling note: nvprof slows the in-graph mode by orders of magnitude (the prompt did not finish in 7 minutes), and nsys needs `--cuda-graph-trace=node`. Use server timings for this mode.

Token-bucket screen with this config: passed, 6 turns, 66 s (OxCoder-9B: 7 turns, 164 s).

Serve command: planner\serve-qwen4-35b.cmd.

## 3-ticket replay (2026-12-13)

Qwen4-35B-A3B on the pinned-experts serve command, worker lane local-oxcoder-9b (relay config unchanged), Sonnet plans and reviews. Hidden-test score against the same tickets from the 15-ticket bakeoff:

| Ticket | titan qwen4-35b | OxCoder-9B | OmniCoder-2-9B |
|---|---|---|---|
| 8a3190e4 | pass, 2 rounds, 44.0 min | pass, 1 round, 10.7 min | pass, 1 round, 9.3 min |
| 34c479e3 | pass (harness rejected: gate, files outside plan), 2 rounds, 53.8 min | pass, 33.0 min | pass, 34.9 min |
| 0c9a113c | fail (tsc 2 errors, tests pass), 16.7 min | fail (tsc 2), 8.3 min | pass, 28.0 min |
| Total | 2/3, 114.5 min | 2/3, 52.0 min | 3/3, 72.2 min |

Minutes exclude 171 min of planner retries on 8a3190e4 (13 "failed plan" results from the Sonnet planner, before the worker ever ran; infrastructure, not the model under test). Probe reply came back empty with model=qwen4-35b-a3b but the lane worked.

Reading: on these 3 tickets the 35B is not better than the 9B workers and takes about 2x the wall time. Its round-1 work phases were 17, 35 and 14 min against 8-10, 32 and 7 min for OxCoder. Three tickets is too small a sample to rank quality; speed is the clear gap.

## Maxwell mat-vec: one warp per row (2026-12-13, patch 0003)

Decode profile (nsys, cold-cache window, results\profile\decode_kern2.py): about 2,800 kernels per token; the batch-1 mat-vecs of the experts (IQ3_S gate/up, Q4_K down, IQ4_XS) took about 10 ms per token at 85 to 100 GB/s. Cause: Maxwell gets the GENERIC parameters, 4 warps split one row's K. On K = 2048 IQ3_S half the threads have no block to work on, and on the K = 512 Q4_K down matrix three of four warps sit idle (the small_k path adds rows but keeps the split). Small IQ types also have small_k switched off on pre-Volta cards.

Patch 0003: on the GENERIC table at batch 1, each warp owns 4 rows and walks the whole K itself; no shared-memory reduction. Each lane plays the lanes of the 4 stock warps in turn and adds their partial sums in the stock order, so results are bit-identical to the stock kernel. Rows past the end of a matrix re-read the last row and are not written.

Micro-benchmark (test-backend-ops perf on the Qwen4 shapes under nvprof, kernel mean, results\micro\bench-mv.sh; absolute times run about 1.4x the in-model times):

| Kernel | stock | patch 0003 |
|---|---|---|
| IQ3_S experts gate/up, 512 x 2048 x 8 | 61.9 us | 46.7 us |
| IQ4_XS experts | 49.6 us | 28.5 us |
| Q4_K experts down, 2048 x 512 x 8 | 65.1 us | 40.4 us |
| Q6_K output head | 3,972 us | 2,640 us |
| Q8_0 small trunk (mixed shapes) | 16.0 us | 15.0 us |

test-backend-ops test on all MUL_MAT / MUL_MAT_ID cases of the Qwen4 op list: 39 OK, 0 FAIL.

Sweep (sweep7.log, run s7-mmvq-warprows4-exact against s6-pinned-c6464):

| | s6 (0001+0002) | s7 (+0003) |
|---|---|---|
| worst model time r46 / r93 | 0.0856 / 0.1262 | 0.0809 / 0.1209 |
| gen tok/s at 4K / 16K / 32K / 48K | 25.1 / 23.7 / 22.1 / 20.1 | 27.9 / 26.1 / 24.1 / 22.2 |
| warm +700 / +3600 prompt tok/s | 116 / 150 | 118 / 153 |
| exactness | tie@45, tie@28, tie@4, match, match | same; all 320 tokens and top logprobs identical to s6 |

The worst case is now set by the warm +700 turn (118 tok/s prompt): at R 4.6 prompt reading is about half of the model time.

Rejected variants (same day):

- 2 warps per block, block-wide K split (like Pascal): IQ3_S 51 us, IQ4_XS 39 us, Q4_K 68 us (micro). Superseded.
- 2 warps x 4 rows per block, K split: IQ3_S 44 us, Q4_K 68 us. Superseded.
- One warp per row with its own summation order (4 rows per warp): fastest (gen 31.3 tok/s quick check, sweep r46 / r93 0.0801 / 0.1197) but prompt 4 flipped at token 13 (" shown" 0.645 against "." 0.354 in the reference; s6 already had 0.606). Not a near-tie by the G0 rule (top prob >= 0.6), so rejected for the exact variant, which costs about 1 percent.
- Warp rows 2 / 8 per warp: quick decode 30.9 / 29.3 tok/s against 31.3 for 4.
- Keeping the 4 virtual-warp partial sums unrolled in registers: 7.4K-line kernel for IQ3_S, no faster than stock (63 us). The patch loops the virtual warps instead.

Profiling notes: nsys with --delay, --capture-range=cudaProfilerApi or launch/start segfaults or drops records here (CUPTI buffers cap at about 96K kernel records); capture from launch with a short --duration instead (results\profile\nsys-steady.sh). nsys also segfaults on test-backend-ops; nvprof works there with GGML_CUDA_DISABLE_GRAPHS=1.

## Prompt reading: MMQ for the experts on Maxwell (2026-12-13, patch 0004)

Warm-turn probe (results\prompt\warm.py, run.sh): cache a base prompt, then send base + 700 tokens. At a 4K base the +700 turn took 4.22 s (166 tok/s); at a 32K base 5.98 s, so about 1.75 s of the sweep's warm turn is attention over the 32K context. nvprof of the 4K-base turn (prof-4k.nvvp, an.py): wall 4.30 s, kernels 3.04 s, uploads 0.68 s (7.8 GiB, no overlap), about 0.7 s idle. The experts dominate: every expert with more than 8 tokens is dequantized to F32 and multiplied with cuBLAS one at a time (sgemm_32x32 0.61 s for 10.8K calls, dequantize IQ3_S / Q4_K / IQ4_XS 0.69 s), plus a host sync per MUL_MAT_ID to sort the ids.

Upstream already routes MoE batches through MMQ on Pascal without dp4a ("faster even without native dp4a", TODO for older cards). The pascal_older MMQ config compiles for sm_52 with the software dp4a. Patch 0004 lowers that gate to cc 5.0, only for MUL_MAT_ID; dense matmuls keep dequantize + cuBLAS. MMQ quantizes the activations to Q8_1 like the batch-1 mat-vec already does in generation.

- Warm probe at 4K base: +700 turn 4.22 s to 3.33 s (166 to 210 tok/s); cold 4K 258 to 270 tok/s.
- test-backend-ops test: Qwen4 op list MUL_MAT / MUL_MAT_ID all OK (same set as before; the run still segfaults at exit), built-in MUL_MAT_ID 1520 OK, 0 FAIL.

Sweep (sweep7.log, run s8-mmq-maxwell against s7):

| | s7 (0001-0003) | s8 (+0004) |
|---|---|---|
| worst model time r46 / r93 | 0.0809 / 0.1209 | 0.0744 / 0.1075 |
| cold prompt tok/s 4K / 16K / 32K / 48K | 246 / 224 / 198 / 178 | 262 / 238 / 209 / 187 |
| warm +700 / +3600 prompt tok/s | 118 / 153 | 142 / 159 |
| gen tok/s at 4K / 32K | 27.9 / 24.1 | 27.8 / 24.2 |
| exactness | tie@45, tie@28, tie@4, match, match | tie@45, match, tie@4, tie@20, match |

Exactness: prompt 1 now matches; prompt 3 ties at token 20, the near-tie already recorded in G0 for KV q8_0 (" Provide" 0.45 against " I" 0.40 in the reference). Allowed by the G0 rule. Worst r46 8 percent better, r93 11 percent. Kept.

## Prompt reading: cache copies before uploads (2026-12-13, patch 0005)

nvprof of the 4K-base +700 turn with patch 0004 (prof-mmq-4k.nvvp): wall 3.41 s, kernels 2.43 s (MMQ experts 1.01 s, cuBLAS trunk 0.54 s, flash attention 0.23 s), uploads 0.68 s at 12.2 GB/s (PCIe 3 x16 limit), idle 0.43 s. results\prompt\gaps.py sorts the idle gaps by what precedes them: 0.28 s of the 0.43 s sat between an upload and a copy from the MoE cache or the reverse (7,800 switches per ubatch, about 35 us each). sched_copy_experts walked each run of used experts and alternated cache copies (device to device) with uploads.

Patch 0005 issues all the cache copies of a weight first and the uploads after, in one batch. Same bytes to the same places, so the results are bit-identical.

- Warm probe at 4K base: +700 turn 3.33 s to 3.12 s (224 tok/s); cold 4K 270 to 278 tok/s.

Sweep (run s9-copies-grouped against s8):

| | s8 (0001-0004) | s9 (+0005) |
|---|---|---|
| worst model time r46 / r93 | 0.0744 / 0.1075 | 0.0724 / 0.1036 |
| cold prompt tok/s 4K / 16K / 32K / 48K | 262 / 238 / 209 / 187 | 273 / 247 / 216 / 192 |
| warm +700 / +3600 prompt tok/s | 142 / 159 | 151 / 163 |
| exactness | tie@45, match, tie@4, tie@20, match | same |

Kept (r46 2.7 percent, r93 3.6 percent better).

Rejected the same day: flash-attention tile configs for head size 256 at 32K context x 700 tokens (test-backend-ops perf, local case kv=32768, nb=700; stock 160 ms per layer, 2.34 TFLOPS). 512 threads 249 ms, 128 threads x 4 blocks 305 ms, 16 columns per block 221 ms; nbatch_fa 64 or nbatch_K 128 at 32 columns exceed the 48 KiB shared memory and do not build.

## Rejected: prefetching the next experts of a layer on a second stream (2026-12-13)

Each MoE layer of a large batch is three splits (gate, up, down), each uploading its misses (about 60 percent of the experts) and then computing; uploads and compute never overlap. Tried: a 144 MiB staging buffer and a second CUDA stream; at the gate split the up misses are uploaded into staging while gate computes, then copied device to device into the up weight copy at the up split, and the same for down (results\rejected\prefetch-staging-full.diff).

- Issued directly from the copy callback: no gain (3.14 s against 3.12 s at 4K base). nvprof shows the prefetch copies ran before the split's kernels, not beside them: the GPU took the two streams' commands in submission order, and the compute was submitted after the callback.
- Issued from a thread that waits for the split's uploads, then syncs its own stream (which flushes the WDDM batch): 2.94 s at 4K base (5.6 percent).
- Sweep s10-prefetch: worst r46 / r93 0.0714 / 0.1015 against 0.0724 / 0.1036 (1.4 / 2.0 percent), warm +700 151 to 156 tok/s, gen at 4K 28.0 to 27.7, exactness unchanged. Below the 2 percent bar on r46 and it costs 144 MiB of VRAM (peak 11,939 of 12,288 MiB). Rejected.

## State after this step

Kept: patches 0004 (MMQ for MoE on Maxwell) and 0005 (cache copies before uploads). Worst model time 0.0809 / 0.1209 to 0.0724 / 0.1036 (r46 10.5 percent, r93 14.3 percent better); warm +700 prompt 118 to 151 tok/s; cold 32K prompt 198 to 216 tok/s; generation unchanged (27.9 to 28.0 at 4K).

Where the +700 turn at 32K now goes (about 4.6 s): flash attention over 32K about 1.6 s (tile kernel, 2.3 TFLOPS, shared memory bound at head size 256), MMQ experts about 1.0 s, cuBLAS trunk about 0.55 s, uploads 0.68 s at the PCIe limit, the rest small kernels and idle.

## Prompt attention: Maxwell flash-attention kernel for head size 256 (2026-12-13, patch 0006)

New kernel ggml-cuda\fattn-maxwell.cu, called from the tile entry point for cc < 6.0, head size 256, F16 K/V, a mask without a head dimension, GQA ratio a multiple of 8, no sinks / ALiBi / softcap, and 8 or more query tokens. Everything else (decode included) still runs the stock tile kernel. A block takes 64 Q columns (8 tokens x the 8 Q heads of one K/V head) and walks the KV cache in chunks of 64 rows; it uses launch_fattn, so KV splitting, the mask scan and the combine step are the stock ones.

- KQ: 4x4 FP32 register tile per thread over Q^T / K^T stages of 64 dims (K converted to F32 once per stage).
- Softmax per chunk in registers, column maxima across the block through shared memory; the VKQ threads track the same maxima for their own columns.
- VKQ: 8 columns x 8 values per thread over V stages of 32 rows.
- The next stage's global loads go to registers while the current stage is computed; 48 KiB shared memory, 1 block (8 warps, about 200 registers) per SM.

What mattered (test-backend-ops perf, kv 32768 x 700 tokens, stock 161.7 ms):

| Step | ms |
|---|---|
| first version: 2 blocks per SM, 128 registers, no prefetch | 144.6 |
| KQ lane layout with 2 distinct addresses per 4 lanes (LDS.128 measured about 2x cheaper than 4 distinct) | 142.8 |
| 1 block per SM, no register cap (the KQ loop gets pipelined) | 134.8 |
| register prefetch of the next stage | 123.7 |
| 64-dim KQ / 32-row V stages (26 to 15 barriers per chunk), inner loops unrolled 16 / 8 (full unroll overflows the instruction cache: 170 ms) | 120.5 |

Rejected on the way: the same VKQ lane-pair layout gave nothing (123.3 against 123.7); prefetch at 2 blocks per SM spilled (147.6). Isolated loop tests (scratch programs): pure FFMA reaches 6.4 TFLOPS under the 175 W cap; the VKQ loop alone 4.4 TFLOPS, 5.8 without its V loads, so shared memory is the remaining limit. cuBLAS F32 GEMM reaches 3.2 TFLOPS on this card; the new kernel does 3.1 on the 32K x 700 case.

Per shape (us per run, stock / new): 4K x 8: 273 / 197; 4K x 700: 20,319 / 14,114; 4K x 2048: 58,544 / 42,014; 32K x 64: 14,498 / 10,024; 32K x 700: 161,724 / 122,442; 32K x 2048: 473,955 / 387,711. Decode (1 token) unchanged: 561 us at 32K.

test-backend-ops test -o FLASH_ATTN_EXT -p hsk=256: 204/204 OK, including new Qwen4 cases (2 K/V heads, GQA 8, kv 512 / 2048, 7 to 700 tokens) added to the patch.

Sweep (run s11-fa-maxwell against s9):

| | s9 (0001-0005) | s11 (+0006) |
|---|---|---|
| worst model time r46 / r93 | 0.0724 / 0.1036 | 0.0683 / 0.0960 |
| cold prompt tok/s 4K / 16K / 32K / 48K | 272 / 247 / 216 / 192 | 277 / 259 / 231 / 208 |
| warm +700 / +3600 prompt tok/s | 151 / 163 | 170 / 178 |
| gen tok/s at 4K / 32K | 28.0 / 23.6 | 28.6 / 24.7 |
| exactness | tie@45, match, tie@4, tie@20, match | match, match, tie@4, match, tie@41 |

New tie: prompt 5 token 41, reference "Method" 0.390 against "1" 0.382, the new token is the reference's second; allowed by the G0 rule. Kept (r46 5.6 percent, r93 7.3 percent better).

### Review of patch 0006 (2026-12-13)

Independent review found no Critical or Important defects. 16 extra test-backend-ops cases (multiple sequences, GQA 16 and 24, 3 KV heads, permuted Q/K/V, padded masks, large logits, fully masked rows with mask-scan truncation) passed, the nsys trace confirmed the new kernel, the combine and the mask scan ran, and compute-sanitizer memcheck/racecheck reported 0 errors. Minor, left as is: load_KQ/load_V read K/V 16 bytes at a time while launch_fattn only checks 4-byte row strides; real 256-wide F16 caches have 512-byte multiples, so it cannot trigger in this model. Unrelated finding: the existing Q-head-padding test cases (65/67, pad 3) trip the ggml.c:5535 stride assert, which likely explains the crash of the unfiltered test-backend-ops run.

## Decode attention: Maxwell kernel for 1 to 7 tokens (2026-12-13, patch 0007)

Decode used the stock tile kernel: 548.6 us per attention layer at 32K (test-backend-ops perf, 2 K/V heads, GQA 8), about 120 GB/s on 64 MiB of K/V. The reachable floor is about 351 us at 191 GB/s.

New kernel flash_attn_maxwell_d256_dec in fattn-maxwell.cu, behind the 0006 entry point for fewer than 8 query tokens (same conditions: head size 256, F16 K/V, GQA multiple of 8, a mask without a head dimension, no sinks / ALiBi / softcap, KV length a multiple of 256). The dispatch now also requires 16-byte strides on Q/K/V for both kernels (the minor item from the 0006 review).

- A block takes one token and the 8 Q heads of one K/V head, so every K/V row is read once for 8 heads. 4 warps, 2 blocks per SM; launch_fattn splits the KV cache across blocks and combines them with the stock kernel.
- A lane holds 8 of the 256 dims: one 16-byte load per K or V row, Q for 8 heads and 8 x 8 accumulators in registers.
- Each warp walks its own 32-row tiles with its own softmax state, so the main loop has no block barriers. The KQ dot products are summed across the warp with 9 shuffles per row (the lanes halve the heads they carry at each step). The tile softmax runs with lane = row, and the warps combine through shared memory at the end.

Micro (us per run, stock / new): kv 4096: 88.1 / 77.0; kv 32768: 548.6 / 354.0 (190 GB/s, at the copy limit).

test-backend-ops test -o FLASH_ATTN_EXT -p hsk=256: 228/228 OK. 23 new cases were added to the patch: GQA 8 and 16, kv 256 / 768 / 4096 / 32768, 1, 2 and 7 tokens, 3 K/V heads, 2 sequences (mask scan path), permuted Q/K/V, large logits. The random mask has fully masked 128-column blocks.

Sweep (run s12-fa-decode against s11):

| | s11 (0001-0006) | s12 (+0007) |
|---|---|---|
| worst model time r46 / r93 | 0.0683 / 0.0960 | 0.0660 / 0.0936 |
| gen tok/s at 4K / 16K / 32K / 48K | 28.6 / 26.7 / 24.7 / 22.7 | 28.8 / 27.4 / 25.9 / 24.4 |
| warm +700 / +3600 gen tok/s | 24.2 / 23.9 | 25.7 / 25.3 |
| cold prompt tok/s 32K, warm +700 prompt | 231 / 170 | 231 / 170 |
| exactness | match, match, tie@4, match, tie@41 | match, match, tie@4, tie@20, tie@41 |

Prompt 4 token 20 is the known G0 near-tie (reference " Provide" 0.45 against " I" 0.40, also seen in s8 / s9); allowed. Kept: r46 3.4 percent better, gen 4.9 percent at 32K and 7.4 percent at 48K.

Not done: keeping Q resident in the 0006 prompt kernel. A block's Q tile is 64 columns x 256 dims (64 KiB F32, 32 KiB F16); with the 16 KiB K stage and the 16 KiB P buffer it exceeds the 48 KiB of shared memory, and it does not fit in registers either.

build.cmd: the per-patch reverse check failed once 0007 edited a file created by 0006. It now finds the last patch that reverse-applies and applies only the ones after it.

## End-to-end check on patches 0001-0007 (2026-12-13)

Token-bucket screen: PASSED, 5 turns, 47.1 s (0001-0002 build: 6 turns, 65.7 s; MiMo 58 s; OxCoder-9B 164 s). Log: results/screen-titan-p7.log.

3-ticket replay, same lane and Sonnet plan/review as the first replay, tag titan-qwen4-35b-p7-3:

| Ticket | titan 0001-0007 | titan 0001-0002 | OxCoder-9B | OmniCoder-2-9B |
|---|---|---|---|---|
| 8a3190e4 | pass, 2 rounds, 14.4 min | pass, 44.0 min | pass, 10.7 min | pass, 9.3 min |
| 34c479e3 | pass (gate rejected: test files outside plan), 21.2 min | pass (same gate), 53.8 min | pass, 33.0 min | pass, 34.9 min |
| 0c9a113c | pass, 1 round, 5.3 min | fail (tsc 2), 16.7 min | fail (tsc 2), 8.3 min | pass, 28.0 min |
| Total | 3/3, 40.9 min | 2/3, 114.5 min | 2/3, 52.0 min | 3/3, 72.2 min |

Minutes exclude planner retries (8 "failed plan" retries on 8a3190e4 again, infrastructure). The work phases are far shorter than in the first replay (8a3190e4 round 1: 3.1 vs 17.4 min), more than the measured kernel gains alone explain, so part of the difference is run-to-run variance in how much the model writes. Three tickets remain a small sample; the result is that the 35B on this build is at least as good as the 9B workers and no longer slower on these tickets.
