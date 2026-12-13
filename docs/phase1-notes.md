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
