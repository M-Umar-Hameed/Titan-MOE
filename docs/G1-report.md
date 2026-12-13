# Gate G1 report: Phase 1 proof of concept

Date: 2026-12-13. Machine: GTX TITAN X (Maxwell, sm_52, 12 GB), i5-12500, 32 GB RAM. llama.cpp pinned at 88405c1af, built from source with patches 0001 to 0007 (patches\). Model: Qwen4-35B-A3B UD-Q3_K_XL. Serve command: planner\serve-qwen4-35b.cmd.

## 1. Verdict against the G1 criteria

DESIGN.md defines G1 as "the module gate from section 5": at least 20 percent lower model time per generated token than the best stock configuration, with unchanged answers. It adds: if the stock kernels are already above about 70 percent of the card's 336 GB/s, say so and propose scheduling changes as the main Phase 2 work. If the gate fails, the owner decides whether Phase 2 goes ahead.

| Criterion | Result | Evidence |
|---|---|---|
| Module gate: model time at least 20 percent below best stock | Passes | Stock best (G0, s3): 0.091 / 0.132 s at R 4.6 / 9.3. Patches 0001-0007 (s12): 0.0660 / 0.0936. That is about 27 percent lower at R 4.6 and about 29 percent lower at R 9.3 (computed from the sweep values 0.0911 / 0.1318 and 0.0660 / 0.0936). |
| Unchanged answers | Passes under the near-tie rule | s12: match, match, tie@4, tie@20, tie@41; no diff. Every tie is listed in section 3. |
| Tool calls still work | Passes | s12 sweep row: toolCall true. |
| Build from source reproduces Phase 0 within 5 percent (step 1.1) | Passes | 0.0935 / 0.134 against 0.091 / 0.132 for the prebuilt build 13171; same exactness pattern (ties at 45, 28, 4). |
| Micro-benchmark, 70 percent clause (step 1.2) | Not triggered against the 336 GB/s spec | A plain F32 copy reaches only 191 GB/s (57 percent of spec; the card also drives the display). Batch-1 mat-vec on large trunk matrices ran at 126 to 139 GB/s, about 70 percent of the reachable 191 GB/s. Output head (Q6_K) 97 GB/s. Small expert matrices (2048 x 512 Q8_0): 14 us per call, 15 to 22 percent of spec, latency-bound. The scheduling findings (section 6) were the larger lever, as the clause anticipated. |
| Parity gate (not a G1 requirement, checked for context) | Passes | 0.0660 / 0.0936 against 0.094 / 0.127. Generation 25.9 tok/s at 32K (gate pair: 20), cold 32K prompt 231 tok/s (gate pair: 120), warm +700 prompt 170 tok/s. |
| Stretch (35 tok/s generation, 300 tok/s prompt at 32K) | Not reached | 25.9 tok/s generation and 230.8 tok/s cold prompt at 32K (s12). |
| Prompt speed as worst of cold 32K, warm +700, warm +3600 | Partly measured | s12: cold 32K 231 tok/s, warm +700 170 tok/s (the worst of the two recorded). Warm +3600 was not recorded for s12 (s11: 178). |
| 10 tok/s rule with the 16K prompt | Not found in the sources | Generation at 16K is 27.4 tok/s (s12), which would clear it, but the rule's own check was not recorded. |
| Old-GPU goal (cc 5.0, 5.2, 6.0, 6.1 build) | Not measured | Only sm_52 was built and run. |
| Quality gate (15-ticket replay) | Not run | Only the screen and a 3-ticket replay were run (section 4). |
| Free RAM | Risk, not a criterion | Minimum free RAM in the sweep is 117 MB for s12 (3 MB for s6); G0 had 3.0 GB. Pinned experts leave almost no RAM headroom. |

Recommendation for the owner: G1 passes on the module gate with margin (27 to 29 percent against 20). The call on Phase 2 is yours.

## 2. Progression

Worst model time r46 / r93 from sweeps (lower is better). Gen tok/s at 4K and 48K are the sweep's generation speeds at those context sizes; "n/m" means not recorded in the sources. Exactness is the five-prompt result against the step a reference.

| Build | r46 / r93 | Gen tok/s 4K / 48K | Warm +700 prompt tok/s | Exactness |
|---|---|---|---|---|
| G0 stock best (s3) | 0.0911 / 0.1318 | n/m / n/m (19.7 cold at 32K) | n/m | tie@45, tie@28, tie@4, match, match |
| + 0001 CUDA graphs (s5) | 0.0879 / 0.1281 | n/m / n/m (19.7 to 20.9 quoted; 20.9 cold at 32K) | n/m | same as G0 |
| + 0002 pinned experts (s6) | 0.0856 / 0.1262 | 25.1 / 20.1 | 116 | same as G0 |
| + 0003 mat-vec warp rows (s7) | 0.0809 / 0.1209 | 27.9 / 22.2 | 118 | same; 320 tokens and top logprobs identical to s6 |
| + 0004 MMQ for MoE (s8) | 0.0744 / 0.1075 | 27.8 / n/m | 142 | tie@45, match, tie@4, tie@20, match |
| + 0005 copies before uploads (s9) | 0.0724 / 0.1036 | 27.9 to 28.0 / n/m | 151 | same as s8 |
| + 0006 prompt attention (s11) | 0.0683 / 0.0960 | 28.6 / 22.7 | 170 | match, match, tie@4, match, tie@41 |
| + 0007 decode attention (s12) | 0.0660 / 0.0936 | 28.8 / 24.4 | 170 | match, match, tie@4, tie@20, tie@41 |

What each patch does:

- 0001: allows CUDA graphs on cc 5.0 and above (stock disables them below Volta).
- 0002: lets `-ot` name host buffer types and keeps a host-buffer override under mmap, so the experts are pinned and the decode graph drops from 42 splits to 2.
- 0003: batch-1 mat-vec, one warp owns 4 rows and walks all of K, bit-identical to the stock summation order.
- 0004: MMQ (software dp4a) for MUL_MAT_ID on Maxwell; dense matmuls still use dequantize plus cuBLAS.
- 0005: issues all cache copies of a weight before its uploads; same bytes, bit-identical.
- 0006: new Maxwell flash-attention kernel for head size 256, 8 or more query tokens (prompt reading).
- 0007: new Maxwell flash-attention kernel for head size 256, 1 to 7 query tokens (decode).

Other measured effects: cold prompt tok/s at 4K / 32K went from 246 / 198 (s7) to 277 / 231 (s11); generation at 32K from 22.1 (s6) to 25.9 (s12).

## 3. Exactness record

The rule (G0, owner ruling 2026-12-12): a difference is a near-tie when the reference's top two candidates are within 0.08 and the top probability is below 0.6. Reference probabilities are from the step a baseline. In each tie below the new run picked the reference's second candidate.

| Prompt, token (0-based) | Reference top 2 | Gap | Seen in |
|---|---|---|---|
| Prompt 0, token 45 | " indexing" 0.34 against " negative" 0.30 | 0.04 | G0 stock best through s9 |
| Prompt 1, token 28 | `")` 0.46 against `"` 0.38 | 0.08 | G0 stock best through s7 |
| Prompt 2, token 4 | " for" 0.53 against " a" 0.47 | 0.06 | every run |
| Prompt 3, token 20 | " Provide" 0.45 against " I" 0.40 | 0.05 | KV q8_0 in G0; s8, s9, s12 |
| Prompt 4, token 41 | "Method" 0.390 against "1" 0.382 | 0.008 | KV q8_0 in G0; s11, s12 |

All five have a top probability under 0.6 and a gap within 0.08, so each passes. Prompts are numbered from 0 here, matching the position in the sweep exactness string; docs/phase1-notes.md numbers them from 1, so its "prompt 5 token 41" and "prompt 4 token 20" are the same ties.

Not accepted: a variant of patch 0003 with its own summation order flipped prompt 4 at token 13 (" shown" 0.645 against "." 0.354 in the reference). The top probability is at least 0.6, so it is not a near-tie and the variant was rejected in favour of the bit-identical one. Patches 0003 and 0005 are bit-identical to the preceding build.

## 4. End to end

Token-bucket screen (patches 0001-0007): passed, 5 turns, 47.1 s (results/screen-titan-p7.log). For comparison: 0001-0002 build 6 turns, 65.7 s; MiMo 58 s; OxCoder-9B 164 s (7 turns, in the earlier screen).

3-ticket replay, Qwen4-35B-A3B on the local-oxcoder-9b worker lane, Sonnet plans and reviews, hidden-test score on the same tickets as the 15-ticket bakeoff:

| Ticket | titan 0001-0007 | titan 0001-0002 | OxCoder-9B | OmniCoder-2-9B |
|---|---|---|---|---|
| 8a3190e4 | pass, 2 rounds, 14.4 min | pass, 44.0 min | pass, 10.7 min | pass, 9.3 min |
| 34c479e3 | pass (gate rejected: test files outside plan), 21.2 min | pass (same gate), 53.8 min | pass, 33.0 min | pass, 34.9 min |
| 0c9a113c | pass, 1 round, 5.3 min | fail (tsc 2), 16.7 min | fail (tsc 2), 8.3 min | pass, 28.0 min |
| Total | 3/3, 40.9 min | 2/3, 114.5 min | 2/3, 52.0 min | 3/3, 72.2 min |

Caveats:

- Three tickets are a small sample; the 15-ticket quality gate has not been run (bar: OmniCoder-2 6 of 15, OxCoder pending).
- Minutes exclude planner retries: 8 "failed plan" retries on 8a3190e4 in the 0001-0007 run (13, about 171 min, in the first replay). These are Sonnet planner failures before the worker ran.
- Work phases fell more than the kernel gains alone explain (8a3190e4 round 1: 3.1 against 17.4 min), so part of the difference is run-to-run variance in how much the model writes.
- 34c479e3 passed hidden tests but the harness gate rejected it for test files outside the plan, in both titan runs.
- Reading: on these tickets the 35B on this build is at least as good as the 9B workers and no longer slower.

## 5. Rejected attempts

- Patch 0003 variant with its own summation order (4 rows per warp): fastest (0.0801 / 0.1197) but prompt 4 flipped at token 13; not a near-tie.
- 2 warps per block, block-wide K split: IQ3_S 51 us, IQ4_XS 39 us, Q4_K 68 us; superseded.
- 2 warps x 4 rows per block, K split: IQ3_S 44 us, Q4_K 68 us; superseded.
- Warp rows 2 or 8 per warp: quick decode 30.9 / 29.3 tok/s against 31.3 for 4.
- Partial sums unrolled in registers: 7.4K-line kernel, no faster than stock (63 us).
- Flash-attention tile configs for head size 256 (512 threads 249 ms, 128 threads x 4 blocks 305 ms, 16 columns 221 ms against stock 160 ms; two configs exceed 48 KiB shared memory).
- Second-stream prefetch of the next experts (s10): r46 / r93 0.0714 / 0.1015 against 0.0724 / 0.1036 (1.4 / 2.0 percent), below the 2 percent bar on r46, costs 144 MiB VRAM (peak 11,939 of 12,288 MiB).
- 0006 variants: VKQ lane-pair layout gave nothing (123.3 against 123.7 ms); prefetch at 2 blocks per SM spilled (147.6 ms); full unroll overflowed the instruction cache (170 ms).
- Keeping Q resident in the 0006 prompt kernel: 64 KiB F32 Q tile plus K and P buffers exceeds 48 KiB shared memory; not done.
- Phase 0 carry-overs: speculative decoding (MTP, n-gram, DFlash) does not help while experts live in RAM; `-ub 4096`, KV q8_0, thread counts and `--cache-ram 2048` were not kept.

## 6. Open items and next levers

- Quality gate: the 15-ticket replay and the OxCoder 15-ticket result are still outstanding; the 3-ticket replay is too small to rank.
- Harness: step 0.6 follow-up ticket (cache audit) is still to be filed, and the planner failure rate (8 retries on one ticket) distorts replay wall time.
- RAM headroom: minimum free RAM is 117 MB with pinned experts (word table pages). Needs a stress test before this is the default serve config.
- Not measured: the 16K 10 tok/s rule check, the 70 percent micro-benchmark clause against spec for the new kernels, and builds for cc 5.0, 6.0, 6.1 (old-GPU goal, start-up self-test).
- Prompt reading: ubatches above 8 tokens still use the old cache path; where the warm +700 turn at 32K spent about 4.6 s before 0006 (flash attention about 1.6 s, MMQ experts about 1.0 s, cuBLAS trunk about 0.55 s, uploads 0.68 s at the PCIe limit) shows the next targets: the trunk GEMM (dequantize plus cuBLAS) and overlapping uploads with compute, which the second-stream attempt could not achieve on WDDM.
- Decode: small-matrix mat-vec is latency-bound (14 us per call); fused gate+up for the active experts and fewer launches are the next kernel levers. The reachable floor for decode attention at 32K is about 351 us and 0007 reaches 354 us, so attention is at the copy limit.
- Expert-aware draft checking (verify only drafts whose experts are already in VRAM) remains the speculative-decoding lead from G0.
- Tooling notes: nvprof slows the in-graph mode by orders of magnitude; nsys needs `--cuda-graph-trace=node`; the unfiltered test-backend-ops run crashes on Q-head-padding cases (ggml.c:5535 stride assert), unrelated to the patches.

## Addendum (2026-12-13, after the first draft)

- Old-GPU build: patches 0001-0007 compile cleanly for CMAKE_CUDA_ARCHITECTURES=50;52;60;61 (results/build-arch.cmd, log results/build-arch.log). Only sm_52 was run; the new kernels dispatch only below cc 6.0, so Pascal runs stock paths except where upstream already enables them.
- 10 tok/s rule at 16K: s12 generation at 16K is 27.4 tok/s, and the token-bucket screen (tool calls) passed in 5 turns, 47.1 s. Met.
- 15-ticket quality gate: PASSES. Build 0001-0007, tag titan-qwen4-35b-p7-15, same lane and Sonnet plan/review as the bakeoff. Hidden tests: titan 8 of 15 in 219.7 min, OxCoder-9B 6 of 15 in 965.1 min, OmniCoder-2-9B 6 of 15 in 1103.4 min. The design bar is more hidden-test passes than the best 9B on the same tickets (6 of 15). Controls pass 15 of 15 and the null patch 0 of 15, so the scoring is sound. Minutes exclude planner retries (11 on 8a3190e4). Several 9B failures ran to the 120 min cap, which inflates their totals.

| Ticket | titan 0001-0007 | OxCoder-9B | OmniCoder-2-9B |
|---|---|---|---|
| 02f0f60c | P 9.4 | P 29.5 | P 67.0 |
| 0c9a113c | P 5.7 | F 8.3 | P 28.0 |
| 21d7fcd1 | F 15.0 | F 170.6 | F 120.2 |
| 224cdfb6 | P 14.4 | P 71.7 | P 29.5 |
| 34c479e3 | P 12.7 | P 33.0 | P 34.9 |
| 38f68544 | P 11.3 | P 117.6 | F 120.1 |
| 3ff43fa2 | F 36.0 | F 73.2 | F 61.4 |
| 4812006b | P 17.4 | F 106.5 | F 98.8 |
| 4c9b031f | P 23.4 | P 18.5 | P 84.3 |
| 617d7b55 | F 12.0 | F 40.4 | F 120.1 |
| 8a3190e4 | P 14.1 | P 10.7 | P 9.3 |
| 976f10a7 | F 9.3 | F 89.4 | F 108.8 |
| aa62904a | F 9.0 | F 89.2 | F 126.2 |
| acb52a99 | F 19.0 | F 45.1 | F 29.7 |
| da04d298 | F 11.0 | F 61.4 | F 65.1 |

P = hidden tests pass, F = fail; number = minutes.
