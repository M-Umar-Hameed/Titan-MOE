# Phase 2 notes

## 2e. Speculative decoding on the new kernels (2026-12-13)

Base: s12 (patches 0001-0007, serve command of Phase 1): worst r46 / r93 0.0660 / 0.0936, gen 28.8 / 27.4 / 25.9 / 24.4 tok/s at 4K / 16K / 32K / 48K, exactness match, match, tie@4, tie@20, tie@41.

Drafting available at the pin (`--spec-type`): the model's own MTP head (`draft-mtp`; the GGUF carries one, blk.40, Q4_K experts 432 MiB), n-gram drafts (`ngram-mod`, `ngram-simple`, `ngram-map-k`, ...), and external drafters (DFlash; rejected in G0 for a real exactness difference). No EAGLE-3 file exists for this model.

Tools:

- bench/code-gen.mjs: five coding-style chat requests at temperature 0, up to 1,200 tokens each (whole-file edit of redact.ts, JSDoc on verify.ts, Edit tool calls on sizing.ts and router.ts after a Read tool result, a new module with tests). Reports gen and prompt tok/s per request, draft counts and the geometric mean of gen tok/s. The model thinks first, so most of each output is reasoning followed by code or tool-call JSON.
- results/sweep/sweep8.mjs: sweep7 plus code-gen, with the extra server arguments on the command line; `quick` runs only code-gen, `full` adds the exactness check and the speed sweep.

Run-to-run noise of code-gen without drafting: 29.1 to 30.0 tok/s geomean (about 3 percent).

### Findings

1. VRAM is the limit, not the drafting. Every draft method adds device memory (MTP: draft KV 160 MiB, draft compute buffer 659 MiB at `-ub 2048`, h rows 64 MiB; n-gram: a bigger compute pool for long drafts). With the 6464 MiB expert cache the card is full (peak 12.1 of 12.3 GB) and WDDM pages device memory to the host: under nsys the trunk dequantize kernels (Q8_0, 2048 x 12288) took about 100 ms each instead of under 1 ms, so prompt reading fell to 4 to 46 tok/s. This, not expert traffic, is what G0 measured as "MTP makes prompt reading 13x slower". n-gram with long drafts runs out of VRAM outright (as in G0).
2. Verifying k drafted tokens costs more than one token. MTP depth 1 (2-token batches) at cache 6464: about 58 ms per verify step against 34 ms per plain token. 8-token n-gram verifies cost about 240 ms, so even 98 percent acceptance gave only +7 percent.
3. `--spec-draft-n-ubatch 512` shrinks the draft compute buffer to 232 MiB at no cost. With it, cache 5888 MiB is the largest that does not page (6144 pages: gen 20.3 tok/s).

### Quick code-gen runs (gen tok/s geomean; prompt tok/s range)

| Run | Setting | gen | prompt | Note |
|---|---|---|---|---|
| q-base | none (s12 config) | 29.11 | 57-245 | |
| q-mtp1 | MTP depth 1, cache 6464 | 33.34 | 4-46 | pages; acceptance 81-96% |
| q-mtp2 | MTP depth 2, cache 6464 | 20.13 | 4-52 | pages |
| q-mtp3 | MTP depth 3, cache 6464 | 21.19 | 4-51 | pages |
| q-ngram-mod / simple / map-k | defaults (48-64 token drafts) | - | - | CUDA out of memory on first verify |
| q-ngram-mod7 | ngram-mod, drafts 2-7 | 29.53 | 56-242 | +7% on the whole-file edit only; tool-sizing 27.0 |
| q-ngram-simple7 / simple3 | ngram-simple, m 7 / n 4 m 3 | 29.94 / 30.00 | 55-241 | no drafts found (noise) |
| q-mtp1-dub512 | MTP 1, draft ubatch 512, cache 6464 | 29.22 | 3-44 | still pages |
| q-mtp1-c5888 | MTP 1, dub 512, cache 5888 | 29.01 | 39-209 | one request at 22.7 |
| q-mtp2-c5888 | MTP 2, dub 512, cache 5888 | 33.97 | 41-214 | |
| q-mtp2-c6144 | MTP 2, dub 512, cache 6144 | 20.29 | 31-171 | pages |
| q-mtp3-c5888 | MTP 3, dub 512, cache 5888 | 36.08 | 45-217 | |
| q-mtp4-c5888 | MTP 4, dub 512, cache 5888 | 26.32 | 44-214 | 5-token verifies leave the MMVQ range of IQ3_S (4 on pre-Pascal) |
| q-mtp3-c5632 | MTP 3, dub 512, cache 5632 | 34.71 | 44-216 | |
| q-mtp3-c5440-gpu40 | MTP 3, cache 5440, MTP experts on CUDA0 | 35.47 | 45-218 | draft time 18.2 s against 18.8 s: the MTP layer's MoE on the CPU is not the draft cost |

The draft itself costs about 13 ms per 3-token draft (three sequential MTP passes, each with the 248K-word output head); verification of a 3-token batch is the rest.

### Full sweeps (speed sweep + exactness + code-gen)

| Run | Setting | worst r46 / r93 | cold gen 4K / 16K / 32K / 48K | cold prompt 32K | warm +700 / +3600 prompt | code-gen | exactness | Valid |
|---|---|---|---|---|---|---|---|---|
| s12 | base | 0.0660 / 0.0936 | 28.8 / 27.4 / 25.9 / 24.4 | 231 | 170 / 178 | 29.11 | match, match, tie@4, tie@20, tie@41 | yes |
| s13-mtp2-c5888 | MTP 2, dub 512, cache 5888 | 0.0643 / 0.0970 | 36.7 / 34.0 / 33.0 / 29.4 | 207 | 144 / 158 | 34.19 | tie@45, tie@28, tie@4, match, tie@41 | yes |
| s14-mtp3-c5888 | MTP 3, dub 512, cache 5888 | 0.0649 / 0.0940 | - / - / 34.2 / - | 209 | - | 31.81 | diff@41 on prompt 0 | no |
| s15-mtp2-c5632 | MTP 2, dub 512, cache 5632 | 0.0641 / 0.0949 | 32.2 / 34.2 / 33.2 / 29.0 | 211 | 151 / 161 | 34.17 | 3 runs, each tie@45, tie@28, tie@4, match, tie@41 | yes |

s14 exactness: prompt 0 token 41, reference " note" 0.311 / " handle" 0.251, MTP 3 picked " clarify" (outside the reference top 2). A flat distribution, but not a near-tie under the G0 rule, so MTP 3 is rejected. One s14 code-gen request also ran at 23.0 tok/s (the whole-file edit, 40.2 in the quick run): cache 5888 sits about 150 MiB under the paging cliff (peak 12,135 MiB).

All ties of s13 and s15 are the near-ties already recorded in G0 and Phase 1 (prompt 0 token 45, prompt 1 token 28, prompt 2 token 4, prompt 4 token 41).

### Decision

Kept: s15, `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 512 --moe-cache-mib 5632` (planner/serve-qwen4-35b.cmd). Against s12: worst r46 0.0660 to 0.0641 (2.9 percent better), coding generation 29.1 to 34.2 tok/s (17 percent), cold generation at 32K 25.9 to 33.2 tok/s. Exactness holds under the G0 rule in three repeats. Peak VRAM 11,943 MiB (345 MiB below the card), minimum free RAM 274 MB.

Costs: worst r93 0.0936 to 0.0949 (1.4 percent worse), because prompt reading drops 6 to 11 percent (smaller expert cache, the MTP pass over the prompt, a checkpoint split at the start of each prompt). Generation at 4K is lower than at 16K in s15 (32.2 against 34.2); the sweep's code-corpus continuation drafts worse at 4K, while coding chat requests sit at 33 to 36.

Caveat: with drafting, temperature-0 output is no longer bit-reproducible from run to run. A verify batch rounds differently from a single-token step, and which tokens go through which path depends on draft acceptance. Two runs of the same config gave different full outputs on the tool-sizing request (1,000+ tokens), and the first 50 tokens of the exactness prompts stayed within the near-tie rule in every MTP 2 run.

### Rejected

- MTP depth 1, 3, 4 (see tables); MTP at cache 6144 or 6464 (VRAM paging).
- n-gram drafts: default draft lengths run out of VRAM; 2-7 token drafts gain only on whole-file copies (+7 percent) and lose on tool calls; ngram-simple found no drafts in reasoning-heavy output.
- MTP layer experts on the GPU: under 1 ms per draft, costs 432 MiB of cache.
- DFlash: not retried (G0: real exactness difference, 32-41 percent acceptance).

No code was needed, so no patch 0008. G2 accounting: 2e gains 2.9 percent on worst r46, under the 5 percent mark.

### Next ideas

- Batch-invariant verification: make the 2-3 token MMVQ paths (trunk and experts) and the delta-net / attention kernels sum in the single-token order, so drafting is bit-reproducible and deeper drafts stop flipping flat tokens.
- Cheaper verify: patch 0003's warp-rows layout for ncols 2-4 on the dense trunk; MTP 3 then becomes worth retrying.
- Free VRAM for the cache: the draft context's 160 MiB KV at 64K and 232 MiB compute buffer; a draft ubatch of 256 or sharing the target's compute buffer would return about 300 MiB to the expert cache and recover part of the prompt-speed loss.

## Quality gate for MTP depth 2: paused (2026-12-14 00:45 local)

The 15-ticket replay (tag titan-qwen4-35b-mtp2-15) was paused on the owner's request after 1 of 15 tickets: 8a3190e4 passed in 1 round (about 5 min). 34c479e3 was in progress and was dropped; it reruns from the start. To resume: powershell -NoProfile -ExecutionPolicy Bypass -File F:\ai-models\titan-moe\results\replay15-mtp2.ps1. The harness skips tickets that already have b.json. Until this gate passes, planner/serve-qwen4-35b.cmd carries an option that is not yet quality-gated.

## Quality gate for MTP depth 2: PASSES (2026-12-14)

15-ticket replay, tag titan-qwen4-35b-mtp2-15, same lane and Sonnet plan/review, interrupted twice (owner pause, then a power cut) and resumed; finished tickets were kept, the in-progress ones reran from the start.

| Run | Hidden-test passes | Minutes (excl. planner retries) |
|---|---|---|
| titan 0001-0007 + MTP depth 2 | 7 of 15 | 178.2 |
| titan 0001-0007, no drafting | 8 of 15 | 219.9 |
| OxCoder-9B | 6 of 15 | 965.3 |
| OmniCoder-2-9B | 6 of 15 | 1103.7 |

The bar (more than the best 9B, 6 of 15) is met, so MTP depth 2 stays in planner/serve-qwen4-35b.cmd. The one-ticket difference to the no-drafting run is 0c9a113c: tests pass but tsc reports 2 errors, the same failure OxCoder had and that the first titan 3-ticket replay had without drafting; with one sample per ticket this is within run-to-run variance. Total time is 19 percent lower with drafting.

## 2j: lock pages in memory granted (2026-12-14)

The page file was already fixed (not system-managed): 16 GB on E:, 20 GB on F:, peaks 3.1 and 7.2 GB, so that half of 2j needed no change. The owner approved and granted "Lock pages in memory" (SeLockMemoryPrivilege) to their account with results/grant-lock-pages.ps1 (run elevated). It takes effect after the next sign-in; whether large pages help the pinned experts is still to be measured.

## 2d. Warm expert cache from a saved profile: rejected (2026-12-14)

What was built (patches/rejected/0008-moe-cache-warm-profile.patch, not applied by build.cmd): `LLAMA_MOE_CACHE_PROFILE=<file>` fills each cache group with its most used experts at start-up ("layer expert count" lines; the least used go to the LRU end, so they are evicted first). The profile comes from `LLAMA_MOE_CACHE_TRACE` (patches/rejected/moe-profile.mjs: `record` sends 5 Forge-style requests on policy.ts, gate.ts, checks.ts, sentinel.ts and new code, which are not the code-gen requests; `convert` counts the trace). Profile: patches/rejected/forge.profile, 9,902 experts of layers 0-39 (the MTP layer is not traced). A static top 35 percent (the cache's 2,185 + 1,456 slots) covers 83.5 / 85.5 percent of the selections. At start-up it loads 3,641 experts (5,473 MiB) with no measurable start-up delay (listening after 32-36 s either way).

Config: planner/serve-qwen4-35b.cmd (s15, MTP 2, cache 5632). Each run is a fresh server start.

| Run | First request (644-token prompt) prompt / gen tok/s | code-gen pass 1 (first turns) | code-gen pass 2 (warm) |
|---|---|---|---|
| cold1 | 141 / 37.4 | 34.95 | 35.12 |
| warm1 | 159 / 36.4 | 34.80 | 35.08 |

| Run | 20K-token first prompt (bench/agent-turns.mjs main-first) | prompt tok/s |
|---|---|---|
| cold a / b | 99.3 / 100.9 s | 215.6 / 212.2 |
| warm a / b | 97.4 / 97.6 s | 219.9 / 219.3 |

Why it is small: generation fills the cache inside the graph within the first few hundred tokens (cold first request already generates at 37.4 tok/s), and large prompt batches only copy the experts the cache holds (35 percent of a layer) while uploading the rest, so a warm cache saves about 2.5 percent of a long first prompt. The 644-token first prompt gains more (141 to 159 tok/s, about 0.5 s, one sample).

Decision: rejected. The gain is about 2 s once per server start (the server runs for hours per replay), steady state is unchanged, and it would add a patch and a profile to maintain. G2 accounting: under 5 percent (first item in a row).

## 2g. Start-up gate and self-test: kept (2026-12-14)

planner/gate.mjs runs first in planner/serve-qwen4-35b.cmd (the server does not start if it fails; about 1.7 s). It checks three things and prints one FAIL line with the fix:

1. The card: compute capability 5.2 or 5.3 (nvidia-smi). The build has sm_52 code and Maxwell-tuned kernels; other cards need their own build (2h).
2. The VRAM budget: `--moe-cache-mib` (the last one on the command line, as llama-server reads it) + 5,450 MiB + 128 MiB margin must fit in the free VRAM before start. 5,450 MiB is the measured peak minus the cache for the serve command (idle 945 MiB, peak 12,027 MiB during code-gen, cache 5,632). With about 11,300-11,420 MiB free (desktop 870-990 MiB): 5632 passes, 5888 (one 23 tok/s request in s14) and 6144 (pages, 20 tok/s in 2e) fail with "use --moe-cache-mib N or less, or close programs that use the GPU". The same check catches a second server still holding the card.
3. The patched kernels against the CPU reference (test-backend-ops, now built by build.cmd): 8 mat-vec cases (Q8_0, Q4_K, IQ3_S, IQ4_XS, k 4096, the column counts of 1 to 8 that exist in the built-in set: patch 0003), 6 MoE cases (IQ3_S, IQ4_XS, Q4_K at 1 and 32 tokens: 0003, 0004), 3 head-size-256 attention cases (decode and 8-token batches: 0006, 0007). The report line decides, not the exit code, because test-backend-ops can crash at exit after its report.

Checks run: pass on this card (5632); refuse 5888 and 6144; refuse when no CUDA device is visible (`CUDA_VISIBLE_DEVICES=-1`: "MUL_MAT kernels differ from the CPU reference or did not run" plus the CUDA error). Not run: another compute capability (no other card) and a real kernel miscompute (no broken build at hand). Speed with the gate in the serve command: code-gen 34.91 tok/s (s15 34.17, warm runs above 35.1), unchanged.

Ceilings: the 5,450 MiB footprint holds for the serve command's -c 65536, -ub 2048 and MTP 2 settings and must be re-measured if those change; the planner (2f) should compute it from llama's fit projection instead.

## 2i. Prompt cache sized for RAM, and the 0.6 harness fix (2026-12-14)

### What the replay re-reads (step 0.6 audit)

audit/reread.mjs on the MTP 2 replay's server log (F:\ai-models\llama-qwen4-35b-a3b.log, the three server runs with drafting; 597 requests, 860K prompt tokens, 71.7 min of prompt reading in a 178-min replay). Within a worker step the history is append-only (f_keep 1.000 on almost every request), so "rewritten history" is not the problem. Two other patterns are:

1. Short side requests evict the conversation. With `--parallel 1 --cache-ram 0`, a short request (24 of them, about 3.5K tokens of context) replaces the slot, and the next worker turn re-reads everything: 15 requests, 280K tokens, 21.3 min. A capture of what `claude -p` sends (throwaway local endpoint, scratch config dir) shows they are Claude Code's session-title calls (`query_source: generate_session_title`, no tools), several per invocation.
2. Every new worker step re-reads from token 0: 15 requests, 145K tokens, 10.2 min. The Qwen4 chat template renders the tools (about 6K tokens) before the system text (checked with /apply-template), and the system text starts with `x-anthropic-billing-header: cc_version=2.1.346.<hash>`, where the hash follows the first user message (0cc and ca9 for two prompts in the same repo). So two steps share the tools and then differ, at a point with no context checkpoint, and llama-server cannot reuse even the tools (replay: kept 6,042 of 14,595 tokens, re-read 10,617).

### --cache-ram on a multi-turn agent workload

bench/agent-turns.mjs: a worker conversation of 21K tokens (Read tool results of five Forge files) that grows by one Read result per turn to 35K, with three rounds of turn, short unrelated request (2-3.5K tokens), turn. Serve command (s15) plus `--cache-ram N`, fresh server per run.

| --cache-ram | tokens re-read after the side requests | prompt time after the side requests | workload wall time | min free RAM | committed / page file use at end |
|---|---|---|---|---|---|
| 0 (s15) | 96,168 | 463.2 s | 663 s | 5 MiB | - |
| 2048 | 4,978 | 30.3 s | 231 s | 17 MiB | - |
| 2048 (repeat) | 4,978 | 30.4 s | 233 s | 21 MiB | 49.7 GB / 18% |
| 4096 | 4,978 | 31.0 s | 236 s | 15 MiB | 50.4 GB / 19% |
| 8192 | 4,978 | 31.1 s | 237 s | 24 MiB | 50.7 GB / 19% |

Idle before the runs: 18.0 GB committed, page file 18 percent. Free RAM sits near zero with or without the prompt cache (s15 itself measured 274 MiB): pinned experts take 15.8 GB, and the mmap'd word table fills the rest of the page cache. The prompt cache took 1,110 MiB for a 26K-token conversation (5 context checkpoints of 68 MiB each) and 335 MiB for a 2.3K-token side request; saving one took 0.4 s. The page file did not grow.

Decision: kept `--cache-ram 2048` in planner/serve-qwen4-35b.cmd. It cuts the after-side re-reads 93 percent (463 to 30 s) and the workload 65 percent (663 to 231 s), the same as 4096 and 8192, with the least RAM. Ceiling: one conversation above about 45K tokens no longer fits in 2048 MiB and is then not saved; raise to 4096 if the replay shows such contexts (largest so far about 35K). Exactness on the final serve command (gate + cache-ram 2048): tie@45, tie@28, tie@4, match, tie@41, the same near-ties as s15, so it passes.

Expected effect on the replay: the 21.3 min of pattern 1 mostly goes (about 12 percent of the 178-min replay); pattern 2 stays until the harness change below.

### Proposed harness change (VibeOps, not edited here)

File G:\Github\tickets\src\relay\local-lane.ts, function buildLocalLane, `env` block: add two variables.

```ts
    env: {
      ANTHROPIC_BASE_URL: `${serverUrl}/local-llm/${name}`,
      ANTHROPIC_API_KEY: apiKey,
      CLAUDE_CODE_MAX_CONTEXT_TOKENS: String(input.contextTokens ?? DEFAULT_LOCAL_CONTEXT_TOKENS),
      CLAUDE_CODE_MAX_OUTPUT_TOKENS: "8192",
      CLAUDE_CODE_DISABLE_AUTO_MEMORY: "1",
      // keep the prompt prefix stable across worker steps: the billing header hash changes with the first user message
      CLAUDE_CODE_ATTRIBUTION_HEADER: "0",
      // no session-title side calls: on a one-slot local server each one evicts the worker's cached conversation
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
      CLAUDE_CONFIG_DIR: localLaneConfigDir(name),
    },
```

Verified with the capture (Claude Code 2.1.346): with `CLAUDE_CODE_ATTRIBUTION_HEADER=0` the system text starts with "You are a Claude agent, ..." and has no header; with `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` the title calls are gone (4 to 0 per invocation; `DISABLE_NON_ESSENTIAL_MODEL_CALLS=1` does not remove them). Not verified: the effect on a full replay, and that the nonessential-traffic switch removes nothing the worker needs (it also turns off telemetry and update checks). Expected: pattern 2 then reuses the shared tools and system text (about 6K tokens per new step), and pattern 1 disappears even without the prompt cache. The lane test for this change should check that `buildLocalLane(...).env` has both keys. Lanes already registered keep their stored env until they are re-registered or migrated.

G2 accounting: on the agent workload 2i gains far more than 5 percent; on the parity metrics (bench-speed's cold and warm turns, one conversation each) it changes nothing, because those never switch conversations.

### 2j outcome: no effect without new code, not pursued (2026-12-14)

After the reboot the account holds SeLockMemoryPrivilege. llama.cpp at the pin never asks for large pages: there is no MEM_LARGE_PAGES or GetLargePageMinimum anywhere in the tree, pinned host memory comes from cudaMallocHost / cudaHostRegister, and the CUDA driver uses normal 4 KiB pages for those on Windows. Using large pages would need a new allocator (VirtualAlloc with MEM_LARGE_PAGES, then cudaHostRegister), and it would need about 5.5 GB of contiguous physical memory on a 32 GB machine that already runs near zero free RAM. The experts are read only by GPU DMA, so CPU TLB misses, the usual large-page gain, do not apply. Expected gain is near zero; recorded as not pursued. The privilege can stay (low risk) or be removed in Local Security Policy, User Rights Assignment, Lock pages in memory.
