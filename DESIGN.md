# Old-GPU speed module for llama.cpp: design

First proof target: Qwen4-35B-A3B on the GTX TITAN X (Maxwell).

Date: 2026-12-11 (second version, after the owner's decision on the approach)
Status: approved by the owner on 2026-12-11; Phase 0 started the same day.

## 1. Intent

The owner wants our own module that makes big-model speed techniques work on older GPUs, which today's fast engines reject or run on slow fallback code. The first proof is a 35B mixture-of-experts model (Qwen4-35B-A3B, 3B parameters active per token) running as a Forge worker on this PC at a speed that makes full ticket runs practical. Large models were dropped on 2026-12-07 because 35B runs took 1 to 2 hours per ticket.

The owner pointed at projects that do this kind of work on other hardware (BetterLlama, BetterDiffusion, Strata, PolyStrata, Speedy, AirLLM, KTransformers, ExLlamaV2, konjoai/squish, mithraeums/hako, RAI, v100-skinny, viva_tensor, llm-compressor) and asked for three steps: a concept, a proof of concept, then a standalone setup.

Owner decision, 2026-12-11: the module is built on top of llama.cpp. It is not an engine written from scratch and not a port of Strata. Our own code is written as a self-contained library so that it can later sit under our own engine.

## 2. The machine

- GPU: NVIDIA GTX TITAN X (Maxwell, compute capability 5.2, "sm_52"), 12 GB, about 336 GB/s memory bandwidth, PCIe 3.0 x16, driver 582.78, power limit 175 W.
- CPU: Intel Core i5-12500, 6 cores / 12 threads, AVX2 and AVX-VNNI, no AVX-512.
- RAM: 32 GB DDR4-2666, dual channel (30 to 35 GB/s).
- Disk: NVMe SSD. F: has about 100 GB free.
- OS: Windows 11. Toolchain present: CUDA Toolkit 12.9, CMake, Visual Studio Build Tools 2022.
- What sm_52 lacks: native half-precision (FP16) arithmetic, the INT8 dot-product instruction (dp4a, from sm_61), and tensor cores (from sm_70). CUDA 13 cannot compile for it.

## 3. What the research found (2026-12-11)

1. The scheduling ideas on the owner's list already exist in llama.cpp. The builds on this PC (F:\ai-models\llama.cpp, build 12262, and F:\ai-models\llama.cpp-b12651) have:
   - a GPU cache for the most-used experts (`--moe-cache-mib`, `--moe-cache-cpu-share`; upstream docs/moe-cache.md and scripts/moe-cache-tune.py);
   - speculative decoding with the model's own MTP head, DFlash, EAGLE-3 and n-gram drafts (`--spec-type`);
   - a quantized KV cache, a RAM prompt cache (`--cache-ram`), lazy reading of per-layer embeddings (`--lazy-mode`), and load modes (`--load-mode`).
2. Our earlier 35B runs used none of this. serve-qwen36-35b.cmd, serve-laguna.cmd and serve-qwen4-35b.cmd start llama-server with `--fit on` and defaults: expert cache off, 64K or 131K context with a 16-bit KV cache, 512-token prompt chunks, no speculative decoding. The "too slow" verdict was measured on an untuned setup.
3. No engine has fast kernels for Maxwell or early Pascal. Everything fast in these engines assumes dp4a, native FP16 or tensor cores; older cards run generic fallback code. This is the gap the module fills.
4. Evidence that old-card kernels pay:
   - A community kernel set for the Tesla P100 (sm_60) took Strata from 64 to 117 tok/s generation and from about 750 to about 1,100 tok/s prompt reading on Qwen4-35B-A3B.
   - On a Tesla P40 (sm_61) an FP32 matrix route alone raised Strata's prompt reading from 255 to 470 tok/s.
   - On four Maxwell TITAN X cards Strata reached 11 tok/s where llama.cpp reached about 6, on a larger model.
   - v100-skinny: hand-written kernels for 2017 Tesla V100 cards (sm_70) match an RTX 5090 in generation speed on one model. Its lesson for slow cards: make the verification of a batch of drafted tokens cheap, then draft deeper. It also checks at every start that no operation fell back to a slow reference kernel.
5. What the other projects are:
   - BetterLlama: a Linux-only wrapper around llama.cpp plus one patch (2 to 4 bit KV formats). Its expert cache and speculative decoding are the upstream llama.cpp features. No long-prompt measurement.
   - Strata (MIT): its own engine with the most advanced CPU/GPU hybrid design; Maxwell is unsupported there, and its Qwen4 path has never run on such a card. We read it for ideas, and its license allows reuse with attribution.
   - PolyStrata (RTX 20 or newer), Speedy (non-commercial license), KTransformers (sm_80 or newer, Linux), ExLlamaV3 (sm_75 or newer), ExLlamaV2 (archived), viva_tensor (RTX 4090): newer cards only.
   - AirLLM: built to make a model fit, not to make it fast. hako and RAI (Classevelabs/rai): CPU-only engines. squish: Apple Silicon only. llm-compressor: a tool that produces FP8 and INT4 checkpoints for vLLM, not an engine.

## 4. What our own logs say about the workload

From the llama-server logs of the 9B workers on the current VibeOps local lane:

| Run | Requests | Prompt tokens read | Read time | Tokens generated | Generation time |
| --- | --- | --- | --- | --- | --- |
| OmniCoder-2 9B | 527 | 1.33M at 155 tok/s | 143 min | 176K at 15.1 tok/s | 194 min |
| OxCoder 9B (still running) | 1,732 | 2.37M at 160 tok/s | 247 min | 520K at 15.4 tok/s | 562 min |

- A worker reads R prompt tokens for every token it generates. R is 4.6 (OxCoder) to 7.6 (OmniCoder-2), and 9.3 in the older proxy-era log of 8,256 requests.
- Model time per generated token is `R / prompt_speed + 1 / generation_speed`. For the 9B workers this is 0.094 s at R = 4.6 and 0.127 s at R = 9.3.
- 60 to 75 percent of all prompt tokens are read by requests whose prompt shares only a prefix with the cached one and then diverges (8K to 13K tokens re-read each time). Whether this is new worker steps or the harness rewriting history is not known yet.
- New prompt tokens per request: median 695, 90th percentile 3,595. Generated tokens per request: median 125, 90th percentile 463.

## 5. Goals

Goals:

- Module gate (the proof of concept): on the TITAN X with Qwen4-35B-A3B, llama.cpp with our module has a model time per generated token at least 20 percent lower than the best stock llama.cpp configuration, with unchanged answers.
- Parity gate: Qwen4-35B-A3B at 32K context reaches a model time per generated token no worse than the 9B workers, at both R = 4.6 (0.094 s) and R = 9.3 (0.127 s). A pair that passes: 20 tok/s generation with 120 tok/s cold prompt reading.
- Stretch: 35 tok/s generation and 300 tok/s prompt reading at 32K.
- Old-GPU goal: one build script produces the module for compute capability 5.0, 5.2, 6.0 and 6.1 (Maxwell and Pascal: GTX 900 and 10 series, TITAN X, Quadro M, Tesla P40 and P100). It is verified on 5.2, our card. Another card counts as verified only when the module's self-test has passed on it.
- Quality gate: the token-bucket screen passes, and the 15-ticket replay passes more hidden tests than the best 9B model. The bar is the best 9B result on the same 15 tickets at the time of comparison (OmniCoder-2: 6 of 15; OxCoder pending).
- A standalone folder that starts the server with one command, reproduces the numbers, and plugs into the VibeOps local lane.

How the gates are measured:

- Both models are always compared at the same R. If the harness fix from step 0.6 lowers R, the 9B baseline is recomputed with the new R, and the gate stays "no worse than the 9B workers".
- Prompt speed in the gates is the worst of three measurements: a cold 32K prompt, and warm turns of 700 and 3,600 new tokens on a cached 32K prefix. Most real reads are warm turns, and on a model whose experts sit in RAM a small batch can read much slower than a cold prompt (added 2026-12-11 after the final review of the Phase 0 tools).
- Speeds are measured the way the worker will run, so speculative decoding counts. Drafted tokens are checked against the full model before they are kept, so they do not lower answer quality.
- The screen is F:\ai-models\benchmark\run_coding_benchmark.py. The replay is the existing bakeoff chain (F:\ai-models\benchmark\bakeoff, results in G:\Github\replay\results-TAG), run alone on the GPU with Sonnet as planner and reviewer.

- The module gate counts everything the module adds, kernels and scheduling changes alike. Its baseline is the best stock configuration, which is reached with settings only.
- A configuration counts only if tool calls still work. The benchmark sends one request with the worker's tool list and expects a well-formed call. The 10 tok/s rule is checked with the 16K prompt.
- Every gate ends with a report to the owner. The next phase starts only after the owner says go.

What "unchanged answers" means:

- Kernel level: each kernel's output matches the CPU reference on the micro-benchmark tensors. Integer sums must be identical; floating-point results must agree within a relative error of 0.001.
- End to end: on 5 fixed prompts at temperature 0, the first 50 tokens are identical to the stock build. A later difference is accepted only if a person confirms that it starts at a near-tie between two tokens.
- Owner ruling, 2026-12-11: a setting that moves expert compute between CPU and GPU (for example the expert cache, step b) may differ inside the first 50 tokens. It counts as lossless if every difference starts at a near-tie and a person has reviewed it. Reason: the baseline itself computes some experts on the CPU, so no run is the one true reference.
- Owner ruling, 2026-12-11: a setting fails the sweep if free RAM (Available MBytes) drops below 4 GB during the benchmark. Other programs (VibeOps, WSL, editors) share the 32 GB, and paging costs more speed than the setting gains.
- A kernel that is faster but not bit-exact may ship if it passes both checks. Anything that fails them is a lossy option and goes behind the quality gate.

Non-goals for the first version:

- An engine written from scratch, and a port of Strata (owner decision). The library boundary in section 7 keeps the first door open.
- AMD and Intel cards, and NVIDIA cards older than Maxwell (CUDA 12 cannot target them).
- FP8 and NVFP4 weight formats. Cards without FP8 hardware need software decode, and 8-bit weights are twice the bytes of 4-bit GGUF, so they are slower on cards limited by memory speed. Planned later as format support, following the v100-skinny method.
- Multi-GPU setups and multi-user serving.
- Model families other than Qwen4-35B-A3B are not tested. The module must not block them: it works at the level of llama.cpp operations, not of one model.

Anti-goals:

- Speedups that silently change the model's answers. Every lossy option is off by default and is turned on only after the quality gate passes with it.
- Raising the GPU power limit or overclocking (existing owner rule).
- Pinning so much RAM that VibeOps or the desktop start swapping during normal work.
- A setup that only its author can rebuild. Every source change is in the repository with a build script.
- A fork that drifts from llama.cpp until it cannot be updated. Our code stays in its own files; changes to llama.cpp files stay small.

## 6. Constraints

- The existing owner rule stays: a local model is usable only at 10 tok/s generation or more at 8K to 16K context, with reliable tool calls.
- RAM is the tight resource. The Q3 file is 19.4 GB of weights plus an 11.5 GB per-layer word table. Windows, VibeOps and the harness need about 8 GB, so both cannot be resident. The word table stays on the SSD and only the rows in use are read. UD-Q3_K_XL is preferred over UD-Q4_K_XL (about 39 GB with the table). The 8 GB is an estimate: 6 GB of 32 GB was free with everything running on 2026-12-11. The working rule for every benchmark is that available RAM stays above 2 GB and the page file does not grow during the run.
- Native Windows first. WSL2 limits pinned memory to about 1 GB. The kernel library itself has no Windows-only code.
- The server must offer an OpenAI-compatible API with tool calling on 127.0.0.1:8080. llama-server provides it.
- Toolchain is pinned to CUDA 12.x, because CUDA 13 cannot compile for Maxwell or Pascal.
- Licenses: llama.cpp and Strata are MIT; their code may be used and changed with attribution. Speedy (non-commercial), hako (GPL-3.0), squish (BUSL), v100-skinny and the P100 kernel repository (no clear license) are read for ideas only; no code is copied from them. Implementers work from our own written task descriptions and are not given source files from those repositories.
- Only one old card is available for testing, the TITAN X.
- Docker Desktop, the Android emulator and Blender are closed during speed runs. Scoring with the test database runs after a run, not during it.

## 7. The module

How the memory tiers are used:

- VRAM (12 GB, about 336 GB/s) holds the trunk of the model (attention, recurrent layers, routers, shared experts, output head), the KV cache, the MTP head, and a cache of the most-used experts in everything that is left. The estimate for that cache is 5 to 7 GB, about a third of the experts.
- RAM (about 22 GB usable, 30 to 35 GB/s) holds all experts. The CPU computes the experts that are not in the VRAM cache at the same time as the GPU computes the ones that are.
- SSD (about 3 GB/s) holds the per-layer word table, read row by row on demand.

Qwen4-35B-A3B facts taken from the Strata docs, to be confirmed when the model loads: 40 layers, 256 experts per layer with 8 active per token (10,240 experts), and only 10 layers with a KV cache (about 0.5 GiB at 8 bits for 50K tokens). KV compression therefore matters little for this model.

The module has five parts. Parts 1 and 2 are code that does not exist anywhere today.

1. Kernel pack for NVIDIA cards older than Turing (compute capability 5.0 to 6.1). CUDA kernels that use only what these cards have: FP32 multiply-add, 16-bit integer multiply-add, high memory bandwidth, and FP32 matrix multiply in cuBLAS. The order of work follows the Phase 0 profile. Expected first kernels:
   - the quantized matrix-vector product used in generation (Q3_K to Q8_0 weights), with an integer dot product built for these cards in place of the dp4a fallback;
   - the quantized matrix-matrix product used in prompt reading and in draft verification, with a rule that picks between it and a dequantize-then-FP32 route by batch size;
   - any Qwen4-specific layer (recurrent layers, sparse attention) that the profile shows on a slow fallback.
   The kernels live in their own library with a plain C interface and no llama.cpp types. A thin adapter connects the library to llama.cpp's CUDA backend. This boundary is what lets the library sit under our own engine later.
2. Scheduling changes that llama.cpp lacks, kept as small changes against one pinned llama.cpp commit:
   - prompt reading that uploads the next layer's experts while the current layer computes (today each chunk uploads and computes in turn);
   - experts pinned in RAM while the per-layer word table stays on disk (today the load mode is all or nothing). Pinned experts unlock llama.cpp's faster in-graph expert cache (docs/moe-cache.md);
   - an expert cache that starts warm from a saved usage profile;
   - draft depth chosen for slow cards.
3. Planner. It probes the card (compute capability, free VRAM, PCIe upload speed), the RAM (free amount, speed) and the model file (tensor sizes), runs a short calibration, and writes the exact server command. It reuses upstream moe-cache-tune.py for the expert-cache arguments.
4. Start-up gate. On every start a short self-test records which kernel served each kind of operation. It stops with a clear message if a hot operation fell back to a slow reference path, or if a kernel's output differs from the CPU reference beyond tolerance. The same self-test, run by someone else on their card, is how other old GPUs get verified.
5. Packaging. A standalone folder (build script, binaries for compute capability 5.0, 5.2, 6.0 and 6.1, planner, serve command, benchmark) and a VibeOps local-lane preset, so a VibeOps user with an old NVIDIA card gets the module without manual tuning.

Repository: F:\ai-models\titan-moe becomes a local git repository when this design is approved. It is not pushed anywhere unless the owner asks.

```
titan-moe\
  DESIGN.md
  kernels\     our kernel library (CUDA C++, plain C interface)
  adapter\     glue between the library and llama.cpp's CUDA backend
  patches\     scheduling changes against the pinned llama.cpp commit
  planner\     probe, calibration, server command
  bench\       kernel micro-benchmark and end-to-end speed benchmark
  build.cmd    builds the pinned llama.cpp with the module
  results\     benchmark output (not in git)
```

Where each idea on the owner's list ends up:

| Idea | Seen in | In llama.cpp today | Our work |
| --- | --- | --- | --- |
| VRAM cache of the most-used experts | BetterLlama, Strata, KTransformers, ExLlamaV3 | yes, `--moe-cache-mib` | tune it; warm start from a profile |
| CPU computes cache misses in parallel | Strata, Speedy, KTransformers, ExLlamaV3 | yes, `--moe-cache-cpu-share` | tune it; AVX-VNNI build |
| Streamed prompt reading in large chunks | AirLLM, KTransformers, Strata, BetterDiffusion | partly: experts uploaded per chunk, no overlap | overlapped upload (part 2) |
| Speculative decoding (MTP, DFlash, n-gram) | BetterLlama, Strata, Speedy, ExLlamaV3, v100-skinny | yes, `--spec-type` | cheap verification kernels, deeper drafts |
| Kernels written for the card's own silicon | v100-skinny, P100 kernel set, BetterDiffusion, viva_tensor | no, old cards get fallbacks | the kernel pack (part 1) |
| Start-up proof that no fallback is used | v100-skinny | no | start-up gate (part 4) |
| Compressed KV cache | ExLlamaV2/V3, BetterLlama, Strata | yes, q8_0 and q4_0 | measure only; small effect on Qwen4 |
| Prompt prefix cache | BetterLlama, ExLlamaV3, squish, Strata | yes, `--cache-ram` | size it for our RAM; harness fix |
| Automatic placement and calibration | BetterLlama planner, Strata `--calibrate` | partly, moe-cache-tune.py and `--fit` | planner (part 3) |
| Pinned memory and large pages | BetterLlama, Strata, ExLlamaV3 | all or nothing, `--load-mode` | pin experts only (part 2); Windows setup with owner agreement |
| Expert deferral, fewer active experts | KTransformers, PolyStrata | no (lossy) | later, behind the quality gate |
| FP8 and NVFP4 weights in software | v100-skinny, viva_tensor, llm-compressor | no | later format support |
| Own model format and loader | RAI, hako, Strata packs | not needed with GGUF | not planned |
| Experts or layers streamed from disk | AirLLM | lazy word table only | only the word table; slower than RAM here (evaluated 2026-11-11) |

## 8. Approaches

A. Our module on top of llama.cpp (chosen by the owner on 2026-12-11). Ours: the kernel pack, the scheduling changes, the planner, the start-up gate and the packaging. llama.cpp supplies model support (Qwen4's layer types, tokenizer, chat templates, tool calls), kept current by updating the pinned commit. First usable result in weeks, and every GGUF model llama.cpp supports can use the module.

B. An engine written from scratch, like BetterDiffusion, hako, RAI or viva_tensor. Full control and one small binary. Not chosen: months of work before Qwen4 answers correctly, because its new layer types, the word table and the MTP head would have to be rebuilt and verified by us, and again for each new model family.

C. A port of Strata to old cards. Not chosen: a large code base that changes daily, whose owner does not accept Maxwell, and whose Qwen4 path has never produced verified answers on such a card.

Why A fits the goal: the part that is missing for old GPUs is kernels and a few scheduling pieces, not a whole engine. A puts all our effort into that part, and the library boundary means the work is not lost if we build our own engine later.

## 9. Plan

### Phase 0: baseline and profile (no new engine code; 1 to 2 days, mostly machine time)

0.1 Download Qwen4-35B-A3B UD-Q3_K_XL (two shards, 19.4 GB and 11.5 GB) and the DFlash drafter dflash-Qwen4-35B-A3B-Q8_0.gguf (0.43 GB) from unsloth/Qwen4-35B-A3B-GGUF into F:\ai-models\qwen4-35b-a3b\, verified against the published SHA-256 (scripts\download-qwen4.sh). About 2 hours. Needs no GPU. The separate MTP file is not needed: the main file carries the updated MTP head (Hugging Face commit "Official Qwen4 MTP update", 2026-12-07).

0.2 Use llama.cpp build 13171 (F:\ai-models\llama.cpp-b13171, commit 88405c1af, prebuilt win-cuda-12.4 with sm_50 code that runs on sm_52). It has every flag used below. (Changed 2026-12-11 from build 12651: the Qwen4 file updated on 2026-12-07 names its pre-tokenizer "qwen4", which only exists upstream from "model: qwen4" #33626, 2026-12-03. Overriding the name to qwen35 would load but tokenize differently, because qwen4 also sets ignore_merges.) Fetch scripts/moe-cache-tune.py from the upstream repository at the matching commit. The folder F:\ai-models\llama.cpp stays untouched because the bakeoff chain uses it.

0.3 Write one end-to-end speed benchmark, bench\bench-speed.mjs, used for every build and setting. It measures:

- cold prompt reading at 4K, 16K, 32K and 48K tokens, then 400 generated tokens at temperature 0. Prompts are built from fixed source files, with a unique first line so that nothing is served from a cache;
- a warm turn on the 32K prompt with 700 and then 3,600 new tokens (our median and 90th percentile);
- prompt tok/s and generation tok/s from the server's timings, peak VRAM and RAM, and the expert-cache hit rate if the server reports it;
- the model time per generated token at R = 4.6 and R = 9.3.

It writes one JSON file per run to results\.

0.4 Smoke test first. Load the model with the old serve-qwen4-35b.cmd command and ask 5 questions with known answers. Confirm that the word table is read on demand: RAM in use must stay well under 31 GB (`--lazy-mode` was checked in the help text only). If Qwen4 does not load or answers wrongly on this card, stop and report before any sweep.

Then sweep llama.cpp settings one at a time and keep each winner:

- a. Baseline: the old serve-qwen4-35b.cmd command without `-ot per_layer_token_embd=CPU`. In build 13171 `--fit` aborts when any `-ot` is set, and without the fit the model spills into RAM and pages (4 tok/s, 31 GB RAM). With `--fit on` alone the word table is read lazily from disk and the fit places 41 layers with 25 overflowing expert sets.
- b. Expert cache: `-cmoe --moe-cache-mib N`, with N and `--moe-cache-cpu-share` from moe-cache-tune.py.
- c. Prompt chunk size: `-ub` 512, 2048, 4096.
- d. Speculative decoding: `--spec-type draft-mtp` with the MTP file, `ngram-mod`, and both; draft depth 3, 5 and 7.
- e. Load mode: mmap against a pinned mode, only if the pinned mode can leave the word table on disk (`--lazy-mode`). Otherwise record that pinned experts do not fit in 32 GB.
- f. KV type f16 against q8_0; threads 6 against 12; `--cache-ram` 2048 against 4096 MiB.

The best result of this sweep is "the best stock configuration" that the module gate refers to.

0.5 Exactness check, as defined in section 5: for every lossless setting, 5 fixed prompts at temperature 0 are compared with the baseline. CPU and GPU arithmetic can differ in the last digits, which is why only the first 50 tokens must match exactly.

0.6 Harness cache audit (no GPU; can run at once). Classify every request in the current local-lane logs that re-read 5,000 tokens or more: the first request of a new worker step, the same step with earlier messages changed, or a slot that held another conversation. If rewritten history is a large share, open a VibeOps ticket for the harness (history that only appends within a step, a stable system prefix). That fix speeds up every local model, including the 9B ones.

0.7 Profile the best stock configuration: for generation and for prompt reading, the share of time in expert upload, GPU expert math, GPU trunk math (attention, recurrent layers), CPU expert math, and everything else. This profile sets the order of the kernel work.

Gate G0: report the numbers and the profile to the owner. If the parity gate already passes, run the token-bucket screen and 3 replay tickets for a first quality and time signal.

### Phase 1: proof of concept of the module (about 1 week)

1.1 Turn F:\ai-models\titan-moe into a git repository. Pin the llama.cpp source at commit 88405c1af, the commit of build 13171, and write build.cmd (Visual Studio Build Tools 2022, CUDA 12.9, Ninja, compute capability 5.2). Before any change, the build from source must reproduce the Phase 0 numbers of build 13171 within 5 percent. The pin moves only between phases, and the Phase 0 benchmark is rerun after every move.

1.2 Kernel micro-benchmark in bench\: one program that times a kernel on synthetic tensors of the real sizes (Qwen4 expert and trunk matrices, batch 1 to 8 and 512 to 4096), reports the bytes of weights read per second as a share of the card's 336 GB/s, and checks the output against a CPU reference. First measurements: the stock llama.cpp kernels on this card.

1.3 Free routes first: options that already exist in the llama.cpp build (the cuBLAS FP32 route for large batches, AVX-VNNI on the CPU side), measured with both benchmarks.

1.4 First own piece: the top item of the 0.7 profile. If it is GPU math, it is a kernel, written in kernels\ and wired in through adapter\; the expected candidate is the quantized matrix-vector product with an integer dot product built for these cards. If it is expert upload, it is the overlapped upload from part 2 of the module.

1.5 End to end: the Phase 0 benchmark and the exactness check with the module in place.

Gate G1 (the proof of concept): the module gate from section 5. If the micro-benchmark shows that the stock kernels are already near the card's limits (above about 70 percent of the 336 GB/s), say so in the report and propose the scheduling changes as the main work of Phase 2. If the gate fails, the owner decides whether Phase 2 goes ahead.

### Phase 2: complete the module (rough estimate: 2 to 3 weeks)

Each item is its own small task with a before and an after benchmark file. The order follows the profile.

- 2a. Remaining kernels: the matrix-matrix product for prompt reading and draft verification, then any Qwen4-specific layer on a slow fallback.
- 2b. Overlapped expert upload for prompt reading.
- 2c. Pinned experts with the word table on disk. If the experts alone still do not fit pinned, this item is dropped.
- 2d. Warm expert cache from a saved profile of real Forge runs.
- 2e. Draft depth tuned on the new kernels.
- 2f. Planner and calibration.
- 2g. Start-up gate and self-test.
- 2h. Builds for compute capability 5.0, 6.0 and 6.1. They must compile; they stay marked unverified until someone passes the self-test on such a card. The owner has no other old card for testing (2026-12-11).
- 2i. Prompt cache sized for our RAM, plus the harness fix from 0.6.
- 2j. Windows memory setup: a fixed page file and large pages. This changes system settings and is done only after the owner agrees.
- 2k. Lossy options, each behind the quality gate: 4-bit KV, deferral of 1 to 2 experts, fewer active experts.
- 2l. Fallback if RAM or speed fails with the Q3 file: a smaller file of the same model (UD-Q2_K_XL class). It must pass the same quality gate.

Gate G2: the parity gate must pass. Stop adding items when the stretch target is met, or when two items in a row gain less than 5 percent.

### Phase 3: standalone setup and VibeOps

- The standalone folder: binaries for compute capability 5.0, 5.2, 6.0 and 6.1, build script, planner, serve.cmd (OpenAI API on 127.0.0.1:8080), benchmark, self-test, and a README with the measured numbers.
- VibeOps: a local-lane preset for the model with stall and step timeouts sized from the measured speeds, and the harness fix.
- Acceptance: the 15-ticket replay (hidden-test passes and time per ticket against the best 9B), an 8-hour soak without slowdown or out-of-memory, a server crash and restart in the middle of a run, a run with Docker Desktop left open, and a cold start after a reboot.

### Later, not planned in detail

- FP8 and NVFP4 checkpoints decoded in software on old cards.
- AMD and Intel cards.
- Our own engine on top of the kernel library.
- Offering changes to upstream llama.cpp, only when the owner says so.

## 10. Expectations (estimates, not promises)

- Generation: with all experts on the CPU the limit is RAM speed, about 25 tok/s. Qwen3.6-35B-A3B measured 22 tok/s here. Each share of expert use served from the VRAM cache removes that share of CPU work. With 40 to 60 percent of expert use served from VRAM, 30 to 45 tok/s is plausible before speculative decoding.
- Prompt reading: each chunk moves nearly all experts (about 17 GB) over PCIe 3.0, which takes about 2 seconds at best, and the fallback matrix kernels on Maxwell are slow. Larger chunks spread the upload over more tokens. 100 to 300 tok/s is plausible. Laguna-XS (33B) read at 131 tok/s here on default settings.
- Kernel gain: the reference points in section 3 suggest that fallback code leaves up to about a factor of two on old cards. How much of that is reachable on Maxwell is what the proof of concept measures.
- The 35B model may use more tokens or more turns per ticket than a 9B model. Only the replay shows the real time per ticket.

## 11. Risks

- The stock fallback kernels may already be close to what Maxwell can do. Then the module's gain comes from scheduling, planner and packaging, and the 20 percent module gate may fail on kernels alone. Gate G1 makes this visible after one week.
- Qwen4's recurrent layers and sparse attention may run on slow fallback kernels on sm_52, which adds kernel work.
- llama.cpp changes quickly. Mitigation: our code in its own files, a pinned commit, small changes to llama.cpp files, and an update of the pin only between phases.
- Only one old card for testing. Other cards stay unverified until someone runs the self-test on them.
- RAM: experts, prompt cache, VibeOps and the harness together may push Windows into swapping. Mitigation: resident budgets, a small `--cache-ram`, and peak RAM recorded in every benchmark.
- Speeds may stay under the parity gate. Then 35B stays dropped as a worker; the kernel library, the benchmark and the harness cache fix remain useful.
- A 3-bit 35B model may not beat a 4-bit 9B model on our tickets. The quality gate decides.

## 12. Bakeoff chain

OxCoder finishes its last tickets first. After that the module work has the GPU, as the owner offered on 2026-12-11. Module runs and bakeoff runs never share the card, because a second model distorts both. The defiant-fable and deepseek-fixed runs can be slotted in at any gate if the owner wants those results sooner. The download (0.1) and the audit (0.6) need no GPU and run in the meantime.

## 13. Left to the builder

- The exact files and the token counting used to build the benchmark prompts.
- The order of the sweep inside 0.4 and how many repeats each setting needs for a stable number.
- The profiling method in 0.7 (llama.cpp's own timing output, a timing build, or a GPU profiler).
- The C interface of the kernel library, as long as it carries no llama.cpp types.
- How the planner is written (Node, like the replay harness).
- Work follows the repository's execution method: the planner writes fully specified tasks, a cheaper model implements them, and every task has a review gate and a measured before and after.

## 14. Open questions for the owner

- Answered 2026-12-11: no other old card is available for testing. Only the TITAN X is verified.
- The module's name. "titan-moe" is a working name.
- Agreement to the Windows changes in 2j, asked again when that item comes up.

## 15. Calls made by the planner (not owner decisions)

- First cards: NVIDIA Maxwell and Pascal, compute capability 5.0 to 6.1, through CUDA 12.
- The module gate of 20 percent against the best stock configuration.
- No Strata build as a measuring stick; Strata is read for ideas only.
- FP8 and NVFP4 formats later, not in the first version.
- UD-Q3_K_XL as the test file; a smaller file only as a fallback behind the quality gate.
- Gates defined on model time per generated token from our own logs; both models compared at the same R; speculative decoding counts toward speed.
- Lossless settings first; lossy options only behind the quality gate.
- The first step after the download is a smoke test, not the sweep.
- The module gate counts kernels and scheduling together, and every gate needs the owner's go before the next phase.
- The meaning of "unchanged answers" in section 5.
- llama.cpp is pinned at the commit of build 13171.
- Implementers do not see third-party kernel source.
- The repository lives at F:\ai-models\titan-moe and is not pushed.
- The bakeoff pauses after OxCoder.
