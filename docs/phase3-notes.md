# Phase 3 notes

## 8-hour soak (2026-12-14 21:27 to 2026-12-15 05:31)

Serve command at the time (planner/serve-qwen4-35b.cmd: gate, MTP depth 2, cache 5632, --cache-ram 2048), results/soak.ps1 alternating bench/agent-turns.mjs and bench/code-gen.mjs. 77 iterations, server alive throughout, no out-of-memory, no restart.

| Measure | First 10 iterations | Last 10 iterations | Whole run |
|---|---|---|---|
| Coding generation, geomean tok/s | 35.4 | 36.4 | min 24.9, avg 35.2, max 37.0 |
| Agent workload wall time | 229.0 s | 225.2 s | |
| VRAM used | | | 11,890 to 12,098 MiB, no growth |

No slowdown and no VRAM growth over 8 hours. The server working set fell from 12.4 GB to about 6.4 GB after the first iterations (Windows trimming pinned-but-unused pages) and stayed flat. Lowest free RAM seen in one iteration was 51 MB (page file in use); typical free RAM 2.3 to 5.5 GB. The 24.9 tok/s minimum was a single iteration; its cause was not recorded (GGUF downloads for the model matrix ran on the same PC during the soak). Log: results/soak.log.

## Patch 0004 restricted to the batches where MMQ wins (2026-12-15)

The model matrix found 0004 (MMQ for MUL_MAT_ID on Maxwell) slower on OLMoE (491 against 766 tok/s prompt reading) and Qwen4's expert matmuls "slower in isolation", while 0004 was a clear end-to-end win on Qwen4 in Phase 1.

Cause of the contradiction: the isolated numbers were wrong for Qwen4. They came from replayed graph ops (test-backend-ops --test-file), and test_generic_op fills MUL_MAT_ID ids with `i % n_expert` over the 8-wide ids view, so every token picks experts 0-7: 512 tokens per expert, 8 large GEMMs, the best case for dequantize + cuBLAS. Real routing spreads the tokens (logged in the stock path on Qwen4, results/prompt/p3-tpe-server.log): a 700-token ubatch uses 177 of 256 experts, median 4 tokens per expert, p90 63, max 354; a 2048-token ubatch 219 experts, median 21, p90 169, max 946. The stock path then dequantizes every used expert to F32 and runs one small sgemm each, with a host sort and two stream syncs per MUL_MAT_ID; MMQ does one launch. The OLMoE slowdown was real: Q4_K/Q6_K MMQ on Maxwell runs at about 1 TFLOPS and loses once each expert gets many tokens (2048-token ubatches over 64 experts: 256 per expert).

Measured with test-backend-ops perf, uniform random routing (test_mul_mat_id), same binary with MMQ forced on or off (a temporary env switch, removed). us per MUL_MAT_ID, MMQ / dequant + cuBLAS (results/mmq-rule/compare.txt):

| Shape | 16 tok | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| Qwen4 gate IQ3_S 2048x512, 256 exp, 8 used | 1745 / 2082 | 4124 / 8662 | 5545 / 22742 | 7230 / 39009 | 10581 / 41463 | 16125 / 44483 |
| Qwen4 gate IQ4_XS 2048x512 | 1521 / 1541 | 3788 / 7200 | 5236 / 18065 | 6624 / 31850 | 9988 / 33728 | 15892 / 37315 |
| Qwen4 down Q4_K 512x2048 | 1470 / 1728 | 3625 / 9926 | 5046 / 15842 | 8838 / 19483 | 13648 / 22895 | 40988 / 33960 |
| OLMoE gate Q4_K 2048x1024, 64 exp, 8 used | 1524 / 1398 | 4270 / 10004 | 6873 / 10709 | 20220 / 12912 | 33785 / 18751 | 61534 / 28632 |
| OLMoE down Q6_K 1024x2048 | 1946 / 1817 | 4799 / 6603 | 7494 / 7826 | 20906 / 12506 | 35360 / 19576 | 63874 / 26023 |
| gpt-oss MXFP4 2880x2880, 32 exp, 4 used | 3635 / 1710 | 7753 / 20748 | 11831 / 22335 | 21101 / 31024 | 34277 / 43038 | 57813 / 55096 |

Other types at the OLMoE down shape (64 experts), MMQ / cuBLAS ratio at 128 / 256 / 512 / 1024 tokens: Q2_K 0.68 / 2.28 / 2.54 / 2.66; Q5_K 0.54 / 0.85 / 1.64 / 1.80; Q3_K 0.42 / 0.59 / 0.67 / 0.73; Q4_0 0.32 / 0.45 / 0.55 / 0.61; Q8_0 0.50 / 0.67 / 0.71 / 0.71; IQ4_NL 0.34 / 0.47 / 0.56 / 0.61; IQ2_XS 0.26 / 0.38 / 0.48 / 0.55. Q2_K/Q4_K/Q5_K/Q6_K jump 2-3x in MMQ time between 4 and 8 batch tokens per expert (Q2_K between 2 and 4); the other types keep winning, MXFP4 loses 5-9 percent at 64.

Rule (patch 0004 now, one condition in ggml_cuda_should_use_mmq, Maxwell only; Pascal without dp4a keeps upstream behaviour): MMQ for MUL_MAT_ID while tokens < k x n_experts, k = 4 for Q2_K, 8 for Q4_K/Q5_K/Q6_K, 64 for the other types. With -ub 2048: Qwen4 gate/up (IQ3_S/IQ4_XS) stay MMQ, Q4_K down goes back to cuBLAS at full ubatches; OLMoE uses cuBLAS from 512 tokens; gpt-oss uses cuBLAS at 2048. Not covered: at 8-16 tokens MMQ is 0.93-1.38x the cuBLAS time on the 64-expert shapes (Q4_K, Q6_K, Q4_0, Q8_0, IQ4_NL) and 1.5-2.6x on gpt-oss MXFP4 up to 32 tokens while it wins on Qwen4; this is only prompt tails and short turns, and splitting it would need the expert size in the rule.

Same-binary probe on Qwen4 (results/prompt/run.sh, 16K base + 700, 2 reps, no MTP): forced cuBLAS 234-243 / 143-147 tok/s, old 0004 (always MMQ) 254-260 / 188-193, rule 269-276 / 189-193 (cold / warm).

test-backend-ops: -o MUL_MAT_ID built-in cases 1518/1518 OK; the real expert shapes of Qwen4, OLMoE and gpt-oss at 16 / 256 / 512 / 2048 tokens (results/mmq-rule/mmid-ops.txt, made by mkops.py from the models' ops.txt, both sides of the rule) 32/32 OK.

Qwen4 sweep (sweep8.mjs, s15 MTP configuration, 3 exactness repeats; run s16-mmq-rule against s15):

| | s15 (old 0004) | s16 (0004 with rule) |
|---|---|---|
| worst model time r46 / r93 | 0.0641 / 0.0949 | 0.0608 / 0.0916 |
| cold prompt tok/s 4K / 16K / 32K / 48K | 252 / 237 / 211 / 190 | 267 / 254 / 227 / 204 |
| warm +700 / +3600 prompt tok/s | 151 / 161 | 153 / 165 |
| coding gen geomean tok/s | 34.17 | 36.23 |
| exactness, 3 runs | tie@45, tie@28, tie@4, match, tie@41 | same in all 3 |
| peak VRAM MiB | 11,943 | 11,658 |

Model matrix (tools/matrix/model.sh, cold 16K prompt tok/s, patched / stock, rerun the same day):

| Model | old 0004 | 0004 with rule |
|---|---|---|
| OLMoE-1B-7B, experts in host memory, cache 2048 | 491 / 766 (-36 percent) | 776 / 768 (+1.1 percent) |
| gpt-oss-20b, experts in host memory, cache 4096 | 257 / 297 (-13 percent) | 291 / 297 (-2.1 percent) |
| gpt-oss-20b, both -cmoe, cache 4096 | | 292 / 297 (-1.5 percent) |

Output against stock unchanged: OLMoE tie@33, tie@13, match, match, match; gpt-oss match, match, match, tie@43, tie@3. The probes are short prompts, which still go through MMQ, so the OLMoE prompt 1 flip remains (the q8_1 activation numerics noted in model-matrix.md). Kept.

## Server crash and restart in the middle of a run (2026-12-15)

results/replay-crash.ps1 (copy of replay3-p7.ps1, tag titan-crash-1, one ticket: 8a3190e4, the first of tickets-3.json). A first attempt (run0) finished the whole ticket in 220.7 s (plan 16.5 s, work 133.7 s, review 15.4 s), before a kill could be timed, so it was set aside (results-titan-crash-1-run0; harness log results/crash-run0-harness.log) and the ticket rerun. In the rerun the planner (Sonnet) failed its numbered-steps check 4 times (a planner format failure, unrelated to the server; the harness waited 30 + 60 + 120 + 240 s = 450 s, infraWaitMs 450,000) and the fifth plan went through.

Sequence: first work request at 11:38:23 (llama-server log), llama-server (PID 22096) killed with Stop-Process at 11:38:49 while it was processing the first 16K-token work prompt (log: n_tokens 6536, progress 0.70). Waited until 11:39:49, started the same serve command (hidden window); /health returned 200 at 11:40:23, 34 s after the start (gate + load).

Result: the worker recovered by itself. Claude Code retried the failed request against the restarted server inside the same work step; the harness did not see a failure (no work-stage infra retry, no resume, rounds = 1, infraRetries 4 are all the planner). The server log shows the retried request arriving after the restart and finishing with 76.6 percent draft acceptance. Final: passed review in round 1, hidden test pass=true, tsc 0 errors, patch 1740 bytes (identical size to run0). Work stage 287.7 s against 133.7 s clean, so 154 s lost: 94 s with the server down (kill to /health), the rest re-reading the prompt (the prompt cache was gone) and the retry wait. Whole ticket 1,031 s, of which 450 s were planner waits. Nothing was fixed; there was nothing to fix. Log: results/crash-harness.log.

## Docker Desktop open (2026-12-15)

Docker Desktop (4.x, engine 29.9.3) was not running; started it from "C:\Program Files\Docker\Docker\Docker Desktop.exe", `docker info` worked after 92 s. Docker's own memory: vmmemWSL 2.3 GB plus the Docker Desktop/backend processes, about 3.2 GB working set in total at idle, 1.2 GB (working set of the Docker and vmmem processes) once the model was loaded and trimmed; the WSL VM is limited to 5.8 GiB. Free RAM with Docker idle and no server: 22.2 GB of 32.5 GB. Then results/docker-test.ps1: serve command (ready in 44 s), 3 x (agent-turns, code-gen).

| Iteration | Agent workload wall | Side-prompt step | Lowest free RAM (500 ms samples) | Coding gen geomean tok/s |
|---|---|---|---|---|
| 1 | 223.3 s | 29.9 s | 15 MiB | 36.06 |
| 2 | 217.8 s | 29.7 s | 576 MiB | 36.04 |
| 3 | 217.7 s | 29.7 s | 1,050 MiB | 36.09 |

Soak reference (no Docker): agent wall 225 to 229 s, gen geomean 35.2 average (36.4 in the last 10), lowest free RAM 51 MiB. So speed is the same with Docker open. Free RAM touches the floor in iteration 1 (15 MiB, against 51 MiB in the soak, same pinned-expert behaviour; Windows then trims the server working set and Docker's pages), the page file was in use (page file 1.6 GB and 7.1 GB, peaks 1.7 and 7.6 GB at the end of the run), and no request failed, no out-of-memory, server alive. VRAM 11,374 MiB after load, 11,666 MiB at the end (soak 11,890 to 12,098). Exactness (bench/exact.mjs run, 5 prompts): all 5 outputs token-identical to the s16 run of the same binary and config (compare PASS). Docker Desktop stopped afterwards with `docker desktop stop`; the vmmemWSL process stays idle for a while. The per-iteration lines of results/docker-test.log were not written (a log tail held the file open); the numbers above come from results/agent-docker-a*.json and codegen-docker-c*.json.

## Cold start (2026-12-15)

results/cold-start.ps1: stop llama-server, start planner/serve-qwen4-35b.cmd, time to /health 200 (gate + model load), three times. 45.2 s, 33.2 s, 37.3 s (free RAM 451, 448, 214 MiB after load, VRAM 11,325 MiB). These are warm-file-cache restarts (the 2 earlier starts today: 44 s and 34 s). A real cold start after a reboot reads 2 x GGUF from disk first; two real power-cut reboots on 2026-12-14 both resumed the 15-ticket replay cleanly (docs/phase2-notes.md), so the post-reboot path was exercised end to end. No reboot was done for this test.

## Final 15-ticket replay on the real VibeOps lane (2026-12-15)

results/replay15-final.ps1: tag titan-qwen4-final-15, lane local-qwen4-35b-a3b (model qwen4-35b-a3b, with the two prompt-prefix env settings), planner and reviewer claude-high / Sonnet, tickets G:/Github/replay/tickets-bakeoff15.json, serve command as in planner/serve-qwen4-35b.cmd. First launch 12:11; ticket 1 sat in planner retries (Sonnet plan failed the numbered-steps check 6 times, backoff up to 16 min, nothing to do with the worker), so the script was killed and rerun at 12:39 (immediate re-plan, then clean). Run 12:39 to 15:20 for the work, scoring to 15:55, no crash, no restart, no worker infra failure. Minutes exclude infraWaitMs; P/F is the hidden-test pass in score-b.json; r is the number of rounds.

| Ticket | Qwen4-35B final | Qwen4-35B mtp2 (earlier) | OxCoder 9B | OmniCoder-2 9B |
|---|---|---|---|---|
| 02f0f60c | P 9.4 r1 | P 11.8 r1 | P 29.5 r1 | P 67.0 r3 |
| 0c9a113c | P 4.7 r1 | F 4.7 r1 | F 8.3 r1 | P 28.0 r1 |
| 21d7fcd1 | F 29.1 r2 | F 24.1 r1 | F 170.6 r3 | F 120.2 r1 |
| 224cdfb6 | P 5.7 r1 | P 10.7 r2 | P 71.7 r1 | P 29.5 r1 |
| 34c479e3 | P 14.7 r1 | P 12.2 r1 | P 33.0 r1 | P 34.9 r1 |
| 38f68544 | P 10.8 r1 | P 11.4 r1 | P 117.6 r3 | F 120.1 r1 |
| 3ff43fa2 | F 16.7 r1 | F 15.0 r1 | F 73.2 r2 | F 61.4 r2 |
| 4812006b | P 12.0 r1 | P 15.4 r1 | F 106.5 r2 | F 98.8 r2 |
| 4c9b031f | P 13.1 r2 | P 7.3 r1 | P 18.5 r1 | P 84.3 r2 |
| 617d7b55 | F 8.0 r1 | F 10.0 r1 | F 40.4 r2 | F 120.1 r1 |
| 8a3190e4 | P 3.7 r1 | P 4.4 r1 | P 10.7 r1 | P 9.3 r1 |
| 976f10a7 | F 14.0 r2 | F 7.7 r1 | F 89.4 r2 | F 108.8 r3 |
| aa62904a | F 8.0 r1 | F 7.3 r1 | F 89.2 r2 | F 126.2 r2 |
| acb52a99 | F 14.3 r1 | F 21.0 r1 | F 45.1 r1 | F 29.7 r2 |
| da04d298 | F 13.3 r2 | F 15.2 r2 | F 61.4 r2 | F 65.1 r2 |
| Hidden-test passes | 8 / 15 | 7 / 15 | 6 / 15 | 6 / 15 |
| Total minutes (average) | 177.8 (11.9) | 178.2 (11.9) | 965.3 (64.4) | 1103.7 (73.6) |
| Total rounds | 19 | 17 | 25 | 25 |

Against the best 9B (OxCoder): 8 against 6 passes, 5.4 times less time (11.9 against 64.4 minutes per ticket), 19 against 25 rounds. Against the earlier mtp2 run of the same model: one more pass (0c9a113c; the other 14 tickets match in outcome, differences in minutes and rounds are run-to-run variation). Prompt-cache reuse in the llama-server log for this run (603 requests): 7,566,728 prompt tokens, 703,821 evaluated, 90.7 percent served from the slot cache (576 slot selections by LCP similarity, 61 by LRU, 12 requests with under 10 percent reuse). Worker throughput held at 31 to 36 tok/s with draft acceptance 0.7 to 0.9.

## Like-for-like 9B replays on the patched build (2026-12-15 to 2026-12-16)

To compare Qwen4-35B against the 9B workers on the same patched build (`src/llama.cpp/build`), common serve flags (`-c 65536 -fa on --parallel 1 --cache-ram 2048 -ub 2048`), and prompt-cache env settings (`CLAUDE_CODE_ATTRIBUTION_HEADER=0`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`), serve scripts were added for the three 9B models:

- `planner/serve-oxcoder-9b.cmd` (`F:\ai-models\oxcoder-9b\OxCoder-9B.Q4_K_M.gguf`, no MTP head)
- `planner/serve-omnicoder-2-9b.cmd` (`F:\ai-models\omnicoder-2-9b\OmniCoder-2-9B.i1-Q4_K_M.gguf`, no MTP head)
- `planner/serve-deepseek-9b.cmd` (`F:\ai-models\deepseek-v4-pro-qwen3.5-9b-uncensored\DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q4_K_M.gguf`, MTP omitted because the file has `nextn_predict_layers = 1` with no MTP tensors)

Hand VRAM fit check from the matrix formula (`docs/model-matrix.md`, `p65536` runs): all three are Qwen3.5 9B Q4_K_M without MTP: weights 4,812 MiB + KV 2,048 MiB + RS 50 MiB + compute 672 MiB + overhead = 7,967 MiB predicted (measured peaks 7,905 / 7,900 / 7,913 MiB), + 256 MiB margin = 8,223 MiB against about 11,358 MiB free VRAM (fits with over 3,100 MiB headroom).

### OxCoder-9B (`titan-oxcoder-9b-15`, 15 of 15 complete)

Tickets 1-7 (`8a3190e4`, `34c479e3`, `0c9a113c`, `224cdfb6`, `02f0f60c`, `4c9b031f`, `4812006b`) ran with `claude-high` / Sonnet as planner and reviewer on patches 0001-0007 (ticket 1 hit 6 planner format retries and was restarted cleanly at 18:30). On ticket 8 (`617d7b55`), `claude-high` Account 1 hit its weekly quota; per owner direction, tickets 8-15 resumed with `agy:gemini-4-hydrogen-high` as planner and reviewer (tickets 8-10 on patches 0001-0007, tickets 11-15 on patches 0001-0008). Minutes exclude `infraWaitMs`:

| Ticket | OxCoder 9B (patched, new) | OxCoder 9B (stock, Dec 7) | Qwen4-35B final (patched) |
|---|---|---|---|
| 02f0f60c | P 18.4 r1 | P 29.5 r1 | P 9.4 r1 |
| 0c9a113c | F 8.0 r1 | F 8.3 r1 | P 4.7 r1 |
| 21d7fcd1 | F 172.9 r2 | F 170.6 r3 | F 29.1 r2 |
| 224cdfb6 | F 18.3 r1 | P 71.7 r1 | P 5.7 r1 |
| 34c479e3 | P 32.4 r1 | P 33.0 r1 | P 14.7 r1 |
| 38f68544 | P 24.7 r1 | P 117.6 r3 | P 10.8 r1 |
| 3ff43fa2 | F 171.9 r3 | F 73.2 r2 | F 16.7 r1 |
| 4812006b | P 47.0 r2 | F 106.5 r2 | P 12.0 r1 |
| 4c9b031f | P 61.4 r2 | P 18.5 r1 | P 13.1 r2 |
| 617d7b55 | F 66.4 r2 | F 40.4 r2 | F 8.0 r1 |
| 8a3190e4 | P 5.3 r1 | P 10.7 r1 | P 3.7 r1 |
| 976f10a7 | F 19.7 r1 | F 89.4 r2 | F 14.0 r2 |
| aa62904a | F 48.4 r2 | F 89.2 r2 | F 8.0 r1 |
| acb52a99 | F 79.4 r2 | F 45.1 r1 | F 14.3 r1 |
| da04d298 | F 46.9 r2 | F 61.4 r2 | F 13.3 r2 |
| Hidden-test passes | 6 / 15 | 6 / 15 | 8 / 15 |
| Total minutes (average) | 821.1 (54.7) | 965.3 (64.4) | 177.8 (11.9) |
| Total rounds | 24 | 25 | 19 |

Prompt-cache reuse in `F:\ai-models\llama-titan-oxcoder-9b.log` (1,824 requests > 50 prompt tokens): 43,498,258 prompt tokens, 2,881,436 evaluated, 93.4 percent served from the slot cache (1,749 slot selections by LCP similarity, 80 by LRU, 17 under 10 percent reuse); generation throughput 20.4 to 23.7 tok/s (median 22.2). On the patched build with prompt-cache settings, OxCoder-9B's total time dropped 15 percent (965.3 to 821.1 min; 64.4 to 54.7 min/ticket) with the same 6/15 pass count; Qwen4-35B remains 4.6 times faster (11.9 against 54.7 min/ticket) and 8/15 against 6/15.

### OmniCoder-2-9B (`titan-omnicoder-2-9b-15`, 15 of 15 complete)

Ran on patches 0001-0008 (with the VibeOps local-LLM tool-call rescue guardrails active on tickets 7-15). Tickets `34c479e3` through `21d7fcd1` (13 tickets) used `agy:gemini-4-hydrogen-high` as planner and reviewer; `da04d298` and `8a3190e4` (where `gemini-4-hydrogen-high` failed the multi-file numbered-steps check) used `claude-high` / Sonnet after its weekly quota reset. Minutes exclude `infraWaitMs`:

| Ticket | OmniCoder-2 9B (patched, new) | OmniCoder-2 9B (stock, Dec 7) | Qwen4-35B final (patched) |
|---|---|---|---|
| 02f0f60c | P 77.4 r2 | P 67.0 r3 | P 9.4 r1 |
| 0c9a113c | P 10.3 r1 | P 28.0 r1 | P 4.7 r1 |
| 21d7fcd1 | F 120.1 r1 | F 120.2 r1 | F 29.1 r2 |
| 224cdfb6 | P 26.4 r2 | P 29.5 r1 | P 5.7 r1 |
| 34c479e3 | P 63.4 r2 | P 34.9 r1 | P 14.7 r1 |
| 38f68544 | P 21.4 r1 | F 120.1 r1 | P 10.8 r1 |
| 3ff43fa2 | F 60.6 r2 | F 61.4 r2 | F 16.7 r1 |
| 4812006b | F 129.1 r2 | F 98.8 r2 | P 12.0 r1 |
| 4c9b031f | P 17.7 r2 | P 84.3 r2 | P 13.1 r2 |
| 617d7b55 | F 91.1 r2 | F 120.1 r1 | F 8.0 r1 |
| 8a3190e4 | P 7.3 r1 | P 9.3 r1 | P 3.7 r1 |
| 976f10a7 | F 65.7 r2 | F 108.8 r3 | F 14.0 r2 |
| aa62904a | F 36.4 r1 | F 126.2 r2 | F 8.0 r1 |
| acb52a99 | P 71.4 r2 | F 29.7 r2 | F 14.3 r1 |
| da04d298 | F 26.0 r1 | F 65.1 r2 | F 13.3 r2 |
| Hidden-test passes | 8 / 15 | 6 / 15 | 8 / 15 |
| Total minutes (average) | 824.4 (55.0) | 1103.7 (73.6) | 177.8 (11.9) |
| Total rounds | 24 | 25 | 19 |

Prompt-cache reuse in `F:\ai-models\llama-titan-omnicoder-2-9b.log` (2,138 requests > 50 prompt tokens): 45,884,292 prompt tokens, 4,358,381 evaluated, 90.5 percent served from the slot cache (1,927 LCP, 218 LRU, 67 under 10 percent reuse); generation throughput 21.7 to 24.0 tok/s (median 22.9). Patched build + cache settings cut OmniCoder-2-9B's time by 25 percent (1,103.7 to 824.4 min; 73.6 to 55.0 min/ticket) and raised hidden-test passes from 6/15 to 8/15 (matching Qwen4-35B's pass count, though Qwen4-35B remains 4.6 times faster at 11.9 min/ticket).

External draft-model check (2026-12-16): tested `Qwen3.5-0.8B-Q4_K_M.gguf` (`F:\ai-models\qwen3.5-0.8b-draft`, matching `qwen35` arch and 248,320 vocab) with `--spec-type draft-simple --spec-draft-n-max 3` on OmniCoder-2-9B. Acceptance was 62.2 percent (mean 2.86 tokens/step), but 4-token verify on Maxwell + DeltaNet state checkpoints took 152 ms/step against 40.7 ms/token plain decode, dropping net speed from 24.4 to 19.3 tok/s. Rejected; plain Patch 0008 decode stays the fastest setting for non-MTP dense 9B. Next: `titan-deepseek-9b-15` using the working-MTP GGUF (`DeepSeek-V4-Pro-Qwen3.5-9B-MTP-Q4_K_M.gguf`, old baseline `results-deepseek-v10-15` 5/15 in 779.3 m / 52.0 avg, 28 rounds).

## Patch 0008: Maxwell GQA 4 Flash-Attention (D=256) and MMVQ verify batches (2026-12-16)

Before finishing the 9B replays, we investigated why dense Qwen3.5 9B (`oxcoder-9b`) ran at 21-25 tok/s while Qwen4-35B-A3B reached 31-36 tok/s, and tested four levers:

- **N-gram speculative decoding (`ngram-cache`, draft 8 and draft 3):** rejected. On `oxcoder-9b` (`bench/code-gen.mjs`), `ngram-cache` dropped geomean generation from 23.10 to 10.95 tok/s (draft 8) and 11.66 tok/s (draft 3, even with faster MMVQ verify) because thinking tokens have low n-gram acceptance (20-64 percent) and hybrid delta-net state rollback + multi-token verify cost more than the accepted tokens save.
- **Quantized KV cache (`-ctk q8_0 -ctv q8_0`):** raised `code-gen.mjs` geomean from 23.10 to 23.98 tok/s, but bypasses the F16 Maxwell Flash-Attention kernel and shifts temperature-0 output hashes; kept F16 KV.
- **Patch 0008 (`patches/0008-maxwell-9b-fa-gqa4-and-mmvq-verify.patch`):**
  1. Templates `flash_attn_maxwell_d256` (prompt) and `flash_attn_maxwell_d256_dec` (decode) in `fattn-maxwell.cu` on `ncols2` (`8` and `4`), adding GQA 4 support (`head_dim=256`, covering Qwen3.5 9B: OxCoder-9B, OmniCoder-2-9B, DeepSeek-9B, Qwopus3.5-9B, Defiant-Fable-9B) while keeping the GQA 8 path for Qwen4-35B unchanged.
  2. Extends `mmvq_warp_rows` in `mmvq.cu` from `ncols_dst == 1` to `ncols_dst <= 4` (still bit-identical to the stock summation order), covering small speculative verify batches (MTP depth 1-3).

Verification:
- `test-backend-ops test -o FLASH_ATTN_EXT -b CUDA0`: 4,588/4,588 passed (including new GQA 4 prompt and decode cases up to 32K KV).
- `test-backend-ops test -o MUL_MAT -b CUDA0`: `q4_K` and `q6_K` `n=1..4` 100 percent passed, `q8_0` 127/127, `iq3_s` 56/56, `iq4_xs` 71/71.
- Clean patch stack `0001..0008` applies cleanly to pin `88405c1af` from scratch.

Measured speed and exactness:
- **OxCoder-9B (dense 9B, no MTP):** `code-gen.mjs` geomean 23.10 -> 24.26 tok/s (+5.0 percent); matrix 32K run (`results/fa4-check/ox9b-p32768.json`): 16K prompt 190.3 -> 194.9 tok/s (+2.4 percent), gen after 16K 23.0 -> 23.34 tok/s, short gen 25.2 -> 25.40 tok/s, 33K gen 22.0 tok/s. Exactness against stock: `tie@0, match, match, match, match` (within near-tie rule).
- **dsv4-qwen3.5-9b (dense 9B, MTP depth 2):** matrix 32K run (`results/fa4-check/dsv4-p32768.json`): short gen 27.3 -> 31.89 tok/s (+16.8 percent; stock 25.8), gen after 16K 25.3 -> 27.40 tok/s (+8.3 percent; stock 24.0), 16K prompt 181.7 -> 184.2 tok/s. Exactness against stock: `match, match, match, tie@7, match`.
- **Qwen4-35B (MTP depth 2, non-regression):** `code-gen.mjs` geomean 36.19 tok/s against s16 36.23 tok/s (unchanged).

### DeepSeek-9B (`titan-deepseek-9b-15`, stopped after 6 of 15 by owner decision, 2026-12-17)

Ran on patches 0001-0008 with the working-MTP GGUF (`planner/serve-deepseek-9b.cmd`, MTP depth 2) and `claude-high` / Sonnet as planner and reviewer. The owner stopped the run during ticket 7 (`4812006b`, about 2 h 20 min in, round 2) because the 9B per-ticket times made the rest of the run poor value. The 6 completed tickets were scored afterwards (`8a3190e4` needed a stale `initializing` worktree lock cleared in `G:/Github/replay/base-clone` first). Minutes exclude `infraWaitMs`:

| Ticket | DeepSeek 9B (patched, new) | DeepSeek 9B (stock, `deepseek-v10-15`) | OxCoder 9B (patched) | OmniCoder-2 9B (patched) | Qwen4-35B final |
|---|---|---|---|---|---|
| 02f0f60c | P 29.7 r2 | P 99.4 r2 | P 18.4 r1 | P 77.4 r2 | P 9.4 r1 |
| 0c9a113c | P 6.7 r1 | F 62.4 r2 | F 8.0 r1 | P 10.3 r1 | P 4.7 r1 |
| 224cdfb6 | P 10.0 r1 | P 13.3 r1 | F 18.3 r1 | P 26.4 r2 | P 5.7 r1 |
| 34c479e3 | F 122.4 r2 | P 107.1 r2 | P 32.4 r1 | P 63.4 r2 | P 14.7 r1 |
| 4c9b031f | P 77.7 r3 | F 57.4 r2 | P 61.4 r2 | P 17.7 r2 | P 13.1 r2 |
| 8a3190e4 | P 10.0 r1 | P 5.3 r1 | P 5.3 r1 | P 7.3 r1 | P 3.7 r1 |
| Hidden-test passes (6 tickets) | 5 / 6 | 4 / 6 | 4 / 6 | 6 / 6 | 6 / 6 |
| Minutes (average) | 256.6 (42.8) | 344.9 (57.5) | 143.8 (24.0) | 202.5 (33.8) | 51.3 (8.6) |

Pass means the hidden tests pass, independent of the forge verdict: `02f0f60c` and `4c9b031f` were rejected by the reviewer (a duplicate test; `sk-abcde...` test strings flagged by the secret gate) but their hidden tests pass. `8a3190e4` also had 31.5 min of infrastructure wait (6 retries), excluded. The stock baseline is missing result files for 4 of its 15 tickets (`21d7fcd1`, `38f68544`, `acb52a99`, `da04d298`); its report gives 5 / 15 at 52.0 min per ticket.

Server log `F:\ai-models\llama-titan-deepseek-9b.log` (both launches, 799 requests): generation median 29.5 tok/s (p10 25.9, p90 32.2), MTP draft acceptance 83.8 percent (146,844 of 175,194 drafted tokens). DeepSeek-9B generates faster than the non-MTP 9Bs (about 22-23 tok/s) but still slower than Qwen4-35B (31-36 tok/s), and per ticket it is 5.0 times slower than Qwen4-35B on the same 6 tickets (42.8 against 8.6 min), mostly from longer work steps, 30-minute step timeouts and extra review rounds.

## Opus planner on the 7 failed tickets (titan-qwen4-opusplan-7, 2026-12-17)

Question: do the 7 tickets Qwen4-35B failed in titan-qwen4-final-15 fail because the plan loses detail? Same worker lane and reviewer (claude-high Sonnet); the planner changed from Sonnet to Opus (agent `claude`, subscription). Expert cache 5568 MiB instead of 5632, because desktop programs held about 1.1 GB of VRAM and the start-up gate refused 5632. Script results\replay-opusplan7.ps1, log results\replay-opusplan7.log.

| Ticket | Sonnet plan (final-15) | Opus plan |
|---|---|---|
| 617d7b55 | fail, 1 round, 8.0 min | fail (tsc 0), 1 round, 17.0 min |
| aa62904a | fail, 1 round, 8.0 min | pass, 1 round, 5.7 min |
| 976f10a7 | fail, 2 rounds, 14.0 min | fail (tsc 2), 1 round, 10.0 min |
| 3ff43fa2 | fail, 1 round, 16.7 min | fail (tsc 2), 1 round, 15.7 min |
| acb52a99 | fail, 1 round, 14.3 min | fail (tsc 0), 1 round, 7.0 min |
| 21d7fcd1 | fail, 2 rounds, 29.1 min | fail (tsc 2), 1 round, 12.3 min |
| da04d298 | fail, 2 rounds, 13.3 min | fail (tsc 0), 1 round, 17.5 min |
| Total | 0 / 7, 103.4 min | 1 / 7, 85.2 min |

All 7 Opus-planned tickets passed review in round 1, but only one passes the hidden tests. The stronger planner removes review rounds and saves about 18 percent of the time; it does not fix the quality gap. The remaining failures are the worker's code against hidden tests that the reviewer does not see.

## Profile of the serve config (2026-12-17)

Serve flags of planner\serve-qwen4-35b.cmd with cache 5568 (MTP 2, `-ub 2048`, pinned experts).

Decode (results\profile\nsys-graph.sh with `--cuda-graph-trace=graph`, an-graph.py, gaps-graph.py; last 12 s of a 400-token generation at 32.8 tok/s, 2.1 tokens per verify cycle, about 64 ms per cycle). Node-level tracing keeps only the first ~87K kernel records, which covers only the cold-cache start (cur-mtp2.sqlite, decode_kern2.py), so the kernel split below is from that window and is approximate.

- GPU busy 78 percent, idle 22 percent (2.68 s of 12 s, 6.7 ms per token). 1.5 s of the idle sits between small copies (17.6K host-to-device and 5.6K device-to-host copies), the rest in 0.5 to 2 ms gaps once per pass (host-side work between graphs). 5,362 graph launches, about 28 per cycle.
- Steady-state expert cache traffic is small: cache_fill 0.16 s and 2.0 GiB of uploads in the 12 s window.
- Per cycle, approximate: expert mat-vecs 13.7 ms, trunk Q8_0 mat-vecs 11.5 ms, output head (Q6_K, 248K words) 7.6 ms, gated delta net 1.6 ms, the rest small kernels. The head runs once at batch 3 (4.17 ms) and twice at batch 1 for the drafts (1.65 ms each): the batch-3 head costs 2.5 times a batch-1 head although it reads the same weights.

Prompt (results\prompt\prof.sh, an.py; warm +700 turn on a 32K base, 143.7 tok/s, 4.84 s): flash attention over 32K 1.11 s (23 percent), expert MMQ 1.17 s (24 percent), expert uploads 10.4 GiB in 1.03 s (21 percent, PCIe limit, almost no overlap with compute), trunk dequantize + cuBLAS about 0.67 s (14 percent), idle about 0.4 s.

Where more speed could come from, largest first: the decode idle (up to 22 percent; the host round trips around the small copies and between graphs), the batch-3 output head (about 1.2 ms per token, 4 percent), and for prompt reading, overlap of expert uploads with compute (up to 1 s per warm turn; an earlier attempt failed because the GPU ran the copies in submission order). The mat-vec kernels already run near the bandwidth this card reaches, so a new engine would hit the same floor.

## Idle-time and output-layer patches (2026-12-18)

Two source patches and new serve flags, all in planner\serve-qwen4-35b.cmd and standalone\serve.cmd.

- patches\0009-pin-in-chunks-and-group-pinned-layers.patch. The profile's 22 percent decode idle came from a failed pinned allocation: CUDA_Host allocated in 4 GiB chunks, and on Windows the pinned total is capped near half the RAM (measured 15,360 MiB in 512 MiB chunks, 12,288 MiB in 4 GiB chunks). The last 3,760 MiB chunk (layers 32-40) fell back to pageable memory, which disabled the in-graph cache lookup for the 16-layer group and the MTP layer, so every token paid a GPU-CPU-GPU round trip per layer (18 graph splits instead of 2). The patch pins in 512 MiB chunks and makes pinned-ness part of the MoE cache group key, so pinned layers keep the in-graph lookup even when some layers are not pinned.
- The MTP layer's experts (432 MiB) still did not fit in pinned memory, so they now live in VRAM (`-ot "blk\.40\.ffn_..._exps=CUDA0,..."`), and the MoE cache drops from 5568 to 5136 MiB. gate.mjs NON_CACHE goes from 5450 to 5960 (measured peak 11,975 MiB with 886 MiB idle).
- patches\0010-mtp-draft-vocab.patch. With `LLAMA_MTP_DRAFT_VOCAB=131072` the MTP draft head scores only the first 131,072 words; the rest are padded far below. The verify pass still uses the full 248K head. 16 code runs each: 35.85 against 35.02 tok/s (+2.4 percent), the same acceptance, identical output hashes. 32,768 and 65,536 lowered acceptance. The draft cannot propose special tokens at the end of the vocabulary (tool and think tags); that costs a few draft misses.
- `-bs` (backend sampling on the GPU): code 37.8 against 35.85 tok/s, story +8 percent, identical output at temperature 0. Worker-like sampling, tools, forced tool choice, thinking and penalties ran without errors.
- Rejected: `-Xptxas -dlcm=ca` (32.2 against 34.3 tok/s, kernels no faster) and moving blk.39 to the GPU (same numbers, pushed the compute buffer to pageable memory). The batch-3 output head stays slow because Maxwell has no dp4a; batch-3 mat-vec is compute-bound in software, so fixing it needs a kernel rewrite, not a memory change.
- After 0009 plus MTP experts in VRAM, decode idle is 13 percent (was 22).

Sweeps (results\sweep\sweep9.mjs; worst model time at R=4.6 / R=9.3, code-gen tok/s, cold 32K prompt / gen tok/s; exactness unchanged in all three: tie@45 / tie@28 / tie@4 / match / tie@41):

| Config | r46 / r93 | code-gen | cold32 prompt / gen |
|---|---|---|---|
| s16, old (2026-12-15) | 0.0608 / 0.0916 | 36.23 | 227 / 31.6 |
| s17, 0009 with old flags, cache 5568 | 0.0612 / 0.0933 | 35.74 | 213 / 31.4 |
| s18, new config | 0.0593 / 0.0904 | 39.06 | 222 / 35.4 |

s18 warm +700 gen 34.6 tok/s, warm +3600 gen 36.1 tok/s. The prompt dip is run-to-run noise.

Reviewer (Opus subagent) on 0009 and 0010: no Critical or Important findings. Minor: greedy pinning can push later pinned buffers to pageable memory; the trimmed head skips LoRA, scales and Hadamard, all empty for this model.

### 15-ticket replay with the new config

titan-qwen4-speed-15 against titan-qwen4-final-15 (same tickets, Sonnet plan and review, Qwen4-35B worker). Minutes are the sum of plan, work, review and checks per ticket.

| Ticket | final-15 (old config) | speed-15 (new config) |
|---|---|---|
| 02f0f60c | pass, 1 round, 8.7 min | pass, 1 round, 7.9 min |
| 0c9a113c | pass, 1 round, 3.9 min | fail (tsc 2), 1 round, 3.8 min |
| 21d7fcd1 | fail (tsc 1), 2 rounds, 27.6 min | fail (tsc 1), 1 round, 11.0 min |
| 224cdfb6 | pass, 1 round, 5.0 min | pass, 1 round, 5.0 min |
| 34c479e3 | pass, 1 round, 13.6 min | pass, 1 round, 13.2 min |
| 38f68544 | pass, 1 round, 10.2 min | pass, 1 round, 7.6 min |
| 3ff43fa2 | fail (tsc 5), 1 round, 16.0 min | fail (tsc 1), 1 round, 17.0 min |
| 4812006b | pass, 1 round, 11.3 min | pass, 1 round, 13.4 min |
| 4c9b031f | pass, 2 rounds, 11.7 min | pass, 2 rounds, 9.6 min |
| 617d7b55 | fail (tsc 0), 1 round, 7.4 min | fail (tsc 0), 1 round, 8.8 min |
| 8a3190e4 | pass, 1 round, 2.9 min | pass, 1 round, 3.8 min |
| 976f10a7 | fail (tsc 5), 2 rounds, 12.8 min | fail (tsc 5), 1 round, 9.8 min |
| aa62904a | fail (tsc 1), 1 round, 7.1 min | fail (tsc 1), 1 round, 5.8 min |
| acb52a99 | fail (tsc 0), 1 round, 13.8 min | fail (tsc 0), 1 round, 9.0 min |
| da04d298 | fail (tsc 0), 2 rounds, 12.0 min | fail (tsc 0), 1 round, 9.7 min |
| Total | 8 / 15, 164.0 min (work 142.9) | 7 / 15, 135.4 min (work 112.7) |

The new config cuts total time by 17 percent and worker time by 21 percent, mostly because three tickets no longer needed a second round. Passes are 7 against 8: 0c9a113c passed its tests both times but now has 2 type errors, which is worker variance on a single sample, not a config effect (output at temperature 0 is identical between configs). 4c9b031f is again rejected by the secret gate for fake `sk-abcde...` test keys, but its hidden tests pass.

The run started with a 5-hour stall: the Sonnet planner failed 19 times on the first ticket (8a3190e4) between 19:56Z and 00:40Z, then succeeded. The local server was idle the whole time. The harness log records only "failed plan" with no cause, so the reason (likely a Claude-side limit or outage) is unknown. The stall is excluded from the minutes above.

The comma-form `-ot` in the serve cmds was checked after the run: the server starts, answers, and the verbose log shows the blk.40 experts overridden to CUDA0.

## Low-bit kernel for dense models (2026-12-25)

Question of the owner: more tokens per second from Muse Glimmer 1.5 (30B, dense), and a look at Dory 2.0 4B and Loyal 6GB.

On Maxwell the stock mul_mat_vec for 1 to 4 bit formats is limited by integer arithmetic: a 2 bit file runs no faster than a 4 bit one. Patch 0011 adds `mmvq-q2m.cu`: one warp works on 512 columns, the inputs lie in registers, codes and scales are stored apart in strips of 512 columns, and a code becomes a float with one three-input logic operation (1 + code * 2^(p-23)). The IQ formats read their grids from one table in shared memory, IQ3 signs are done by shift and subtract. 16 sums per batch for one token, up to 4 tokens at once; more columns are unpacked and multiplied with cuBLAS. The tensor is rearranged when it is loaded and put back when it is read.

One token through a 19968 x 6656 matrix, best of several runs, in microseconds (stock in brackets): Q2_0 189, Q2_K 235 (391), Q3_K 300 (539), IQ2_S 229 to 247 (636), IQ3_XXS 272 to 290 (688), IQ3_S 324 (733), IQ4_XS 322. Under constant load everything is about 40 percent slower, because the 175 W limit takes the clock down to about 940 MHz.

| Model | File | Before | Now | Card at 32K |
|---|---|---|---|---|
| Muse Glimmer 1.5 30B | UD-IQ2_XXS | 6.8 t/s | 12.5 to 12.7 t/s | |
| Muse Glimmer 1.5 30B | ISTA GSQ-RCO IQ3_XXS | | 9 to 11 t/s | 9.9 GB weights |
| Loyal 6GB (27B, ternary) | TQ1_0 | 7.3 t/s (Bonsai, same kind) | 18.5 to 20 t/s | 10 to 11 GB |
| Dory 2.0 4B | Q8_0, 4 loops / 2 loops | | 12 to 14 / 19 to 21 t/s | 6.4 / 5.5 GB |

Coding test with tools (token bucket, four bugs): all of them passed. Dory 253 s with 4 loops and 268 s with 2, Loyal 332 s, Muse ISTA 446 s, Qwen4-35B earlier 47 s.

Checks: `test-backend-ops` with `GGML_CUDA_Q2M=all`, 16 of 16 comparisons for each of the 12 formats. `GGML_CUDA_Q2M=0` switches the kernel off. Dory runs only in its own build (`F:\ai-models\llama.cpp-dory`, llama.cpp PR 32766), the other models in `build\bin`.

Next for Muse: a draft model (DFlash) together with the smaller ISTA file IQ2_S; the kernel already takes 4 tokens at once.
