# Phase 3 notes

## 8-hour soak (2026-12-14 21:27 to 2026-12-15 05:31)

Serve command at the time (planner/serve-qwen4-35b.cmd: gate, MTP depth 2, cache 5632, --cache-ram 2048), results/soak.ps1 alternating bench/agent-turns.mjs and bench/code-gen.mjs. 77 iterations, server alive throughout, no out-of-memory, no restart.

| Measure | First 10 iterations | Last 10 iterations | Whole run |
|---|---|---|---|
| Coding generation, geomean tok/s | 35.4 | 36.4 | min 24.9, avg 35.2, max 37.0 |
| Agent workload wall time | 229.0 s | 225.2 s | |
| VRAM used | | | 11,890 to 12,098 MiB, no growth |

No slowdown and no VRAM growth over 8 hours. The server working set fell from 12.4 GB to about 6.4 GB after the first iterations (Windows trimming pinned-but-unused pages) and stayed flat. Lowest free RAM seen in one iteration was 51 MB (page file in use); typical free RAM 2.3 to 5.5 GB. The 24.9 tok/s minimum was a single iteration; its cause was not recorded (GGUF downloads for the model matrix ran on the same PC during the soak). Log: results/soak.log.
