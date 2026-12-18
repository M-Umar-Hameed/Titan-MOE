// Start-up gate, run by serve-qwen4-35b.cmd before the server: stop with a clear message instead of running slowly or wrongly.
// usage: node planner/gate.mjs <server args>   (reads --moe-cache-mib; the last one wins, as in llama-server)
import { execFileSync, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const fail = (m) => { console.error(`gate: FAIL: ${m}`); process.exit(1); };

// 1. the card: the build has sm_52 code and kernels tuned for Maxwell
const [name, cc, total, used] = execFileSync("nvidia-smi", ["-i", "0", "--query-gpu=name,compute_cap,memory.total,memory.used", "--format=csv,noheader,nounits"], { encoding: "utf8" }).trim().split(/,\s*/);
if (!/^5\.[23]$/.test(cc)) fail(`${name} has compute capability ${cc}; this build is for 5.2 (Maxwell). Build for your card first (DESIGN 2h).`);

// 2. VRAM: past the card's free memory Windows pages device memory to the host and generation drops to about 20 tok/s (2e: 6144 MiB)
// ponytail: fixed footprint (peak minus cache, 2026-12-18) measured for the serve command (-c 65536, -ub 2048, MTP 2, draft ubatch 512, MTP experts in VRAM, -bs); re-measure if those change
const NON_CACHE = 5960, MARGIN = 128;
const args = process.argv.slice(2), at = args.lastIndexOf("--moe-cache-mib");
const cache = at >= 0 ? Number(args[at + 1]) : 0;
const free = Number(total) - Number(used);
if (cache + NON_CACHE + MARGIN > free) {
  fail(`--moe-cache-mib ${cache} needs ${cache + NON_CACHE + MARGIN} MiB of VRAM, ${free} MiB is free (${used} MiB in use by other programs). ` +
    `Use --moe-cache-mib ${Math.max(0, free - NON_CACHE - MARGIN)} or less, or close programs that use the GPU.`);
}

// 3. the patched kernels against the CPU reference on tiny cases: mat-vec (0003), MoE mat-vec and MMQ (0004), attention d256 (0006, 0007)
const TBO = process.env.TITAN_TBO ?? fileURLToPath(new URL("../src/llama.cpp/build/bin/test-backend-ops.exe", import.meta.url));
const TESTS = [
  ["MUL_MAT", "type_a=(q8_0|q4_K|iq3_s|iq4_xs),type_b=f32,m=16,n=(1|2|3|8),k=4096,bs=\\[1,1\\],nr=\\[1,1\\],per=\\[0,1,2,3\\],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,"],
  ["MUL_MAT_ID", "type_a=(iq3_s|iq4_xs|q4_K),type_b=f32,n_mats=4,n_used=2,b=0,m=512,n=(1|32),k=256,"],
  ["FLASH_ATTN_EXT", "hsk=256,hsv=256,nh=2,nr23=\\[8,1\\],kv=(512|768),nb=(1|2|8),"],
];
for (const [op, pattern] of TESTS) {
  // test-backend-ops can crash at exit after its report, so the report decides, not the exit code
  const r = spawnSync(TBO, ["test", "-b", "CUDA0", "-o", op, "-p", pattern], { encoding: "utf8" });
  const m = /(\d+)\/(\d+) tests passed/.exec(r.stdout ?? "");
  if (!m || m[1] !== m[2] || m[2] === "0") fail(`${op} kernels differ from the CPU reference or did not run:\n${(r.stdout ?? "") + (r.stderr ?? "") || r.error}`);
}
console.log(`gate: ok: ${name} cc ${cc}, MoE cache ${cache} MiB of ${free} MiB free, kernel self-test passed`);
