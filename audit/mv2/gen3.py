s=open('mv2.cu').read()
a=s.index('// design 1:'); b=s.index('// design 2:')
new='''// a ? b : c on bits, one instruction
__device__ __forceinline__ float bitsel(int a, float b, float c) { float r; asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=f"(r) : "r"(a), "f"(b), "f"(c)); return r; }
template <int H> __device__ __forceinline__ void rstep3(float * p, int lane) {
    const int m = (lane & H) ? -1 : 0;
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const float keep = bitsel(m, p[i + H], p[i]), send = bitsel(m, p[i], p[i + H]);
        p[i] = keep + __shfl_xor(send, H);
    }
}
// design 1: every lane keeps the 16 inputs of its columns in registers; a 2-bit code becomes the float 1 + code * 2^(p-23).
// lane L holds the columns L + 32 k of a segment of 512; scales are stored [half segment][row]
template <int N, bool FAKE = false>
__global__ void k_fma(const uint32_t * __restrict__ codes, const float * __restrict__ sc, const float * __restrict__ x, float * __restrict__ y) {
    extern __shared__ float sh[];
    constexpr int RPB = 32 / N;
    const int rows = R / gridDim.x, r0 = blockIdx.x * rows, nv = rows * N;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float xs[16][N], cst[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        cst[n] = 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float v = x[n * C + warp * 512 + k * 32 + lane];
            const int p = k < 5 ? 12 + 2 * k : k < 11 ? 2 * k : 2 * k - 12;
            xs[k][n] = v * (float) (1 << (23 - p));
            cst[n] -= xs[k][n] + v;
        }
    }
    const uint32_t one = 0x3F800000;
    // after the steps 8 4 2 1 a lane owns the values (lane & 15) and (lane & 15) + 16
    const int v0 = lane & 15;
    // columns k < 8 belong to the first 256 of the segment, k >= 8 to the second: two sums per row
    for (int r = r0; r < r0 + rows; r += RPB) {
        float p[32];
#pragma unroll
        for (int q = 0; q < RPB; ++q) {
            const uint32_t w = codes[(FAKE ? ((r + q) & 63) : (r + q)) * W + warp * 32 + lane];
            const uint32_t a = w << 12, c = w >> 12;
            float acc[N];
#pragma unroll
            for (int n = 0; n < N; ++n) acc[n] = cst[n];
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int pos = k < 5 ? 12 + 2 * k : k < 11 ? 2 * k : 2 * k - 12;
                const float f = __uint_as_float(and_or(k < 5 ? a : k < 11 ? w : c, 3u << pos, one));
#pragma unroll
                for (int n = 0; n < N; ++n) acc[n] = fmaf(f, xs[k][n], acc[n]);
            }
#pragma unroll
            for (int n = 0; n < N; ++n) p[q * N + n] = acc[n];
        }
        rstep3<16>(p, lane); rstep3<8>(p, lane); rstep3<4>(p, lane); rstep3<2>(p, lane); rstep3<1>(p, lane);
        sh[warp * nv + (r - r0) * N + lane] = p[0] * sc[warp * R + r + lane / N];
    }
    (void) v0;
    __syncthreads();
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        float s = 0;
#pragma unroll
        for (int w = 0; w < 13; ++w) s += sh[w * nv + i];
        y[(i % N) * R + r0 + i / N] = s;
    }
}

'''
s=s[:a]+new+s[b:]
# test data in the new column order: one scale per 512 columns for design 1
s=s.replace('''    std::vector<double> ref(8 * chk);''','''    std::vector<float> sc3((size_t) R * 13);
    for (auto & v : sc3) v = 0.01f * (1.0f + (g() % 1000) / 1000.0f);
    std::vector<double> ref(8 * chk), ref3(8 * chk);
    for (int n = 0; n < 8; ++n) for (int i = 0; i < chk; ++i) {
        const int r = i * (R / chk) + i % 7; double t = 0;
        for (int j = 0; j < C; ++j) { const int l = j & 31, k = (j & 511) >> 5; t += ((int) ((c1[(size_t) r * W + (j / 512) * 32 + l] >> (2 * k)) & 3) - 1) * (double) sc3[(size_t) (j / 512) * R + r] * x[n * C + j]; }
        ref3[n * chk + i] = t;
    }''')
s=s.replace('uint32_t * d1, * d2; float * ds,','float * d3; CK(cudaMalloc(&d3, sc3.size() * 4)); CK(cudaMemcpy(d3, sc3.data(), sc3.size() * 4, cudaMemcpyHostToDevice)); const std::vector<double> * rf = &ref;\n    uint32_t * d1, * d2; float * ds,')
s=s.replace('pow(y[k * R + r] - ref[k * chk + i], 2); m += pow(ref[k * chk + i], 2);','pow(y[k * R + r] - (*rf)[k * chk + i], 2); m += pow((*rf)[k * chk + i], 2);')
i=s.index('    for (int rows : {'); j=s.index('    auto prep =')
s=s[:i]+'''    rf = &ref3;
    for (int rows : { 64, 208 , 416 }) if (rows % 32 == 0) {
        char nm[64];
        snprintf(nm, 64, "fma 1, %d rows/block", rows); run(nm, 1, [&] { k_fma<1><<<R / rows, 416, 13 * rows * 4>>>(d1, d3, dx, dy); });
    }
    run("fma 2, 416 rows", 2, [&] { k_fma<2><<<R / 416, 416, 13 * 832 * 4>>>(d1, d3, dx, dy); });
    run("fma 4, 64 rows", 4, [&] { k_fma<4><<<R / 64, 416, 13 * 256 * 4>>>(d1, d3, dx, dy); });
    run("fma 4, 208 rows", 4, [&] { k_fma<4><<<R / 208, 416, 13 * 832 * 4>>>(d1, d3, dx, dy); });
    run("fma 4 no dram", 0, [&] { k_fma<4, true><<<R / 208, 416, 13 * 832 * 4>>>(d1, d3, dx, dy); });
    rf = &ref;
'''+s[j:]
open('mv3.cu','w').write(s)
