// Speed of 2-bit matrix x vector kernels on Maxwell (GTX TITAN X), for a 19968 x 6656 matrix (Muse Glimmer FFN).
// value = (code - 1) * scale, one scale per 256 weights of a row (the layout of GGUF type TQ2_0, codes and scales kept apart).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include <cuda_runtime.h>

#define CK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(r_)); exit(1); } } while (0)

constexpr int R = 19968, C = 6656, W = C / 16, NSEG = C / 256;

// upper bound: only read the codes and the scales
__global__ void k_read(const uint32_t * __restrict__ codes, const float * __restrict__ sc, float * __restrict__ y) {
    const int rows = R / gridDim.x, r0 = blockIdx.x * rows;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t a = 0; float f = 0;
    for (int r = r0 + warp; r < r0 + rows; r += blockDim.x / 32) {
        for (int s = 0; s < W; s += 32) a ^= codes[r * W + s + lane];
        if (lane < NSEG) f += sc[r * NSEG + lane];
    }
    if (a == 0x12345678 && f == 1.0f) y[0] = f;
}

// sums 32 values of every lane over the warp: afterwards lane L holds the total of value L
template <typename T> __device__ __forceinline__ T reduce32(T * p, int lane);
template <typename T> __device__ __forceinline__ T shuf(T v, int h);
template <> __device__ __forceinline__ float shuf(float v, int h) { return __shfl_xor(v, h); }
template <> __device__ __forceinline__ int   shuf(int v, int h)   { return __shfl_xor(v, h); }
template <int H, typename T> __device__ __forceinline__ void rstep(T * p, int lane) {
    const bool hi = lane & H;
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const T keep = hi ? p[i + H] : p[i], send = hi ? p[i] : p[i + H];
        p[i] = keep + shuf<T>(send, H);
    }
}

// (w & m) | o in one instruction; the compiler emits two
__device__ __forceinline__ uint32_t and_or(uint32_t w, uint32_t m, uint32_t o) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(m), "r"(o)); return r; }

// a ? b : c on bits, one instruction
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

// design 2: tables of all 256 sums of 4 inputs; lane L only touches memory bank L, so no two lanes collide.
// codes for this kernel: word [row pair][segment of 256][lane] = row0 cols 8L..8L+7 in the low half, row1 in the high half
__global__ void k_prep(const float * __restrict__ x, int * __restrict__ xi, float * __restrict__ inv, int * __restrict__ xsum) {
    const int lane = threadIdx.x & 31, seg = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (seg >= NSEG) return;
    float v[8], a = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { v[k] = x[seg * 256 + lane * 8 + k]; a += fabsf(v[k]); }
#pragma unroll
    for (int h = 16; h; h >>= 1) a += __shfl_xor(a, h);
    const float s = a > 0 ? 32600.0f / (3.0f * a) : 0.0f;
    int q[8], t = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { q[k] = __float2int_rn(v[k] * s); t += q[k]; }
#pragma unroll
    for (int k = 0; k < 4; ++k) xi[seg * 128 + k * 32 + lane] = q[k] + (q[k + 4] << 16);
#pragma unroll
    for (int h = 16; h; h >>= 1) t += __shfl_xor(t, h);
    if (lane == 0) { inv[seg] = a > 0 ? 1.0f / s : 0.0f; xsum[seg] = t; }
}

__global__ void k_lut(const uint32_t * __restrict__ codes, const float * __restrict__ sc, const int * __restrict__ xi,
                      const float * __restrict__ inv, const int * __restrict__ xsum, float * __restrict__ y) {
    __shared__ int T[256 * 32];     // [index][lane]: low half table A (inputs 0-3), high half table B (inputs 4-7)
    __shared__ int S[32 * 32];      // sums of two inputs, 16 for the low digits and 16 for the high digits
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x / 32;
    const int r0 = (blockIdx.x * nw + warp) * 32;       // 32 rows for every warp
    const int off = lane * 4;
    float acc = 0;
    const int myrow = r0 + 2 * (lane & 15) + (lane >> 4);
    for (int seg = 0; seg < NSEG; ++seg) {
        if (warp < 2) {
            const int a = xi[seg * 128 + (warp * 2) * 32 + lane], b = xi[seg * 128 + (warp * 2 + 1) * 32 + lane];
            int v = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int u = v;
#pragma unroll
                for (int i = 0; i < 4; ++i) { S[(warp * 16 + j * 4 + i) * 32 + lane] = u; u += a; }
                v += b;
            }
        }
        __syncthreads();
        for (int e = warp; e < 256; e += nw) T[e * 32 + lane] = S[(e & 15) * 32 + lane] + S[(16 + (e >> 4)) * 32 + lane] + 0x8000;
        __syncthreads();
        int p[16];
        const uint32_t * cp = codes + (r0 / 2) * (NSEG * 32) + seg * 32 + lane;
        const char * base = (const char *) T;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t w = cp[i * NSEG * 32];
            const int a = *(const unsigned short *) (base + (((w << 7) & 0x7F80) | off));
            const int b = *(const short *) (base + (((w >> 1) & 0x7F80) | off) + 2);
            const int c = *(const unsigned short *) (base + (((w >> 9) & 0x7F80) | off));
            const int d = *(const short *) (base + (((w >> 17) & 0x7F80) | off) + 2);
            p[i] = (a + b) + ((c + d) << 16);
        }
        rstep<8>(p, lane); rstep<4>(p, lane); rstep<2>(p, lane); rstep<1>(p, lane);
        const int v = p[0] + __shfl_xor(p[0], 16) - (32 << 15);
        const int lo = (short) v, val = lane < 16 ? lo : (v - lo) >> 16;
        acc += (float) (val - xsum[seg]) * (sc[myrow * NSEG + seg] * inv[seg]);
        __syncthreads();
    }
    y[myrow] = acc;
}

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 40;
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    printf("%s, %d SMM, %.0f MHz, reps %d\n", pr.name, pr.multiProcessorCount, pr.clockRate / 1000.0, reps);
    std::mt19937 g(1); std::normal_distribution<float> nd;
    std::vector<uint32_t> c1((size_t) R * W), c2((size_t) R * W);
    for (auto & v : c1) v = g();
    // same codes in the order of design 2
    for (int r = 0; r < R; ++r) for (int s = 0; s < NSEG; ++s) for (int l = 0; l < 32; ++l) {
        const uint32_t w = c1[(size_t) r * W + s * 16 + l / 2];
        const uint32_t h = (l & 1) ? w >> 16 : w & 0xFFFF;
        c2[(size_t) (r / 2) * (NSEG * 32) + s * 32 + l] |= h << (16 * (r & 1));
    }
    std::vector<float> sc((size_t) R * NSEG), x(8 * C);
    for (auto & v : sc) v = 0.01f * (1.0f + (g() % 1000) / 1000.0f);
    for (auto & v : x) { v = nd(g); if (g() % 500 == 0) v *= 12; }
    const int chk = 96;
    std::vector<float> sc3((size_t) R * 13);
    for (auto & v : sc3) v = 0.01f * (1.0f + (g() % 1000) / 1000.0f);
    std::vector<double> ref(8 * chk), ref3(8 * chk);
    for (int n = 0; n < 8; ++n) for (int i = 0; i < chk; ++i) {
        const int r = i * (R / chk) + i % 7; double t = 0;
        for (int j = 0; j < C; ++j) { const int l = j & 31, k = (j & 511) >> 5; t += ((int) ((c1[(size_t) r * W + (j / 512) * 32 + l] >> (2 * k)) & 3) - 1) * (double) sc3[(size_t) (j / 512) * R + r] * x[n * C + j]; }
        ref3[n * chk + i] = t;
    }
    for (int n = 0; n < 8; ++n) for (int i = 0; i < chk; ++i) {
        const int r = i * (R / chk) + i % 7; double t = 0;
        for (int j = 0; j < C; ++j) t += ((int) ((c1[(size_t) r * W + j / 16] >> (2 * (j % 16))) & 3) - 1) * (double) sc[(size_t) r * NSEG + j / 256] * x[n * C + j];
        ref[n * chk + i] = t;
    }
    float * d3; CK(cudaMalloc(&d3, sc3.size() * 4)); CK(cudaMemcpy(d3, sc3.data(), sc3.size() * 4, cudaMemcpyHostToDevice)); const std::vector<double> * rf = &ref;
    uint32_t * d1, * d2; float * ds, * dx, * dy, * dinv; int * dxi, * dxs;
    CK(cudaMalloc(&d1, c1.size() * 4)); CK(cudaMalloc(&d2, c2.size() * 4)); CK(cudaMalloc(&ds, sc.size() * 4)); CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&dy, 8 * R * 4)); CK(cudaMalloc(&dinv, NSEG * 4)); CK(cudaMalloc(&dxs, NSEG * 4)); CK(cudaMalloc(&dxi, NSEG * 128 * 4));
    CK(cudaMemcpy(d1, c1.data(), c1.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d2, c2.data(), c2.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    const double mb = ((double) R * W * 4 + sc.size() * 2) / 1e6;    // scales count as fp16
    std::vector<float> y(8 * R);
    auto run = [&](const char * name, int n, auto && launch) {
        CK(cudaMemset(dy, 0, 8 * R * 4));
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int i = 0; i < 3; ++i) launch();
        CK(cudaEventRecord(a)); for (int i = 0; i < reps; ++i) launch(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        CK(cudaGetLastError());
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        CK(cudaMemcpy(y.data(), dy, 8 * R * 4, cudaMemcpyDeviceToHost));
        double e = 0, m = 0;
        for (int k = 0; k < n; ++k) for (int i = 0; i < chk; ++i) { const int r = i * (R / chk) + i % 7; e += pow(y[k * R + r] - (*rf)[k * chk + i], 2); m += pow((*rf)[k * chk + i], 2); }
        const double us = ms * 1000 / reps;
        printf("%-28s %8.1f us  %6.1f GB/s  Muse 26.5G weights: %6.1f ms for %d token(s), %5.1f ms each   rel.err %.1e\n", name, us, mb / us * 1000, us * 26.5e9 / ((double) R * C) / 1000, n > 0 ? n : 1, us * 26.5e9 / ((double) R * C) / 1000 / (n > 0 ? n : 1), n ? sqrt(e / m) : 0.0);
    };
    run("read only", 0, [&] { k_read<<<48, 416>>>(d1, ds, dy); });
    rf = &ref3;
    for (int rows : { 64, 208 , 416 }) if (rows % 32 == 0) {
        char nm[64];
        snprintf(nm, 64, "fma 1, %d rows/block", rows); run(nm, 1, [&] { k_fma<1><<<R / rows, 416, 13 * rows * 4>>>(d1, d3, dx, dy); });
    }
    run("fma 2, 416 rows", 2, [&] { k_fma<2><<<R / 416, 416, 13 * 832 * 4>>>(d1, d3, dx, dy); });
    run("fma 4, 64 rows", 4, [&] { k_fma<4><<<R / 64, 416, 13 * 256 * 4>>>(d1, d3, dx, dy); });
    run("fma 4, 208 rows", 4, [&] { k_fma<4><<<R / 208, 416, 13 * 832 * 4>>>(d1, d3, dx, dy); });
    run("fma 4 no dram", 0, [&] { k_fma<4, true><<<R / 208, 416, 13 * 832 * 4>>>(d1, d3, dx, dy); });
    rf = &ref;
    auto prep = [&] { k_prep<<<(NSEG + 7) / 8, 256>>>(dx, dxi, dinv, dxs); };
    run("lut 1, 26 warps", 1, [&] { prep(); k_lut<<<R / 832, 832>>>(d2, ds, dxi, dinv, dxs, dy); });
    run("lut 1, 13 warps", 1, [&] { prep(); k_lut<<<R / 416, 416>>>(d2, ds, dxi, dinv, dxs, dy); });
    return 0;
}
