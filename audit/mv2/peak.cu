// real peak of single operations under the owner's 175 W limit
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
template <int MODE> __global__ void k(float * out, float a, float b, uint32_t m) {
    float r[8]; uint32_t u[8]; float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { r[i] = a + i + threadIdx.x; u[i] = m + i * threadIdx.x; x[i] = b + i * a; }
    for (int it = 0; it < 256; ++it) {
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (MODE == 0) r[i] = fmaf(r[i], b, a);                       // two operands from constants
                if (MODE == 1) r[i] = fmaf(x[(i + j) & 7], x[j & 7], r[i]);   // three registers
                if (MODE == 2) asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(u[i]) : "r"(u[i]), "r"(m), "r"(u[(i + 1) & 7]));
                if (MODE == 3) u[i] = u[i] + (u[(i + 1) & 7] ^ m);
                if (MODE == 4) u[i] = __uint_as_float(u[i]) > 0 ? u[i] * 3 + (u[(i + 1) & 7] & 0xFFFF) * 5 : u[i];
            }
    }
    float s = 0; for (int i = 0; i < 8; ++i) s += r[i] + u[i]; if (s == 12345.678f) out[0] = s;
}
template <int MODE> void run(const char * n, int warps, int reps) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float * d; cudaMalloc(&d, 64);
    k<MODE><<<24 * 8, 32 * warps>>>(d, 0.5f, 0.25f, 77); cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) k<MODE><<<24 * 8, 32 * warps>>>(d, 0.5f, 0.25f, 77);
    cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b);
    printf("%-34s warps/block %2d  %6.3f T ops/s  (%.0f ms)  %s\n", n, warps, 24.0 * 8 * 32 * warps * 256 * 128 * reps / (ms * 1e-3) / 1e12, ms, cudaGetErrorString(cudaGetLastError()));
}
int main() {
    for (int w : { 4, 13, 16 }) { run<0>("fma reg,const,const", w, 120 / w * 4); run<1>("fma three registers", w, 120 / w * 4); run<2>("lop3", w, 120 / w * 4); run<3>("add + xor", w, 120 / w * 4); }
}
