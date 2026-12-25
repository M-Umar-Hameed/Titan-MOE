// time of the kernels of mmvq-q2m.cu for the FFN matrix of Muse with random bits. compile: nvcc -DBT=GGML_TYPE_IQ3_XXS
#define Q2M_BENCH
#include "mmvq-q2m.work.cu"
#include <cstdio>
#include <random>
extern "C" void ggml_abort(const char * f, int l, const char * m, ...) { printf("abort %s:%d %s\n", f, l, m); exit(1); }
void ggml_cuda_error(const char * a, const char * b, const char * c, int l, const char * m) { printf("%s %s %s:%d %s\n", a, b, c, l, m); exit(1); }
int main(int argc, char ** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 100;
    const int rpb_in = argc > 2 ? atoi(argv[2]) : 208;
    const int k = 6656, m = 19968, nseg = k/512, nw = std::min(nseg, Q2M_MAX_WARPS);
    const q2m_layout lay = q2m_get_layout(BT, k, m);
    std::mt19937 g(1);
    std::vector<uint32_t> w(lay.size); for (auto & v : w) v = g();
    for (int64_t i = lay.d; i < lay.size; ++i) w[i] = 0x3C003C00;
    std::vector<float> x(4*k); for (auto & v : x) v = (g()%2000)/1000.0f - 1.0f;
    uint32_t * dw; float * dx, * dy;
    cudaMalloc(&dw, lay.size*4); cudaMalloc(&dx, x.size()*4); cudaMalloc(&dy, 4*m*4);
    cudaMemcpy(dw, w.data(), lay.size*4, cudaMemcpyHostToDevice); cudaMemcpy(dx, x.data(), x.size()*4, cudaMemcpyHostToDevice);
    const double mb = lay.size*4/1e6;
    const auto run = [&](auto kernel, int n) {
        const int rpb = n == 4 ? 104/8*8 : rpb_in;
        const int r = rpb/32*32 ? rpb/32*32 : 32;
        const size_t sh = (size_t) nw*r*n*4;
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        const auto one = [&] { kernel<<<(m + r - 1)/r, nw*32, sh>>>(dw, dx, dy, nseg, m, r, k, m); };
        for (int i = 0; i < 5; ++i) one();
        cudaEventRecord(a); for (int i = 0; i < reps; ++i) one(); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        std::vector<float> y(m); cudaMemcpy(y.data(), dy, m*4, cudaMemcpyDeviceToHost); double h = 0; for (float v : y) h += v;
        printf("n=%d rows/block %3d  %7.1f us  %5.1f GB/s of 229   sum %.6e  %s\n", n, r, ms*1000/reps, mb/(ms/reps), h, cudaGetErrorString(cudaGetLastError()));
    };
    run(mul_mat_vec_q2m<BT, 1>, 1);
#ifndef ONLY1
    run(mul_mat_vec_q2m<BT, 2>, 2); run(mul_mat_vec_q2m<BT, 4>, 4);
#endif
}
