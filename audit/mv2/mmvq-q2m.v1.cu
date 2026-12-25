#include "mmvq-q2m.cuh"

#include <cstring>
#include <thread>
#include <vector>

// Maxwell has no dp4a and slow integer to float conversions, so the normal kernels spend 3 to 5 times the time that the memory
// needs. Here one warp works on 512 columns: lane L keeps the 16 inputs of its columns in registers and reads the 16 codes of
// every row. A code becomes a float with one logic operation, 1 + code * 2^(p - 23) for a code at bit p; the input is
// multiplied by 2^(23 - p) once, and the sum of the ones is taken off with one constant per lane.
//
// Layout in VRAM, the size is that of the normal layout (ne0 columns, ne1 rows, nl = ne0/16 lanes, 32 bit words):
//   codes, 2 bit   [row][nl]                16 codes
//   codes, 3 bit   [row/2][3][nl]           10 codes of the even row, 10 of the odd row, 5 + 5; bits 30, 31: the 16th codes
//   Q2_0           fp16 scales [ne0/64][row]
//   Q2_K           scales [row/8][nl], mins [row/8][nl], fp16 d and dmin [ne0/256][row]
//   Q3_K           scales [row/16][3][nl]   5 of 6 bits per word; bits 30, 31: the 16th scale; fp16 d [ne0/256][row]

static char q2m_marker;

bool ggml_cuda_q2m_is(const ggml_tensor * tensor) {
    return tensor->extra == &q2m_marker;
}

bool ggml_cuda_q2m_wanted(const ggml_tensor * tensor, const int cc) {
    static const std::string env = getenv("GGML_CUDA_Q2M") ? getenv("GGML_CUDA_Q2M") : "";
    return (tensor->type == GGML_TYPE_Q2_0 || tensor->type == GGML_TYPE_Q2_K || tensor->type == GGML_TYPE_Q3_K) &&
        cc < GGML_CUDA_CC_PASCAL && env != "0" && tensor->view_src == nullptr &&
        tensor->ne[0] % 512 == 0 && tensor->ne[1] % 32 == 0 && ggml_nelements(tensor) == tensor->ne[0]*tensor->ne[1] &&
        (env == "all" || strncmp(tensor->name, "blk.", 4) == 0);
}

struct q2m_layout {
    int64_t s, m, d, size; // word offsets of the scales, the mins and the fp16 values
};

static __host__ __device__ __forceinline__ q2m_layout q2m_get_layout(const ggml_type type, const int64_t ne0, const int64_t ne1) {
    const int64_t nl = ne0/16;
    q2m_layout l = { 0, 0, 0, 0 };
    if (type == GGML_TYPE_Q2_0) {
        l.d    = ne1*nl;
        l.size = l.d + ne1*(ne0/64)/2;
    } else if (type == GGML_TYPE_Q2_K) {
        l.s    = ne1*nl;
        l.m    = l.s + ne1/8*nl;
        l.d    = l.m + ne1/8*nl;
        l.size = l.d + ne1*(ne0/256);
    } else {
        l.s    = ne1/2*3*nl;
        l.d    = l.s + ne1/16*3*nl;
        l.size = l.d + ne1*(ne0/256)/2;
    }
    return l;
}

// rows r0 to r1, both multiples of 32
static void q2m_pack_rows(const ggml_type type, const void * data, uint32_t * out, const int64_t ne0, const int64_t ne1, const int64_t r0, const int64_t r1) {
    const int64_t nl = ne0/16;
    const q2m_layout lay = q2m_get_layout(type, ne0, ne1);
    std::vector<uint8_t> q(ne0), s(nl), m(nl);
    ggml_half * d16 = (ggml_half *) (out + lay.d);
    for (int64_t r = r0; r < r1; ++r) {
        if (type == GGML_TYPE_Q2_0) {
            const block_q2_0 * b = (const block_q2_0 *) data + r*(ne0/64);
            for (int64_t i = 0; i < ne0/64; ++i) {
                memcpy(out + r*nl + i*4, b[i].qs, sizeof(b[i].qs));
                d16[i*ne1 + r] = b[i].d;
            }
            continue;
        }
        for (int64_t i = 0; i < ne0/256; ++i) {
            if (type == GGML_TYPE_Q2_K) {
                const block_q2_K & b = ((const block_q2_K *) data)[r*(ne0/256) + i];
                for (int j = 0; j < 256; ++j) {
                    q[i*256 + j] = (b.qs[j/128*32 + j%32] >> (j%128/32*2)) & 3;
                }
                for (int j = 0; j < 16; ++j) {
                    s[i*16 + j] = b.scales[j] & 15;
                    m[i*16 + j] = b.scales[j] >> 4;
                }
                memcpy(&d16[(i*ne1 + r)*2], &b.dm, sizeof(b.dm)); // d and dmin
            } else {
                const block_q3_K & b = ((const block_q3_K *) data)[r*(ne0/256) + i];
                for (int j = 0; j < 256; ++j) {
                    q[i*256 + j] = ((b.qs[j/128*32 + j%32] >> (j%128/32*2)) & 3) | (((b.hmask[j%32] >> (j/32)) & 1) << 2);
                }
                for (int j = 0; j < 16; ++j) {
                    s[i*16 + j] = ((b.scales[j%8] >> (j/8*4)) & 15) | (((b.scales[8 + j%4] >> (j/4*2)) & 3) << 4);
                }
                d16[i*ne1 + r] = b.d;
            }
        }
        for (int64_t l = 0; l < nl; ++l) {
            const uint8_t * c = &q[l*16];
            if (type == GGML_TYPE_Q2_K) {
                uint32_t w = 0;
                for (int k = 0; k < 16; ++k) {
                    w |= (uint32_t) c[k] << (2*k);
                }
                out[r*nl + l] = w;
                out[lay.s + r/8*nl + l] |= (uint32_t) s[l] << (r%8*4);
                out[lay.m + r/8*nl + l] |= (uint32_t) m[l] << (r%8*4);
            } else {
                uint32_t * w = out + r/2*3*nl + l;
                const int odd = r%2;
                for (int k = 0; k < 10; ++k) {
                    w[odd*nl] |= (uint32_t) c[k] << (3*k);
                }
                for (int k = 10; k < 15; ++k) {
                    w[2*nl] |= (uint32_t) c[k] << (3*(k - 10) + 15*odd);
                }
                w[odd*nl] |= (uint32_t) (c[15] & 3) << 30;
                w[2*nl]   |= (uint32_t) (c[15] >> 2) << (30 + odd);
                uint32_t * ws = out + lay.s + r/16*3*nl + l;
                const int i = r%16;
                if (i < 15) {
                    ws[i/5*nl] |= (uint32_t) s[l] << (i%5*6);
                } else {
                    for (int j = 0; j < 3; ++j) {
                        ws[j*nl] |= (uint32_t) ((s[l] >> (2*j)) & 3) << 30;
                    }
                }
            }
        }
    }
}

void ggml_cuda_q2m_upload(ggml_tensor * tensor, const void * data, cudaStream_t stream) {
    const int64_t ne0 = tensor->ne[0], ne1 = tensor->ne[1];
    GGML_ASSERT((size_t) q2m_get_layout(tensor->type, ne0, ne1).size*4 == ggml_nbytes(tensor));
    std::vector<uint32_t> tmp(ggml_nbytes(tensor)/4);
    std::vector<std::thread> threads;
    const int64_t nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency()/2)), step = (ne1/32 + nt - 1)/nt*32;
    for (int64_t r = 0; r < ne1; r += step) {
        threads.emplace_back(q2m_pack_rows, tensor->type, data, tmp.data(), ne0, ne1, r, std::min(ne1, r + step));
    }
    for (auto & t : threads) {
        t.join();
    }
    CUDA_CHECK(cudaMemcpyAsync(tensor->data, tmp.data(), ggml_nbytes(tensor), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    tensor->extra = &q2m_marker;
}

// (w & m) | o, the compiler makes two instructions of it
static __device__ __forceinline__ uint32_t q2m_and_or(const uint32_t w, const uint32_t m, const uint32_t o) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(m), "r"(o));
    return r;
}

static __device__ __forceinline__ float q2m_select(const int m, const float a, const float b) {
    float r;
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=f"(r) : "r"(m), "f"(a), "f"(b));
    return r;
}

// the number in the BITS bits from bit P on, minus SUB; P + BITS <= 23
template <int P, int BITS, int SUB = 0> static __device__ __forceinline__ float q2m_field(const uint32_t w) {
    return __uint_as_float(q2m_and_or(w, ((1u << BITS) - 1) << P, (127u + 23 - P) << 23)) - (float) ((1 << (23 - P)) + SUB);
}

// adds the 2*M values of the lanes with and without the bit H; every lane keeps the half that belongs to its bit
template <int H, int M> static __device__ __forceinline__ void q2m_reduce(float * p, const int lane) {
    const int m = (lane & H) ? -1 : 0;
#pragma unroll
    for (int i = 0; i < M; ++i) {
        const float keep = q2m_select(m, p[i + M], p[i]);
        const float send = q2m_select(m, p[i], p[i + M]);
        p[i] = keep + __shfl_xor(send, H);
    }
}

// bit position of code k after the shift
template <int BITS> static constexpr __host__ __device__ int q2m_pos(const int k) {
    if (BITS == 2) {
        return k < 5 ? 12 + 2*k : k < 11 ? 2*k : 2*k - 12;
    }
    return k < 15 ? 8 + 3*(k%5) : 18;
}

template <int N> static __device__ __forceinline__ void q2m_add(const uint32_t w, const int pos, const int bits, const float * xs, float * acc) {
    const float f = __uint_as_float(q2m_and_or(w, ((1u << bits) - 1) << pos, 0x3F800000));
#pragma unroll
    for (int n = 0; n < N; ++n) {
        acc[n] = fmaf(f, xs[n], acc[n]);
    }
}

template <ggml_type type, int N>
static __global__ void mul_mat_vec_q2m(
        const uint32_t * __restrict__ data, const float * __restrict__ x, float * __restrict__ y,
        const int nseg, const int nrows, const int rows_per_block, const int sx, const int sy) {
    extern __shared__ float sums[];
    constexpr int BITS = type == GGML_TYPE_Q3_K ? 3 : 2;
    constexpr int OFF  = type == GGML_TYPE_Q3_K ? 4 : type == GGML_TYPE_Q2_0 ? 1 : 0; // value of a code: code - OFF
    constexpr int RPB  = 32/N;                                                       // rows of 32 sums
    constexpr int NB   = type == GGML_TYPE_Q3_K && N == 4 ? 2 : 1;                   // batches per step of the loop
    const int nw = blockDim.x/32, warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int r0 = blockIdx.x*rows_per_block, nr = min(rows_per_block, nrows - r0);
    const int own = ((lane & 1) << 4) | ((lane & 2) << 2) | (lane & 4) | ((lane & 8) >> 2); // first of the last two sums of a lane
    const int64_t nl = nseg*32;
    const q2m_layout lay = q2m_get_layout(type, nseg*512, nrows);

    for (int seg = warp; seg < nseg; seg += nw) {
        const int64_t col = seg*32 + lane;
        float xs[16][N], cst[N], xsum[N];
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const float4 * xp = (const float4 *) (x + (int64_t) n*sx + col*16);
            cst[n] = xsum[n] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v4 = xp[i];
                const float v[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xs[4*i + j][n] = v[j]*(float) (1 << (23 - q2m_pos<BITS>(4*i + j)));
                    cst[n]  -= xs[4*i + j][n] + (float) OFF*v[j];
                    xsum[n] += v[j];
                }
            }
        }

        for (int rb = 0; rb < nr; rb += NB*RPB) {
            uint32_t ws3[3*(32/N/16 + 1)];
            if constexpr (type == GGML_TYPE_Q3_K) {
#pragma unroll
                for (int i = 0; i < 3*(N == 1 ? 2 : 1); ++i) {
                    ws3[i] = data[lay.s + ((r0 + rb)/16*3 + i)*nl + col];
                }
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int r = r0 + rb + b*RPB;
                float mins[32];
                if constexpr (type == GGML_TYPE_Q2_K) {
#pragma unroll
                    for (int q = 0; q < RPB; q += 8) {
                        const uint32_t w = data[lay.m + (r + q)/8*nl + col], wl = w << 12, wr = w >> 12;
                        const float f[8] = { q2m_field<12, 4>(wl), q2m_field<16, 4>(wl), q2m_field<8, 4>(w),   q2m_field<12, 4>(w),
                                             q2m_field<16, 4>(w),  q2m_field<8, 4>(wr),  q2m_field<12, 4>(wr), q2m_field<16, 4>(wr) };
#pragma unroll
                        for (int i = 0; i < 8*N; ++i) {
                            mins[q*N + i] = f[i/N]*xsum[i%N];
                        }
                    }
                    q2m_reduce<1, 16>(mins, lane);
                    q2m_reduce<2,  8>(mins, lane);
                    q2m_reduce<4,  4>(mins, lane);
                    q2m_reduce<8,  2>(mins, lane);
                }

                float p[32];
                uint32_t w4 = 0, w5 = 0;
#pragma unroll
                for (int q = 0; q < RPB; ++q) {
                    float acc[N], s = 1.0f;
#pragma unroll
                    for (int n = 0; n < N; ++n) {
                        acc[n] = cst[n];
                    }
                    if constexpr (BITS == 2) {
                        const uint32_t w = data[(r + q)*nl + col], wl = w << 12, wr = w >> 12;
#pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            q2m_add<N>(k < 5 ? wl : k < 11 ? w : wr, q2m_pos<2>(k), 2, xs[k], acc);
                        }
                    } else {
                        const int odd = q%2;
                        const uint32_t w = data[((r + q)/2*3 + odd)*nl + col], wl = w << 8, wr = w >> 7;
                        if (!odd) {
                            w4 = data[((r + q)/2*3 + 2)*nl + col];
                        }
                        const uint32_t w2 = odd ? w4 >> 7 : w4 << 8;
#pragma unroll
                        for (int k = 0; k < 15; ++k) {
                            q2m_add<N>(k < 5 ? wl : k < 10 ? wr : w2, q2m_pos<3>(k), 3, xs[k], acc);
                        }
                        const uint32_t hi = q2m_and_or(w4 >> (10 + odd), 1u << 20, 0x3F800000);
                        const float f = __uint_as_float(q2m_and_or(w >> 12, 3u << 18, hi));
#pragma unroll
                        for (int n = 0; n < N; ++n) {
                            acc[n] = fmaf(f, xs[15][n], acc[n]);
                        }
                    }
                    if constexpr (type == GGML_TYPE_Q2_K) {
                        if (q%8 == 0) {
                            w5 = data[lay.s + (r + q)/8*nl + col];
                        }
                        switch (q%8) {
                            case 0: s = q2m_field<12, 4>(w5 << 12); break;
                            case 1: s = q2m_field<16, 4>(w5 << 12); break;
                            case 2: s = q2m_field< 8, 4>(w5);       break;
                            case 3: s = q2m_field<12, 4>(w5);       break;
                            case 4: s = q2m_field<16, 4>(w5);       break;
                            case 5: s = q2m_field< 8, 4>(w5 >> 12); break;
                            case 6: s = q2m_field<12, 4>(w5 >> 12); break;
                            case 7: s = q2m_field<16, 4>(w5 >> 12); break;
                        }
                    }
                    if constexpr (type == GGML_TYPE_Q3_K) {
                        const int i = (b*RPB + q)%16;
                        const uint32_t * ws = ws3 + (b*RPB + q)/16*3;
                        if (i == 15) {
                            uint32_t u = q2m_and_or(ws[0] >> 19, 3u << 11, (127u + 12) << 23);
                            u = q2m_and_or(ws[1] >> 17, 3u << 13, u);
                            u = q2m_and_or(ws[2] >> 15, 3u << 15, u);
                            s = __uint_as_float(u) - (float) ((1 << 12) + 32);
                        } else {
                            switch (i%5) {
                                case 0: s = q2m_field<11, 6, 32>(ws[i/5] << 11); break;
                                case 1: s = q2m_field<17, 6, 32>(ws[i/5] << 11); break;
                                case 2: s = q2m_field<12, 6, 32>(ws[i/5]);       break;
                                case 3: s = q2m_field<11, 6, 32>(ws[i/5] >> 7);  break;
                                case 4: s = q2m_field<17, 6, 32>(ws[i/5] >> 7);  break;
                            }
                        }
                    }
#pragma unroll
                    for (int n = 0; n < N; ++n) {
                        p[q*N + n] = type == GGML_TYPE_Q2_0 ? acc[n] : acc[n]*s;
                    }
                }

                q2m_reduce<1, 16>(p, lane);
                q2m_reduce<2,  8>(p, lane);
                if constexpr (type == GGML_TYPE_Q2_0) {
                    // the four lanes of a group of 64 columns share their scales
                    const uint32_t * dp = (const uint32_t *) ((const uint16_t *) (data + lay.d) + (col/4)*nrows + r + (own & 24)/N);
#pragma unroll
                    for (int i = 0; i < 8; i += 2*N) {
                        const uint32_t u = dp[i/(2*N)];
                        const float d0 = __half2float(__ushort_as_half((unsigned short) (u & 0xFFFF)));
                        const float d1 = __half2float(__ushort_as_half((unsigned short) (u >> 16)));
#pragma unroll
                        for (int n = 0; n < N; ++n) {
                            p[i     + n] *= d0;
                            p[i + N + n] *= d1;
                        }
                    }
                }
                q2m_reduce<4, 4>(p, lane);
                q2m_reduce<8, 2>(p, lane);
                if constexpr (type != GGML_TYPE_Q2_0) {
                    // the 16 lanes of a super-block share d and dmin
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int64_t row = (col/16)*nrows + r + (own + i)/N;
                        if constexpr (type == GGML_TYPE_Q2_K) {
                            const uint32_t u = data[lay.d + row];
                            p[i] = p[i]*__half2float(__ushort_as_half((unsigned short) (u & 0xFFFF)))
                                 - mins[i]*__half2float(__ushort_as_half((unsigned short) (u >> 16)));
                        } else {
                            p[i] *= __half2float(__ushort_as_half(((const uint16_t *) (data + lay.d))[row]));
                        }
                    }
                }
                q2m_reduce<16, 1>(p, lane);

                float & s = sums[(warp*rows_per_block + rb + b*RPB)*N + own + (lane >> 4)];
                s = seg < nw ? p[0] : s + p[0];
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nr*N; i += blockDim.x) {
        float s = 0.0f;
        for (int w = 0; w < nw; ++w) {
            s += sums[w*rows_per_block*N + i];
        }
        y[(int64_t) (i%N)*sy + r0 + i/N] = s;
    }
}

template <ggml_type type>
static __global__ void q2m_to_f32(const uint32_t * __restrict__ data, float * __restrict__ dst, const int ne0, const int nrows, const int r0, const int nr) {
    const int64_t nl = ne0/16;
    const q2m_layout lay = q2m_get_layout(type, ne0, nrows);
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < nr*nl; i += (int64_t) gridDim.x*blockDim.x) {
        const int64_t r = r0 + i/nl, c = i%nl;
        float d, sub;
        uint32_t w, w2 = 0;
        if constexpr (type == GGML_TYPE_Q2_0) {
            w   = data[r*nl + c];
            d   = __half2float(__ushort_as_half(((const uint16_t *) (data + lay.d))[c/4*nrows + r]));
            sub = d;
        } else if constexpr (type == GGML_TYPE_Q2_K) {
            w   = data[r*nl + c];
            const uint32_t u = data[lay.d + c/16*nrows + r];
            d   = __half2float(__ushort_as_half((unsigned short) (u & 0xFFFF)))*(float) ((data[lay.s + r/8*nl + c] >> (r%8*4)) & 15);
            sub = __half2float(__ushort_as_half((unsigned short) (u >> 16)))   *(float) ((data[lay.m + r/8*nl + c] >> (r%8*4)) & 15);
        } else {
            const uint32_t * wp = data + r/2*3*nl + c;
            w  = wp[r%2*nl];
            w2 = wp[2*nl];
            w2 = ((w2 >> (r%2*15)) & 0x7FFF) | ((w >> 30) << 15) | (((w2 >> (30 + r%2)) & 1) << 17); // codes 10 to 15
            const uint32_t * sp = data + lay.s + r/16*3*nl + c;
            const int k = r%16;
            const int s = k < 15 ? (sp[k/5*nl] >> (k%5*6)) & 63 : (sp[0] >> 30) | ((sp[nl] >> 30) << 2) | ((sp[2*nl] >> 30) << 4);
            d   = __half2float(__ushort_as_half(((const uint16_t *) (data + lay.d))[c/16*nrows + r]))*(float) (s - 32);
            sub = 4.0f*d;
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t q = type != GGML_TYPE_Q3_K ? (w >> (2*k)) & 3 : k < 10 ? (w >> (3*k)) & 7 : (w2 >> (3*(k - 10))) & 7;
            dst[i*16 + k] = (float) q*d - sub;
        }
    }
}

// rows per block with the least idle time of the multiprocessors; the constant is the cost of a block that does not depend on its rows
static int q2m_rows_per_block(const int nrows, const int n, const int nsm) {
    int best = 32, best_cost = INT_MAX;
    for (int rpb = 32; rpb <= std::min(256, 416/n + 31); rpb += 32) {
        const int cost = ((nrows + rpb - 1)/rpb + nsm - 1)/nsm*(rpb + 12);
        if (cost < best_cost) {
            best = rpb;
            best_cost = cost;
        }
    }
    return best;
}

template <ggml_type type>
static void mul_mat_q2m(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int ne0 = src0->ne[0], nr = src0->ne[1], sx = src1->nb[1]/sizeof(float), sy = dst->nb[1]/sizeof(float);
    const int nc = ggml_nrows(src1), nseg = ne0/512;
    const uint32_t * data = (const uint32_t *) src0->data;
    const float * x = (const float *) src1->data;
    float * y = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    if (nc > 48) {
        // many columns: unpack some rows to F32 and let cuBLAS multiply them
        const int chunk = std::max<int>(32, (32 << 20)/ne0/32*32);
        ggml_cuda_pool_alloc<float> tmp(ctx.pool(), (int64_t) std::min(chunk, nr)*ne0);
        const float alpha = 1.0f, beta = 0.0f;
        for (int r = 0; r < nr; r += chunk) {
            const int n = std::min(chunk, nr - r);
            const int blocks = std::min<int64_t>(((int64_t) n*(ne0/16) + 255)/256, 65535);
            q2m_to_f32<type><<<blocks, 256, 0, stream>>>(data, tmp.get(), ne0, nr, r, n);
            CUBLAS_CHECK(cublasSgemm(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ne0, &alpha, tmp.get(), ne0, x, sx, &beta, y + r, sy));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int nw  = nseg%13 == 0 ? 13 : std::min(nseg, 16);
    for (int c = 0; c < nc;) {
        const int n = nc - c >= 4 ? 4 : nc - c >= 2 ? 2 : 1;
        const int rpb = q2m_rows_per_block(nr, n, nsm);
        const size_t shmem = (size_t) nw*rpb*n*sizeof(float);
        const auto launch = [&](auto kernel) {
            kernel<<<(nr + rpb - 1)/rpb, nw*32, shmem, stream>>>(data, x + (int64_t) c*sx, y + (int64_t) c*sy, nseg, nr, rpb, sx, sy);
        };
        switch (n) {
            case 1: launch(mul_mat_vec_q2m<type, 1>); break;
            case 2: launch(mul_mat_vec_q2m<type, 2>); break;
            case 4: launch(mul_mat_vec_q2m<type, 4>); break;
        }
        c += n;
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_q2m(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->ne[2]*src1->ne[3] == 1 || (src1->nb[2] == src1->nb[1]*src1->ne[1] && dst->nb[2] == dst->nb[1]*dst->ne[1]));
    switch (src0->type) {
        case GGML_TYPE_Q2_0: mul_mat_q2m<GGML_TYPE_Q2_0>(ctx, src0, src1, dst); break;
        case GGML_TYPE_Q2_K: mul_mat_q2m<GGML_TYPE_Q2_K>(ctx, src0, src1, dst); break;
        case GGML_TYPE_Q3_K: mul_mat_q2m<GGML_TYPE_Q3_K>(ctx, src0, src1, dst); break;
        default: GGML_ABORT("fatal error");
    }
}
