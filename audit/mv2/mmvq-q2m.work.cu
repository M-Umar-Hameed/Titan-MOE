#define Q2M_V1 16
#include "mmvq-q2m.cuh"

#include <cstring>
#include <map>
#include <thread>
#include <vector>

// Maxwell has no dp4a and slow integer to float conversions, so the normal kernels spend 2 to 4 times the time that the memory
// needs. Here one warp works on 512 columns: lane L keeps the 16 inputs of its columns in registers and reads the 16 codes of
// every row. A code becomes a float with one logic operation, 1 + code * 2^(p - 23) for a code at bit p; the input is
// multiplied by 2^(23 - p) once, and the sum of the ones is taken off with one constant per lane.
// The grids of the IQ types have (nearly) even steps, so two table lookups give such codes too: IQ2 has 8, 25, 43 and takes
// 8.5, 25.5, 42.5; IQ3_XXS has 4, 12, 20, ... 52, 62 and takes 60 for the last one; IQ1 and IQ3_S are exact.
//
// TQ1_0 becomes Q2_0 at the upload: 2 bits for every ternary digit, and the scale of 256 weights four times.
//
// Layout in VRAM (ne0 columns, ne1 rows, nl = ne0/16 lanes, 32 bit words), parts in this order. Every part [x][nl] is stored as
// [nl/32][x][32]: one warp reads its strip of 512 columns from top to bottom, and the distance of two rows is always 128 bytes.
//   a  codes      Q2_0, Q2_K        [row][nl]        16 codes
//                 Q3_K              [row/2][3][nl]   10 codes of the even row, 10 of the odd row, 5 + 5; bits 30, 31: the 16th
//                 IQ1_S, IQ1_M      [row/2][nl]      2 x 8 bits grid index per row
//                 IQ2_XXS, IQ2_XS   [row][nl]        2 x (9 bits grid index, 7 bits signs)
//                 IQ2_S             [row][nl]        2 x (8 bits grid index, 8 bits signs)
//                 IQ3_XXS, IQ3_S    [row][nl]        4 x 8 bits grid index
//                 IQ4_XS            [row][2][nl]     8 codes
//   b  signs      IQ3_XXS, IQ3_S    [row/2][nl]      bit 4k + 2 (row % 2) + h: weight k of half h; spread like this they become
//                                                    a mask for the codes without a table
//   c  high bits  IQ2_S, IQ3_S      [row/8][nl]      4 bits per row for the grid indices
//                 IQ1_S, IQ1_M      [row/4][nl]      2 x (3 bits for the grid index, 1 bit sign of the shift) per row
//   s  scales     Q2_K, IQ1_*, IQ2_XS, IQ2_S [row/8][nl]  4 bits per row
//                 Q3_K              [row/16][3][nl]  5 of 6 bits per word; bits 30, 31: the 16th scale
//                 IQ2_XXS, IQ3_*    [row/16][nl]     8 x 4 bits, IQ4_XS [row/8][nl] 4 x 8 bits: two lanes share a scale, the
//                                                    even lane has those of the rows with row & 4 == 0, the odd lane the others
//   m  mins       Q2_K              [row/8][nl]      4 bits per row
//   d  fp16       Q2_0 [ne0/64][row], Q2_K [ne0/256][row][2], others [ne0/256][row]

static char q2m_marker;

static ggml_type q2m_type(const ggml_tensor * tensor) {
    return tensor->type == GGML_TYPE_TQ1_0 ? GGML_TYPE_Q2_0 : tensor->type;
}

// both have the same layout here
static constexpr __host__ __device__ bool q2m_iq1(const ggml_type t) {
    return t == GGML_TYPE_IQ1_S || t == GGML_TYPE_IQ1_M;
}

static constexpr __host__ __device__ bool q2m_iq2(const ggml_type t) {
    return t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S;
}

static constexpr __host__ __device__ bool q2m_iq3(const ggml_type t) {
    return t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
}

// one scale for the 32 weights of two lanes
static constexpr __host__ __device__ bool q2m_pair(const ggml_type t) {
    return t == GGML_TYPE_IQ2_XXS || q2m_iq3(t) || t == GGML_TYPE_IQ4_XS;
}

bool ggml_cuda_q2m_is(const ggml_tensor * tensor) {
    return tensor->extra == &q2m_marker;
}

static const std::string & q2m_env() {
    static const std::string env = getenv("GGML_CUDA_Q2M") ? getenv("GGML_CUDA_Q2M") : "";
    return env;
}

// test-backend-ops (GGML_CUDA_Q2M=all) reads the weights back for the CPU
static std::map<const void *, std::vector<char>> q2m_originals;

void ggml_cuda_q2m_get(const ggml_tensor * tensor, void * data, const size_t offset, const size_t size) {
    GGML_ASSERT(q2m_env() == "all" && "weights with the layout of mmvq-q2m.cu can not be read back");
    memcpy(data, q2m_originals.at(tensor->data).data() + offset, size);
}

bool ggml_cuda_q2m_wanted(const ggml_tensor * tensor, const int cc) {
    const std::string & env = q2m_env();
    const ggml_type t = q2m_type(tensor);
    return (t == GGML_TYPE_Q2_0 || t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K || t == GGML_TYPE_IQ4_XS || q2m_iq1(t) || q2m_iq2(t) || q2m_iq3(t)) &&
        cc < GGML_CUDA_CC_PASCAL && env != "0" && tensor->view_src == nullptr &&
        tensor->ne[0] % 512 == 0 && tensor->ne[1] % 32 == 0 && ggml_nelements(tensor) == tensor->ne[0]*tensor->ne[1] &&
        (env == "all" || strncmp(tensor->name, "blk.", 4) == 0 || strcmp(tensor->name, "output.weight") == 0);
}

struct q2m_layout {
    int64_t b, c, s, m, d, size; // offsets in words, a starts at 0
};

static __host__ __device__ __forceinline__ q2m_layout q2m_get_layout(const ggml_type t, const int64_t ne0, const int64_t ne1) {
    const int64_t nl = ne0/16, n8 = ne1/8*nl;
    const bool k3 = t == GGML_TYPE_Q3_K;
    q2m_layout l;
    l.b    =       (k3 ? 12*n8 : t == GGML_TYPE_IQ4_XS ? 16*n8 : q2m_iq1(t) ? 4*n8 : 8*n8);
    l.c    = l.b + (q2m_iq3(t) ? 4*n8 : 0);
    l.s    = l.c + (q2m_iq1(t) ? 2*n8 : t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_S ? n8 : 0);
    l.m    = l.s + (t == GGML_TYPE_Q2_0 ? 0 : k3 ? n8*3/2 : t == GGML_TYPE_IQ2_XXS || q2m_iq3(t) ? n8/2 : n8);
    l.d    = l.m + (t == GGML_TYPE_Q2_K ? n8 : 0);
    l.size = l.d + ne1*(t == GGML_TYPE_Q2_0 ? ne0/128 : t == GGML_TYPE_Q2_K ? ne0/256 : ne0/512);
    return l;
}

// rows of the parts, x above
struct q2m_rows {
    int64_t a, b, c, s, m;
};

static __host__ __device__ __forceinline__ q2m_rows q2m_get_rows(const ggml_type t, const int64_t ne1) {
    const bool k3 = t == GGML_TYPE_Q3_K;
    return {
        k3 ? ne1/2*3 : t == GGML_TYPE_IQ4_XS ? ne1*2 : q2m_iq1(t) ? ne1/2 : ne1,
        ne1/2,
        q2m_iq1(t) ? ne1/4 : ne1/8,
        k3 ? ne1/16*3 : t == GGML_TYPE_IQ2_XXS || q2m_iq3(t) ? ne1/16 : ne1/8,
        ne1/8,
    };
}

// word of the lane l in row x of a part with the given offset and number of rows
static __host__ __device__ __forceinline__ int64_t q2m_at(const int64_t off, const int64_t rows, const int64_t x, const int64_t l) {
    return off + (l/32*rows + x)*32 + l%32;
}

size_t ggml_cuda_q2m_size(const ggml_tensor * tensor) {
    return q2m_get_layout(q2m_type(tensor), tensor->ne[0], tensor->ne[1]).size*4;
}

// rows r0 to r1, both multiples of 32
static void q2m_pack_rows(const ggml_type type, const void * data, uint32_t * out, const int64_t ne0, const int64_t ne1, const int64_t r0, const int64_t r1) {
    const int64_t ns = ne0/256;
    const ggml_type lt = type == GGML_TYPE_TQ1_0 ? GGML_TYPE_Q2_0 : type;
    const q2m_layout lay = q2m_get_layout(lt, ne0, ne1);
    const q2m_rows   pr  = q2m_get_rows(lt, ne1);
    ggml_half * d16 = (ggml_half *) (out + lay.d);
    for (int64_t r = r0; r < r1; ++r) {
        if (type == GGML_TYPE_TQ1_0) {
            static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
            const block_tq1_0 * b = (const block_tq1_0 *) data + r*ns;
            for (int64_t i = 0; i < ns; ++i) {
                for (int e = 0; e < 256; ++e) {
                    // 32 bytes with 5 digits, 16 bytes with 5 digits, 4 bytes with 4 digits
                    const uint8_t v = e < 160 ? b[i].qs[e%32] : e < 240 ? b[i].qs[32 + (e - 160)%16] : b[i].qh[(e - 240)%4];
                    const uint8_t q = v*pow3[e < 160 ? e/32 : e < 240 ? (e - 160)/16 : (e - 240)/4];
                    out[q2m_at(0, pr.a, r, i*16 + e/16)] |= (((uint32_t) q*3) >> 8) << (2*(e%16));
                }
                for (int g = 0; g < 4; ++g) {
                    d16[(i*4 + g)*ne1 + r] = b[i].d;
                }
            }
            continue;
        }
        if (type == GGML_TYPE_Q2_0) {
            const block_q2_0 * b = (const block_q2_0 *) data + r*(ne0/64);
            for (int64_t i = 0; i < ne0/64; ++i) {
                memcpy(out + q2m_at(0, pr.a, r, i*4), b[i].qs, sizeof(b[i].qs));
                d16[i*ne1 + r] = b[i].d;
            }
            continue;
        }
        const int own = r%8/4; // the lane of a pair that has the scale of this row
        for (int64_t i = 0; i < ns; ++i) {
            uint32_t * a  = out + q2m_at(0,     pr.a, r,   i*16), * sb  = out + q2m_at(lay.b, pr.b, r/2,  i*16);
            uint32_t * s8 = out + q2m_at(lay.s, pr.s, r/8, i*16), * s16 = out + q2m_at(lay.s, pr.s, r/16, i*16);
            uint32_t * hi = out + q2m_at(lay.c, pr.c, r/8, i*16);
            const int n8 = r%8*4, n16 = (r%16/8*4 + r%4)*4;
            const auto put_signs = [&](const int g, const uint32_t signs) { // group g of 8 weights
                for (int k = 0; k < 8; ++k) {
                    sb[g/2] |= ((signs >> k) & 1) << (4*k + r%2*2 + g%2);
                }
            };
            switch (type) {
                case GGML_TYPE_Q2_K: {
                    const block_q2_K & b = ((const block_q2_K *) data)[r*ns + i];
                    for (int j = 0; j < 256; ++j) {
                        a[j/16] |= (uint32_t) ((b.qs[j/128*32 + j%32] >> (j%128/32*2)) & 3) << (2*(j%16));
                    }
                    for (int j = 0; j < 16; ++j) {
                        s8[j]                                       |= (uint32_t) (b.scales[j] & 15) << n8;
                        out[q2m_at(lay.m, pr.m, r/8, i*16 + j)] |= (uint32_t) (b.scales[j] >> 4) << n8;
                    }
                    memcpy(&d16[(i*ne1 + r)*2], &b.dm, sizeof(b.dm)); // d and dmin
                } break;
                case GGML_TYPE_Q3_K: {
                    const block_q3_K & b = ((const block_q3_K *) data)[r*ns + i];
                    const int odd = r%2, k = r%16;
                    for (int l = 0; l < 16; ++l) {
                        uint8_t c[16];
                        for (int j = 0; j < 16; ++j) {
                            const int e = l*16 + j;
                            c[j] = ((b.qs[e/128*32 + e%32] >> (e%128/32*2)) & 3) | (((b.hmask[e%32] >> (e/32)) & 1) << 2);
                        }
                        uint32_t * w = out + q2m_at(0, pr.a, r/2*3, i*16 + l);
                        for (int j = 0; j < 10; ++j) {
                            w[odd*32] |= (uint32_t) c[j] << (3*j);
                        }
                        for (int j = 10; j < 15; ++j) {
                            w[2*32] |= (uint32_t) c[j] << (3*(j - 10) + 15*odd);
                        }
                        w[odd*32] |= (uint32_t) (c[15] & 3) << 30;
                        w[2*32]   |= (uint32_t) (c[15] >> 2) << (30 + odd);
                        const int s = ((b.scales[l%8] >> (l/8*4)) & 15) | (((b.scales[8 + l%4] >> (l/4*2)) & 3) << 4);
                        uint32_t * ws = out + q2m_at(lay.s, pr.s, r/16*3, i*16 + l);
                        if (k < 15) {
                            ws[k/5*32] |= (uint32_t) s << (k%5*6);
                        } else {
                            for (int j = 0; j < 3; ++j) {
                                ws[j*32] |= (uint32_t) ((s >> (2*j)) & 3) << 30;
                            }
                        }
                    }
                    d16[i*ne1 + r] = b.d;
                } break;
                case GGML_TYPE_IQ1_S:
                case GGML_TYPE_IQ1_M: {
                    const bool m = type == GGML_TYPE_IQ1_M;
                    const block_iq1_s & bs = ((const block_iq1_s *) data)[r*ns + (m ? 0 : i)];
                    const block_iq1_m & bm = ((const block_iq1_m *) data)[r*ns + (m ? i : 0)];
                    uint16_t sc[4] = {};
                    if (m) {
                        memcpy(sc, bm.scales, sizeof(sc));
                    }
                    for (int l = 0; l < 16; ++l) {
                        const uint8_t * q = (m ? bm.qs : bs.qs) + 2*l;
                        const uint32_t h  = m ? 0 : bs.qh[l/2];
                        const uint32_t h2 = (h >> (l%2*6)) & 63; // 2 x 3 bits
                        const uint32_t hb = m ? bm.qh[l] : (h2 & 7) | ((h2 >> 3) << 4) | ((h >> 15)*0x88);
                        const uint32_t s  = m ? (sc[l/4] >> (l%4*3)) & 7 : (h >> 12) & 7;
                        out[q2m_at(0, pr.a, r/2, i*16 + l)]     |= (uint32_t) (q[0] | (q[1] << 8)) << (r%2*16);
                        out[q2m_at(lay.c, pr.c, r/4, i*16 + l)] |= hb << (r%4*8);
                        s8[l]                          |= s << n8;
                    }
                    if (m) {
                        const uint16_t d = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                        memcpy(&d16[i*ne1 + r], &d, sizeof(d));
                    } else {
                        d16[i*ne1 + r] = bs.d;
                    }
                } break;
                case GGML_TYPE_IQ2_XXS: {
                    const block_iq2_xxs & b = ((const block_iq2_xxs *) data)[r*ns + i];
                    for (int p = 0; p < 8; ++p) {
                        uint32_t u[2];
                        memcpy(u, b.qs + 4*p, sizeof(u));
                        for (int l = 0; l < 4; ++l) {
                            a[p*2 + l/2] |= (((u[0] >> (8*l)) & 255) | (((u[1] >> (7*l)) & 127) << 9)) << (l%2*16);
                        }
                        s16[p*2 + own] |= (u[1] >> 28) << n16;
                    }
                    d16[i*ne1 + r] = b.d;
                } break;
                case GGML_TYPE_IQ2_XS: {
                    const block_iq2_xs & b = ((const block_iq2_xs *) data)[r*ns + i];
                    memcpy(a, b.qs, sizeof(b.qs));
                    for (int l = 0; l < 16; ++l) {
                        s8[l] |= (uint32_t) ((b.scales[l/2] >> (l%2*4)) & 15) << n8;
                    }
                    d16[i*ne1 + r] = b.d;
                } break;
                case GGML_TYPE_IQ2_S: {
                    const block_iq2_s & b = ((const block_iq2_s *) data)[r*ns + i];
                    for (int g = 0; g < 32; ++g) {
                        a[g/2]  |= (uint32_t) (b.qs[g] | (b.qs[32 + g] << 8)) << (g%2*16);
                        hi[g/2] |= (uint32_t) ((b.qh[g/4] >> (g%4*2)) & 3) << (n8 + g%2*2);
                    }
                    for (int l = 0; l < 16; ++l) {
                        s8[l] |= (uint32_t) ((b.scales[l/2] >> (l%2*4)) & 15) << n8;
                    }
                    d16[i*ne1 + r] = b.d;
                } break;
                case GGML_TYPE_IQ3_XXS: {
                    const block_iq3_xxs & b = ((const block_iq3_xxs *) data)[r*ns + i];
                    memcpy(a, b.qs, 64);
                    for (int p = 0; p < 8; ++p) {
                        uint32_t u;
                        memcpy(&u, b.qs + 64 + 4*p, sizeof(u));
                        for (int l = 0; l < 4; ++l) {
                            put_signs(p*4 + l, ksigns_iq2xs[(u >> (7*l)) & 127]);
                        }
                        s16[p*2 + own] |= (u >> 28) << n16;
                    }
                    d16[i*ne1 + r] = b.d;
                } break;
                case GGML_TYPE_IQ3_S: {
                    const block_iq3_s & b = ((const block_iq3_s *) data)[r*ns + i];
                    memcpy(a, b.qs, 64);
                    for (int l = 0; l < 16; ++l) {
                        put_signs(2*l + 0, b.signs[2*l + 0]);
                        put_signs(2*l + 1, b.signs[2*l + 1]);
                        hi[l] |= (uint32_t) ((b.qh[l/2] >> (l%2*4)) & 15) << n8;
                    }
                    for (int p = 0; p < 8; ++p) {
                        s16[p*2 + own] |= (uint32_t) ((b.scales[p/2] >> (p%2*4)) & 15) << n16;
                    }
                    d16[i*ne1 + r] = b.d;
                } break;
                case GGML_TYPE_IQ4_XS: {
                    const block_iq4_xs & b = ((const block_iq4_xs *) data)[r*ns + i];
                    for (int j = 0; j < 128; ++j) {
                        uint32_t * w = out + q2m_at(0, pr.a, 2*r + j%16/8, i*16 + j/16*2);
                        w[0] |= (uint32_t) (b.qs[j] & 15) << (j%8*4);
                        w[1] |= (uint32_t) (b.qs[j] >> 4) << (j%8*4);
                    }
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t s = ((b.scales_l[p/2] >> (p%2*4)) & 15) | (((b.scales_h >> (2*p)) & 3) << 4);
                        s8[p*2 + own] |= s << (r%4*8);
                    }
                    d16[i*ne1 + r] = b.d;
                } break;
                default: GGML_ABORT("fatal error");
            }
        }
    }
}

void ggml_cuda_q2m_upload(ggml_tensor * tensor, const void * data, cudaStream_t stream) {
    const int64_t ne0 = tensor->ne[0], ne1 = tensor->ne[1];
    std::vector<uint32_t> tmp(ggml_cuda_q2m_size(tensor)/4);
    std::vector<std::thread> threads;
    const int64_t nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency()/2)), step = (ne1/32 + nt - 1)/nt*32;
    for (int64_t r = 0; r < ne1; r += step) {
        threads.emplace_back(q2m_pack_rows, tensor->type, data, tmp.data(), ne0, ne1, r, std::min(ne1, r + step));
    }
    for (auto & t : threads) {
        t.join();
    }
    if (q2m_env() == "all") {
        q2m_originals[tensor->data].assign((const char *) data, (const char *) data + ggml_nbytes(tensor));
    }
    CUDA_CHECK(cudaMemcpyAsync(tensor->data, tmp.data(), tmp.size()*4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    tensor->extra = &q2m_marker;
}

// three-input logic, the compiler often makes two instructions of it
template <int LUT> static __device__ __forceinline__ uint32_t q2m_lop3(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return r;
}

static __device__ __forceinline__ uint32_t q2m_and_or(const uint32_t w, const uint32_t m, const uint32_t o) {
    return q2m_lop3<0xEA>(w, m, o);
}

static __device__ __forceinline__ float q2m_select(const int m, const float a, const float b) {
    return __uint_as_float(q2m_lop3<0xCA>(m, __float_as_uint(a), __float_as_uint(b)));
}

static __device__ __forceinline__ uint32_t q2m_shift(const uint32_t w, const int n) {
    return n > 0 ? w << n : w >> -n;
}

// w << S that the compiler can not turn into a multiplication (three instructions) together with a subtraction
template <int S> static __device__ __forceinline__ uint32_t q2m_shl(const uint32_t w) {
    uint32_t r;
    asm("shl.b32 %0, %1, %2;" : "=r"(r) : "r"(w), "n"(S));
    return r;
}

// the number in the BITS bits from bit P on, minus SUB2/2; P + BITS <= 23
template <int P, int BITS, int SUB2> static __device__ __forceinline__ float q2m_field(const uint32_t w) {
    return __uint_as_float(q2m_and_or(w, ((1u << BITS) - 1) << P, (127u + 23 - P) << 23)) - ((float) (1 << (23 - P)) + 0.5f*SUB2);
}

// number i of 8 numbers with 4 bits
template <int SUB2> static __device__ __forceinline__ float q2m_nibble(const uint32_t w, const int i) {
    switch (i) {
        case 0:  return q2m_field<12, 4, SUB2>(w << 12);
        case 1:  return q2m_field<16, 4, SUB2>(w << 12);
        case 2:  return q2m_field< 8, 4, SUB2>(w);
        case 3:  return q2m_field<12, 4, SUB2>(w);
        case 4:  return q2m_field<16, 4, SUB2>(w);
        case 5:  return q2m_field< 8, 4, SUB2>(w >> 12);
        case 6:  return q2m_field<12, 4, SUB2>(w >> 12);
        default: return q2m_field<16, 4, SUB2>(w >> 12);
    }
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

// bit position of code k when it is added
static constexpr __host__ __device__ int q2m_pos(const ggml_type t, const int k) {
    return t == GGML_TYPE_Q3_K ? (k < 15 ? 8 + 3*(k%5) : 18) :
        t == GGML_TYPE_IQ4_XS  ? 23 : // table value, no offset
        q2m_iq1(t)             ? 7 + 2*(k%8) :
        q2m_iq3(t)             ? 7 + 4*((k + 2)%4) :
        q2m_iq2(t)             ? 8 + 3*(k%8 < 5 ? k%8 : k%8 - 4) :
        k < 5 ? 12 + 2*k : k < 11 ? 2*k : 2*k - 12;
}

// value of a code: code - OFF2/2
static constexpr __host__ __device__ int q2m_off2(const ggml_type t) {
    return t == GGML_TYPE_Q3_K ? 8 : t == GGML_TYPE_Q2_0 || q2m_iq1(t) ? 2 : q2m_iq2(t) ? 7 : q2m_iq3(t) ? 15 : 0;
}

template <int N> static __device__ __forceinline__ void q2m_add(const uint32_t w, const int pos, const int bits, const float * xs, float * acc) {
    const float f = __uint_as_float(q2m_and_or(w, ((1u << bits) - 1) << pos, 0x3F800000));
#pragma unroll
    for (int n = 0; n < N; ++n) {
        acc[n] = fmaf(f, xs[n], acc[n]);
    }
}

// Sums per batch. The registers of a multiprocessor are split between its four schedulers: 13 warps get at most 128 each, and
// two blocks fit with 72. With 16 sums for one column more blocks run at once.
#ifndef Q2M_V1
#define Q2M_V1 16
#endif
static constexpr __host__ __device__ int q2m_sums(const int n) {
    return n == 1 ? Q2M_V1 : 32;
}

// The V sums of a batch are V/N rows x N columns. Lane bit 0 decides over the highest bit of the index; for the types where
// two lanes share a scale this is bit 2 of the row.
template <bool PAIR, int V, int N> static constexpr __device__ __forceinline__ int q2m_index(const int row, const int col) {
    return !PAIR || N == 4 ? row*N + col : ((row >> 2) & 1)*(V/2) + ((row >> 3)*4 + (row & 3))*N + col;
}

template <bool PAIR, int V, int N> static constexpr __device__ __forceinline__ int q2m_row(const int v) {
    return !PAIR || N == 4 ? v/N : v/(V/2)*4 + (v%(V/2)/N/4)*8 + (v%(V/2)/N & 3);
}

#define Q2M_MAX_WARPS 13 // 6656 columns

template <ggml_type type, int N>
__launch_bounds__(Q2M_MAX_WARPS*32, 1)
static __global__ void mul_mat_vec_q2m(
        const uint32_t * __restrict__ data, const float * __restrict__ x, float * __restrict__ y,
        const int nseg, const int nrows, const int rows_per_block, const int sx, const int sy) {
    constexpr bool PAIR = q2m_pair(type), IQ1 = q2m_iq1(type), IQ2 = q2m_iq2(type), IQ3 = q2m_iq3(type), K3 = type == GGML_TYPE_Q3_K;
    constexpr bool S7  = type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS;                               // 8th sign: parity
    constexpr int  NT  = IQ1 ? NGRID_IQ1S : type == GGML_TYPE_IQ2_S ? 1024 : type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ3_S ? 512 : IQ2 || IQ3 ? 256 : 0;
    constexpr int  V   = q2m_sums(N), RPB = V/N;                                                              // sums and rows of a batch
    constexpr int  NB  = N == 4 && (K3 || IQ3 || type == GGML_TYPE_IQ2_XXS) ? 2 : 1;                          // batches per step
    extern __shared__ float sums[];
    __shared__ uint32_t tab[IQ1 ? NT : IQ2 ? NT + 256 : IQ3 ? 2*NT : type == GGML_TYPE_IQ4_XS ? 16*32 : 1];

    const int nw = blockDim.x/32, warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int r0 = blockIdx.x*rows_per_block, nr = min(rows_per_block, nrows - r0);
    const int own = (((lane & 1) << 4) | ((lane & 2) << 2) | (lane & 4) | ((lane & 8) >> 2))*V/32; // first of the last V/16 sums of a lane
    const q2m_layout lay = q2m_get_layout(type, nseg*512, nrows);
    const q2m_rows   pr  = q2m_get_rows(type, nrows);
    const auto look = [&](const int base, const uint32_t off) { return *(const uint32_t *) ((const char *) (tab + base) + off); };

    if constexpr (NT > 0) {
        for (int i = threadIdx.x; i < NT; i += blockDim.x) {
            if constexpr (IQ1) {
                uint32_t u = 0;
                for (int k = 0; k < 8; ++k) {
                    u |= ((iq1s_grid_gpu[i] >> (k%4*8 + k/4*4)) & 3) << (7 + 2*k); // -1, 0, 1 plus 1
                }
                tab[i] = u;
            } else if constexpr (IQ2) {
                const uint8_t * g = (const uint8_t *) ((type == GGML_TYPE_IQ2_XXS ? iq2xxs_grid : type == GGML_TYPE_IQ2_XS ? iq2xs_grid : iq2s_grid) + i);
                uint32_t u = 0;
                for (int k = 0; k < 8; ++k) {
                    u |= (uint32_t) (4 + (g[k] >> 4)) << (8 + 3*k); // 8, 25, 43
                }
                tab[i] = u;
            } else {
                const uint8_t * g = (const uint8_t *) ((type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid : iq3s_grid) + i);
                uint32_t u = 0;
                for (int k = 0; k < 4; ++k) {
                    u |= (uint32_t) (8 + (g[k] >> (type == GGML_TYPE_IQ3_XXS ? 3 : 1))) << (4*k);
                }
                tab[i]      = u;
                tab[NT + i] = u << 16;
            }
        }
        for (int i = threadIdx.x; i < (!IQ2 ? 0 : S7 ? 128 : 256); i += blockDim.x) {
            const uint32_t s = S7 ? ksigns_iq2xs[i] : i;
            uint32_t u = 0;
            for (int k = 0; k < 8; ++k) {
                if (s & (1u << k)) {
                    u |= 7u << (8 + 3*k);
                }
            }
            tab[NT + i] = u;
        }
        __syncthreads();
    }
    if constexpr (type == GGML_TYPE_IQ4_XS) {
        for (int i = threadIdx.x; i < 16*32; i += blockDim.x) {
            tab[i] = __float_as_uint((float) kvalues_iq4nl[i/32]);
        }
        __syncthreads();
    }

    for (int seg = warp; seg < nseg; seg += nw) {
        const int64_t col = seg*32 + lane;
        float xs[16][N], cst[N], xsum[N], xhalf[N];
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const float4 * xp = (const float4 *) (x + (int64_t) n*sx + col*16);
            cst[n] = xsum[n] = xhalf[n] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v4 = xp[i];
                const float v[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xs[4*i + j][n] = v[j]*(float) (1 << (23 - q2m_pos(type, 4*i + j)));
                    cst[n]  -= type == GGML_TYPE_IQ4_XS ? 0.0f : xs[4*i + j][n] + 0.5f*q2m_off2(type)*v[j];
                    xsum[n] += v[j];
                    xhalf[n] += i < 2 ? v[j] : 0.0f;
                }
            }
        }

        // the parts of this lane from row r0 on
        const uint32_t * pa = data + q2m_at(0,     pr.a, K3 ? r0/2*3 : IQ1 ? r0/2 : type == GGML_TYPE_IQ4_XS ? r0*2 : r0, col);
        const uint32_t * pb = data + q2m_at(lay.b, pr.b, r0/2, col);
        const uint32_t * pc = data + q2m_at(lay.c, pr.c, IQ1 ? r0/4 : r0/8, col);
        const uint32_t * p8 = data + q2m_at(lay.s, pr.s, r0/8, col);
        const uint32_t * p16 = data + q2m_at(lay.s, pr.s, K3 ? r0/16*3 : r0/16, col);
        const uint32_t * pm = data + q2m_at(lay.m, pr.m, r0/8, col);
        const int group = type == GGML_TYPE_Q2_0 ? 4 : 16; // lanes that share fp16 values
        const int64_t dr = (col/group)*nrows + r0 + (type == GGML_TYPE_Q2_0 ? own/(V/4)*(V/4)/N : q2m_row<PAIR, V, N>(own));

        for (int rb = 0; rb < nr; rb += NB*RPB) {
            uint32_t w16[6]; // scales of 16 rows
            if constexpr (K3 || IQ3 || type == GGML_TYPE_IQ2_XXS) {
#pragma unroll
                for (int i = 0; i < (K3 ? 3 : 1)*(RPB == 32 ? 2 : 1); ++i) {
                    w16[i] = p16[(rb/16*(K3 ? 3 : 1) + i)*32];
                }
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int r = rb + b*RPB; // all of a batch are constant distances from these
                const uint32_t * a = pa + (K3 ? r/2*3 : IQ1 ? r/2 : type == GGML_TYPE_IQ4_XS ? r*2 : r)*32;
                const uint32_t * a2 = pb + r/2*32, * ac = pc + (IQ1 ? r/4 : r/8)*32, * a8 = p8 + r/8*32;
                float mins[V];
                if constexpr (type == GGML_TYPE_Q2_K) {
#pragma unroll
                    for (int q = 0; q < RPB; q += 8) {
                        const uint32_t w = pm[(r/8 + q/8)*32];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float f = q2m_nibble<0>(w, i);
#pragma unroll
                            for (int n = 0; n < N; ++n) {
                                mins[(q + i)*N + n] = f*xsum[n];
                            }
                        }
                    }
                    q2m_reduce<1, V/ 2>(mins, lane);
                    q2m_reduce<2, V/ 4>(mins, lane);
                    q2m_reduce<4, V/ 8>(mins, lane);
                    q2m_reduce<8, V/16>(mins, lane);
                }

                float p[V];
                uint32_t w2 = 0, wc = 0, ws = 0;
#pragma unroll
                for (int q = 0; q < RPB; ++q) {
                    const int odd = q%2;
                    float acc[N], s = 1.0f;
#pragma unroll
                    for (int n = 0; n < N; ++n) {
                        acc[n] = cst[n];
                    }
                    if constexpr (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S) {
                        if (q%8 == 0) {
                            wc = ac[q/8*32];
                        }
                    }
                    if constexpr (type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q2_K) {
                        const uint32_t w = a[q*32], wl = w << 12, wr = w >> 12;
#pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            q2m_add<N>(k < 5 ? wl : k < 11 ? w : wr, q2m_pos(type, k), 2, xs[k], acc);
                        }
                    }
                    if constexpr (K3) {
                        const uint32_t w = a[(q/2*3 + odd)*32], wl = w << 8, wr = w >> 7;
                        if (!odd) {
                            w2 = a[(q/2*3 + 2)*32];
                        }
                        const uint32_t wh = odd ? w2 >> 7 : w2 << 8;
#pragma unroll
                        for (int k = 0; k < 15; ++k) {
                            q2m_add<N>(k < 5 ? wl : k < 10 ? wr : wh, q2m_pos(type, k), 3, xs[k], acc);
                        }
                        const uint32_t hi = q2m_and_or(w2 >> (10 + odd), 1u << 20, 0x3F800000);
                        const float f = __uint_as_float(q2m_and_or(w >> 12, 3u << 18, hi));
#pragma unroll
                        for (int n = 0; n < N; ++n) {
                            acc[n] = fmaf(f, xs[15][n], acc[n]);
                        }
                    }
                    if constexpr (IQ1) {
                        if (!odd) {
                            w2 = a[q/2*32];
                        }
                        if (q%4 == 0) {
                            wc = ac[q/4*32];
                        }
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint32_t i = q2m_and_or(q2m_shift(w2, 2 - 16*odd - 8*h), 0x3FC, q2m_shift(wc, 10 - q%4*8 - 4*h) & 0x1C00);
                            const uint32_t c = look(0, i);
#pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                q2m_add<N>(c, q2m_pos(type, k), 2, xs[8*h + k], acc);
                            }
                            const float f = __uint_as_float(q2m_and_or(q2m_shift(wc, 28 - q%4*8 - 4*h), 0x80000000, 0x3E000000)); // 0.125
#pragma unroll
                            for (int n = 0; n < N; ++n) {
                                acc[n] = fmaf(f, h == 0 ? xhalf[n] : xsum[n] - xhalf[n], acc[n]);
                            }
                        }
                    }
                    if constexpr (IQ2) {
                        const uint32_t w = a[q*32];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            uint32_t c;
                            if constexpr (type == GGML_TYPE_IQ2_S) {
                                const uint32_t i = q2m_and_or(q2m_shift(w, 2 - 16*h), 0x3FC, q2m_shift(wc, 10 - q%8*4 - 2*h) & 0xC00);
                                c = look(0, i) ^ look(NT, q2m_shift(w, -6 - 16*h) & 0x3FC);
                            } else {
                                c = look(0, q2m_shift(w, 2 - 16*h) & (type == GGML_TYPE_IQ2_XXS ? 0x3FC : 0x7FC)) ^ look(NT, q2m_shift(w, -7 - 16*h) & 0x1FC);
                            }
                            const uint32_t cr = c >> 12;
#pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                q2m_add<N>(k < 5 ? c : cr, q2m_pos(type, k), 3, xs[8*h + k], acc);
                            }
                        }
                    }
                    if constexpr (IQ3) {
                        const uint32_t w = a[q*32];
                        if (!odd) {
                            w2 = a2[q/2*32];
                        }
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            uint32_t i0 = q2m_shift(w, 2 - 16*h) & 0x3FC, i1 = q2m_shift(w, -6 - 16*h) & 0x3FC;
                            if constexpr (type == GGML_TYPE_IQ3_S) {
                                i0 = q2m_and_or(q2m_shift(wc, 10 - q%8*4 - 2*h), 0x400, i0);
                                i1 = q2m_and_or(q2m_shift(wc,  9 - q%8*4 - 2*h), 0x400, i1);
                            }
                            const uint32_t m = q2m_shift(w2, -2*odd - h) & 0x11111111; // one bit per negative weight
                            const uint32_t c = q2m_lop3<0x56>(look(0, i0), look(NT, i1), q2m_shl<4>(m) - m); // (a | b) ^ c
                            const uint32_t c1 = c >> 1, c2 = __funnelshift_r(c, c, 17);
#pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                q2m_add<N>(k >= 2 && k < 6 ? c1 : c2, q2m_pos(type, k), 4, xs[8*h + k], acc);
                            }
                        }
                    }
                    if constexpr (type == GGML_TYPE_IQ4_XS) {
#pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            if (k%8 == 0) {
                                w2 = a[(q*2 + k/8)*32];
                            }
                            // a column of the table per lane, so the lanes never meet in a memory bank
                            const float f = __uint_as_float(look(0, q2m_and_or(q2m_shift(w2, 7 - 4*(k%8)), 0x780, lane*4)));
#pragma unroll
                            for (int n = 0; n < N; ++n) {
                                acc[n] = fmaf(f, xs[k][n], acc[n]);
                            }
                        }
                    }

                    if constexpr (type == GGML_TYPE_Q2_K || IQ1 || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
                        if (q%8 == 0) {
                            ws = a8[q/8*32];
                        }
                        s = q2m_nibble<IQ1 || IQ2 ? -1 : 0>(ws, q%8);
                    }
                    if constexpr (K3) {
                        const int i = (b*RPB + q)%16;
                        const uint32_t * wk = w16 + (b*RPB + q)/16*3;
                        if (i == 15) {
                            uint32_t u = q2m_and_or(wk[0] >> 19, 3u << 11, (127u + 12) << 23);
                            u = q2m_and_or(wk[1] >> 17, 3u << 13, u);
                            u = q2m_and_or(wk[2] >> 15, 3u << 15, u);
                            s = __uint_as_float(u) - (float) ((1 << 12) + 32);
                        } else {
                            switch (i%5) {
                                case 0: s = q2m_field<11, 6, 64>(wk[i/5] << 11); break;
                                case 1: s = q2m_field<17, 6, 64>(wk[i/5] << 11); break;
                                case 2: s = q2m_field<12, 6, 64>(wk[i/5]);       break;
                                case 3: s = q2m_field<11, 6, 64>(wk[i/5] >> 7);  break;
                                case 4: s = q2m_field<17, 6, 64>(wk[i/5] >> 7);  break;
                            }
                        }
                    }
#pragma unroll
                    for (int n = 0; n < N; ++n) {
                        p[q2m_index<PAIR, V, N>(q, n)] = PAIR || type == GGML_TYPE_Q2_0 ? acc[n] : acc[n]*s;
                    }
                }

                q2m_reduce<1, V/2>(p, lane);
                if constexpr (PAIR) {
#pragma unroll
                    for (int i = 0; i < V/2; i += N) {
                        const int q = q2m_row<PAIR, V, N>(i), t = q%4; // the row without its bit 2
                        float s = 0.0f;
                        if constexpr (type == GGML_TYPE_IQ4_XS) {
                            if (t == 0) {
                                ws = a8[q/8*32];
                            }
                            s = t == 0 ? q2m_field<12, 6, 64>(ws << 12) : t == 1 ? q2m_field< 8, 6, 64>(ws) :
                                t == 2 ? q2m_field<16, 6, 64>(ws)       :          q2m_field<12, 6, 64>(ws >> 12);
                        } else {
                            const int q16 = b*RPB + q;
                            s = q2m_nibble<-1>(w16[q16/16], q16%16/8*4 + t);
                        }
#pragma unroll
                        for (int n = 0; n < N; ++n) {
                            p[i + n] *= s;
                        }
                    }
                }
                q2m_reduce<2, V/4>(p, lane);
                if constexpr (type == GGML_TYPE_Q2_0) {
                    // the four lanes of a group of 64 columns share their scales
                    const uint32_t * dp = (const uint32_t *) ((const uint16_t *) (data + lay.d) + dr + r);
#pragma unroll
                    for (int i = 0; i < V/4; i += 2*N) {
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
                q2m_reduce<4, V/ 8>(p, lane);
                q2m_reduce<8, V/16>(p, lane);
                if constexpr (type != GGML_TYPE_Q2_0) {
                    // the 16 lanes of a super-block share d and dmin
#pragma unroll
                    for (int i = 0; i < V/16; ++i) {
                        const int64_t row = dr + r + (N == 1 ? i : 0);
                        if constexpr (type == GGML_TYPE_Q2_K) {
                            const uint32_t u = data[lay.d + row];
                            p[i] = p[i]*__half2float(__ushort_as_half((unsigned short) (u & 0xFFFF)))
                                 - mins[i]*__half2float(__ushort_as_half((unsigned short) (u >> 16)));
                        } else {
                            // step between two codes: 2 for IQ1, 17/4 for IQ2, 8/2 for IQ3_XXS, 2*2 for IQ3_S
                            p[i] *= __half2float(__ushort_as_half(((const uint16_t *) (data + lay.d))[row]))*(IQ1 ? 2.0f : IQ2 ? 4.25f : IQ3 ? 4.0f : 1.0f);
                        }
                    }
                }
                if constexpr (V == 32) {
                    q2m_reduce<16, 1>(p, lane);
                } else {
                    p[0] += __shfl_xor(p[0], 16); // both lanes write the same sum
                }

                const int v = own + (V == 32 ? lane >> 4 : 0);
                float & s = sums[(warp*rows_per_block + rb + b*RPB + q2m_row<PAIR, V, N>(v))*N + v%N];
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
    const q2m_rows   pr  = q2m_get_rows(type, nrows);
    const auto fp16 = [&](const int64_t i) { return __half2float(__ushort_as_half(((const uint16_t *) (data + lay.d))[i])); };
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < nr*nl; i += (int64_t) gridDim.x*blockDim.x) {
        const int64_t r = r0 + i/nl, c = i%nl;
        const int n8 = r%8*4;
        float * out = dst + i*16;
        if constexpr (q2m_iq1(type)) {
            const float    d  = fp16(c/16*nrows + r)*(float) (2*((data[q2m_at(lay.s, pr.s, r/8, c)] >> n8) & 15) + 1);
            const uint32_t lo = data[q2m_at(0, pr.a, r/2, c)] >> (r%2*16), hi = data[q2m_at(lay.c, pr.c, r/4, c)] >> (r%4*8);
            for (int h = 0; h < 2; ++h) {
                const uint32_t b = hi >> (4*h), e = iq1s_grid_gpu[((lo >> (8*h)) & 255) | ((b & 7) << 8)];
                for (int k = 0; k < 8; ++k) {
                    out[8*h + k] = d*((float) (int) ((e >> (k%4*8 + k/4*4)) & 3) - 1.0f + (b & 8 ? -IQ1S_DELTA : IQ1S_DELTA));
                }
            }
        } else if constexpr (q2m_iq2(type) || q2m_iq3(type) || type == GGML_TYPE_IQ4_XS) {
            float d = fp16(c/16*nrows + r);
            const int64_t owner = (c & ~(int64_t) 1) + r%8/4;
            if constexpr (type == GGML_TYPE_IQ4_XS) {
                d *= (float) ((int) ((data[q2m_at(lay.s, pr.s, r/8, owner)] >> (r%4*8)) & 63) - 32);
                for (int k = 0; k < 16; ++k) {
                    out[k] = d*kvalues_iq4nl[(data[q2m_at(0, pr.a, 2*r + k/8, c)] >> (k%8*4)) & 15];
                }
            } else {
                const uint32_t s = q2m_pair(type) ? data[q2m_at(lay.s, pr.s, r/16, owner)] >> ((r%16/8*4 + r%4)*4) : data[q2m_at(lay.s, pr.s, r/8, c)] >> n8;
                d *= ((float) (s & 15) + 0.5f)*(type == GGML_TYPE_IQ3_S ? 2.0f : type == GGML_TYPE_IQ3_XXS ? 0.5f : 0.25f);
                const uint32_t w  = data[q2m_at(0, pr.a, r, c)];
                const uint32_t hi = type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? data[q2m_at(lay.c, pr.c, r/8, c)] >> n8 : 0;
                for (int h = 0; h < 2; ++h) {
                    uint32_t signs;
                    uint8_t g[8];
                    if constexpr (q2m_iq2(type)) {
                        const uint32_t v = w >> (16*h);
                        const uint64_t e = type == GGML_TYPE_IQ2_XXS ? iq2xxs_grid[v & 255] : type == GGML_TYPE_IQ2_XS ? iq2xs_grid[v & 511] :
                            iq2s_grid[(v & 255) | (((hi >> (2*h)) & 3) << 8)];
                        for (int k = 0; k < 8; ++k) {
                            g[k] = e >> (8*k);
                        }
                        signs = type == GGML_TYPE_IQ2_S ? (v >> 8) & 255 : ksigns_iq2xs[(v >> 9) & 127];
                    } else {
                        for (int j = 0; j < 2; ++j) {
                            const uint32_t v = (w >> (16*h + 8*j)) & 255;
                            const uint32_t e = type == GGML_TYPE_IQ3_XXS ? iq3xxs_grid[v] : iq3s_grid[v | (((hi >> (2*h + j)) & 1) << 8)];
                            for (int k = 0; k < 4; ++k) {
                                g[4*j + k] = e >> (8*k);
                            }
                        }
                        signs = data[q2m_at(lay.b, pr.b, r/2, c)] >> (r%2*2 + h);
                    }
                    for (int k = 0; k < 8; ++k) {
                        out[8*h + k] = (signs >> (q2m_iq3(type) ? 4*k : k)) & 1 ? -d*g[k] : d*g[k];
                    }
                }
            }
        } else {
            float d, sub;
            uint32_t w, w2 = 0;
            if constexpr (type == GGML_TYPE_Q2_0) {
                w   = data[q2m_at(0, pr.a, r, c)];
                d   = fp16(c/4*nrows + r);
                sub = d;
            } else if constexpr (type == GGML_TYPE_Q2_K) {
                w   = data[q2m_at(0, pr.a, r, c)];
                d   = fp16((c/16*nrows + r)*2 + 0)*(float) ((data[q2m_at(lay.s, pr.s, r/8, c)] >> n8) & 15);
                sub = fp16((c/16*nrows + r)*2 + 1)*(float) ((data[q2m_at(lay.m, pr.m, r/8, c)] >> n8) & 15);
            } else {
                const uint32_t * wp = data + q2m_at(0, pr.a, r/2*3, c);
                w  = wp[r%2*32];
                w2 = wp[2*32];
                w2 = ((w2 >> (r%2*15)) & 0x7FFF) | ((w >> 30) << 15) | (((w2 >> (30 + r%2)) & 1) << 17); // codes 10 to 15
                const uint32_t * sp = data + q2m_at(lay.s, pr.s, r/16*3, c);
                const int k = r%16;
                const int s = k < 15 ? (sp[k/5*32] >> (k%5*6)) & 63 : (sp[0] >> 30) | ((sp[32] >> 30) << 2) | ((sp[2*32] >> 30) << 4);
                d   = fp16(c/16*nrows + r)*(float) (s - 32);
                sub = 4.0f*d;
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const uint32_t q = type != GGML_TYPE_Q3_K ? (w >> (2*k)) & 3 : k < 10 ? (w >> (3*k)) & 7 : (w2 >> (3*(k - 10))) & 7;
                out[k] = (float) q*d - sub;
            }
        }
    }
}

#ifndef Q2M_BENCH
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
    const int nw  = std::min(nseg, Q2M_MAX_WARPS);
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
    switch (q2m_type(src0)) {
        case GGML_TYPE_Q2_0:    mul_mat_q2m<GGML_TYPE_Q2_0>   (ctx, src0, src1, dst); break;
        case GGML_TYPE_Q2_K:    mul_mat_q2m<GGML_TYPE_Q2_K>   (ctx, src0, src1, dst); break;
        case GGML_TYPE_Q3_K:    mul_mat_q2m<GGML_TYPE_Q3_K>   (ctx, src0, src1, dst); break;
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   mul_mat_q2m<GGML_TYPE_IQ1_M>  (ctx, src0, src1, dst); break;
        case GGML_TYPE_IQ2_XXS: mul_mat_q2m<GGML_TYPE_IQ2_XXS>(ctx, src0, src1, dst); break;
        case GGML_TYPE_IQ2_XS:  mul_mat_q2m<GGML_TYPE_IQ2_XS> (ctx, src0, src1, dst); break;
        case GGML_TYPE_IQ2_S:   mul_mat_q2m<GGML_TYPE_IQ2_S>  (ctx, src0, src1, dst); break;
        case GGML_TYPE_IQ3_XXS: mul_mat_q2m<GGML_TYPE_IQ3_XXS>(ctx, src0, src1, dst); break;
        case GGML_TYPE_IQ3_S:   mul_mat_q2m<GGML_TYPE_IQ3_S>  (ctx, src0, src1, dst); break;
        case GGML_TYPE_IQ4_XS:  mul_mat_q2m<GGML_TYPE_IQ4_XS> (ctx, src0, src1, dst); break;
        default: GGML_ABORT("fatal error");
    }
}
#endif
