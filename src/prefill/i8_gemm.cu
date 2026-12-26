// src/prefill/i8_gemm.cu - see include/basalt/prefill/i8_gemm.hpp.
// Adapted from NInfer (Apache-2.0), src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh, fp8_a8_mma_common.cuh and
// fp8_schedule.cuh (the row-scaled A8 TMA schedule): one producer warp streams 128-byte-swizzled TMA tiles of the
// activations and the weights through an mbarrier ring, the consumer warps ping-pong their ldmatrix fragments over the
// k32 steps of a stage and accumulate the whole K in registers; the token and row scales are applied once at the end.
// Here on the int8 mma (m16n8k32 s8, int32 accumulators: exact over any K the models have).
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/prefill/i8_rows.cuh"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/i8p.cuh"
#include "basalt/log.hpp"

#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
#include <cmath>
#include <cstdlib>

namespace basalt::prefill::i8 {
namespace {

using v2i32 = int32_t __attribute__((ext_vector_type(2)));
using v4i32 = int32_t __attribute__((ext_vector_type(4)));
using v8i32 = int32_t __attribute__((ext_vector_type(8)));

size_t pad16(size_t n) { return (n + 15) & ~size_t(15); }

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

template <int Kind>
__global__ void i8_quantize_kernel(const void* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                   int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float amax = 0.0f;
    for (int64_t c = tid; c < cols; c += blockDim.x) {
        float v = 0.0f;
        if constexpr (Kind == 0) v = reinterpret_cast<const float*>(x)[r * ld + c];
        else if constexpr (Kind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        amax = fmaxf(amax, fabsf(v));
    }
    amax = warp_max(amax);
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) sm[0] = amax;
    }
    __syncthreads();
    const float sc = row_scale(sm[0]);
    const float inv = row_inv(sm[0]);
    int8_t* cr = codes + r * cols;
    for (int64_t c = tid; c < cols; c += blockDim.x) {
        float v = 0.0f;
        if constexpr (Kind == 0) v = reinterpret_cast<const float*>(x)[r * ld + c];
        else if constexpr (Kind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        cr[c] = code(v, inv);
    }
    if (tid == 0) scales[r] = sc;
}

__device__ __forceinline__ void load_i8_tile_64(
    int8_t (&dst)[64][72], const int8_t* __restrict__ src, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    // 128 threads load 64 rows x 64 bytes = 4096 bytes -> 2 x 16-byte chunks per thread.
    const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int chunk = p * 128 + tid;        // 0..255
        const int lr = chunk >> 2;              // 0..63
        const int lk = (chunk & 3) * 16;        // 0, 16, 32, 48
        const int64_t gr = row_base + lr;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gr < max_rows) {
            if (fast_k) {
                v = *reinterpret_cast<const uint4*>(src + gr * w_cols + k0 + lk);
            } else {
                int8_t* vp = reinterpret_cast<int8_t*>(&v);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int64_t gk = k0 + lk + j;
                    vp[j] = (gk < w_cols) ? src[gr * w_cols + gk] : 0;
                }
            }
        }
        *reinterpret_cast<uint4*>(&dst[lr][lk]) = v;
    }
}

__device__ __forceinline__ void load_i8_tile_16(
    int8_t (&dst)[16][72], const int8_t* __restrict__ src, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    // 128 threads load 16 rows x 64 bytes = 1024 bytes -> 8 bytes per thread (64 threads x 16B).
    const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
    if (tid < 64) {
        const int lr = tid >> 2;                // 0..15
        const int lk = (tid & 3) * 16;          // 0, 16, 32, 48
        const int64_t gr = row_base + lr;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gr < max_rows) {
            if (fast_k) {
                v = *reinterpret_cast<const uint4*>(src + gr * w_cols + k0 + lk);
            } else {
                int8_t* vp = reinterpret_cast<int8_t*>(&v);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int64_t gk = k0 + lk + j;
                    vp[j] = (gk < w_cols) ? src[gr * w_cols + gk] : 0;
                }
            }
        }
        *reinterpret_cast<uint4*>(&dst[lr][lk]) = v;
    }
}

__device__ __forceinline__ void load_planes_tile_64(
    int8_t (&dst)[64][72], const uint8_t* __restrict__ wb, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    // 128 threads decode 64 rows x 2 blocks (32 bytes each) = 64x64 bytes in parallel.
    const int lr = tid >> 1;                    // 0..63
    const int hb = tid & 1;                     // 0..1
    const int64_t gr = row_base + lr;
    const int64_t gk = k0 + hb * 32;
    uint32_t* out32 = reinterpret_cast<uint32_t*>(&dst[lr][hb * 32]);
    if (gr < max_rows && gk < w_cols) {
        const int b = (int)(gk >> 5);
        const uint8_t* rowp = wb + gr * basalt::kernels::i8p::kRowBytes;
        basalt::kernels::i8p::Block blk;
        blk.hi4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::hi4_at(b));
        blk.lo4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::lo4_at(b));
        uint32_t q[8];
        basalt::kernels::i8p::codes(blk, q);
#pragma unroll
        for (int i = 0; i < 8; ++i) out32[i] = q[i];
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) out32[i] = 0;
    }
}

__device__ __forceinline__ void store_epilogue(
    void* __restrict__ dst, int64_t ld_dst, int epi, int64_t t, int64_t r, float v) {
    const int64_t idx = t * ld_dst + r;
    if (epi == (int) Epilogue::Store) reinterpret_cast<float*>(dst)[idx] = v;
    else if (epi == (int) Epilogue::Add) reinterpret_cast<float*>(dst)[idx] += v;
    else reinterpret_cast<uint16_t*>(dst)[idx] = basalt::kernels::bf16_from_f32(v);
}

// Native gfx1201 Wave32 INT8 WMMA v2 GEMM: BM=64, BN=64, BK=64, 4 warps (2x2), each warp computes 32x32.
template <bool Planes>
__global__ __launch_bounds__(128) void i8_gemm_wmma_64x64_kernel(
    const void* __restrict__ w_raw, const float* __restrict__ w_scales, int64_t w_rows, int64_t w_cols,
    const int8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t tokens,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;      // 0..1 (32 rows of M per warp)
    const int wn = warp & 1;       // 0..1 (32 cols of N per warp)

    const int64_t m0 = (int64_t) blockIdx.y * 64;
    const int64_t n0 = (int64_t) blockIdx.x * 64;

    alignas(16) __shared__ int8_t sa[64][72];
    alignas(16) __shared__ int8_t sw[64][72];

    v8i32 acc[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };

    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        load_i8_tile_64(sa, a, m0, tokens, k0, w_cols, tid);
        if constexpr (!Planes) {
            load_i8_tile_64(sw, static_cast<const int8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        } else {
            load_planes_tile_64(sw, static_cast<const uint8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
            const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);

            acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, acc[0][1], false);
            acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, acc[1][0], false);
            acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, acc[1][1], false);
        }
        __syncthreads();
    }

    // D layout: col = lane & 15, row = (lane >> 4) * 8 + i
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
        const int64_t r = n0 + wn * 32 + nj * 16 + d_col;
        if (r >= w_rows) continue;
        const float ws = w_scales[r];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (t < tokens) {
                    const float v = (float) acc[mi][nj][i] * a_scales[t] * ws;
                    store_epilogue(dst, ld_dst, epi, t, r, v);
                }
            }
        }
    }
#elif defined(BASALT_HIP_GFX103)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int tm = lane >> 2;
    const int tn = lane & 3;

    const int m_base = wm * 32 + tm * 4;
    const int n_base0 = wn * 32 + tn * 4;
    const int n_base1 = n_base0 + 16;

    const int64_t m0 = (int64_t) blockIdx.y * 64;
    const int64_t n0 = (int64_t) blockIdx.x * 64;

    constexpr int kLdsStride = 68;
    alignas(16) __shared__ int32_t sa[16][kLdsStride];
    alignas(16) __shared__ int32_t sw[16][kLdsStride];

    int32_t acc[4][8] = {};

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int chunk = p * 128 + tid;
            const int lr = chunk >> 2;
            const int lk_b = (chunk & 3) * 16;
            const int lk = (chunk & 3) * 4;
            const int64_t gr = m0 + lr;
            uint4 va = make_uint4(0, 0, 0, 0);
            if (gr < tokens) {
                if (fast_k) {
                    va = *reinterpret_cast<const uint4*>(a + gr * w_cols + k0 + lk_b);
                } else {
                    int8_t* vp = reinterpret_cast<int8_t*>(&va);
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int64_t gk = k0 + lk_b + j;
                        vp[j] = (gk < w_cols) ? a[gr * w_cols + gk] : 0;
                    }
                }
            }
            sa[lk + 0][lr] = static_cast<int32_t>(va.x);
            sa[lk + 1][lr] = static_cast<int32_t>(va.y);
            sa[lk + 2][lr] = static_cast<int32_t>(va.z);
            sa[lk + 3][lr] = static_cast<int32_t>(va.w);

            if constexpr (!Planes) {
                const int64_t gw = n0 + lr;
                const int8_t* w_i8 = static_cast<const int8_t*>(w_raw);
                uint4 vw = make_uint4(0, 0, 0, 0);
                if (gw < w_rows) {
                    if (fast_k) {
                        vw = *reinterpret_cast<const uint4*>(w_i8 + gw * w_cols + k0 + lk_b);
                    } else {
                        int8_t* vp = reinterpret_cast<int8_t*>(&vw);
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int64_t gk = k0 + lk_b + j;
                            vp[j] = (gk < w_cols) ? w_i8[gw * w_cols + gk] : 0;
                        }
                    }
                }
                sw[lk + 0][lr] = static_cast<int32_t>(vw.x);
                sw[lk + 1][lr] = static_cast<int32_t>(vw.y);
                sw[lk + 2][lr] = static_cast<int32_t>(vw.z);
                sw[lk + 3][lr] = static_cast<int32_t>(vw.w);
            }
        }
        if constexpr (Planes) {
            const int lr = tid >> 1;
            const int hb = tid & 1;
            const int64_t gr = n0 + lr;
            const int64_t gk = k0 + hb * 32;
            if (gr < w_rows && gk < w_cols) {
                const int b = (int)(gk >> 5);
                const uint8_t* rowp = static_cast<const uint8_t*>(w_raw) + gr * basalt::kernels::i8p::kRowBytes;
                basalt::kernels::i8p::Block blk;
                blk.hi4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::hi4_at(b));
                blk.lo4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::lo4_at(b));
                uint32_t q[8];
                basalt::kernels::i8p::codes(blk, q);
#pragma unroll
                for (int i = 0; i < 8; ++i) sw[hb * 8 + i][lr] = static_cast<int32_t>(q[i]);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sw[hb * 8 + i][lr] = 0;
            }
        }
        __syncthreads();

#pragma unroll 4
        for (int kp = 0; kp < 16; ++kp) {
            const int4 a_u = *reinterpret_cast<const int4*>(&sa[kp][m_base]);
            const int4 b_u0 = *reinterpret_cast<const int4*>(&sw[kp][n_base0]);
            const int4 b_u1 = *reinterpret_cast<const int4*>(&sw[kp][n_base1]);
            const int32_t va[4] = {a_u.x, a_u.y, a_u.z, a_u.w};
            const int32_t vb[8] = {b_u0.x, b_u0.y, b_u0.z, b_u0.w, b_u1.x, b_u1.y, b_u1.z, b_u1.w};
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                for (int nj = 0; nj < 8; ++nj) {
                    acc[mi][nj] = __builtin_amdgcn_sdot4(va[mi], vb[nj], acc[mi][nj], false);
                }
            }
        }
        __syncthreads();
    }

    float ws_arr[8];
#pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
        const int64_t r = n0 + (nj < 4 ? (n_base0 + nj) : (n_base1 + nj - 4));
        ws_arr[nj] = (r < w_rows) ? w_scales[r] : 0.0f;
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int64_t t = m0 + m_base + mi;
        if (t >= tokens) continue;
        const float as = a_scales[t];
#pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            const int64_t r = n0 + (nj < 4 ? (n_base0 + nj) : (n_base1 + nj - 4));
            if (r < w_rows) {
                const float v = (float) acc[mi][nj] * as * ws_arr[nj];
                store_epilogue(dst, ld_dst, epi, t, r, v);
            }
        }
    }
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;

    const int64_t m0 = (int64_t) blockIdx.y * 64;
    const int64_t n0 = (int64_t) blockIdx.x * 64;

    alignas(16) __shared__ int8_t sa[64][72];
    alignas(16) __shared__ int8_t sw[64][72];

    v8i32 acc[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };

    const int l_row = lane & 15;
    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        load_i8_tile_64(sa, a, m0, tokens, k0, w_cols, tid);
        if constexpr (!Planes) {
            load_i8_tile_64(sw, static_cast<const int8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        } else {
            load_planes_tile_64(sw, static_cast<const uint8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 0  + l_row][ks]);
            const v4i32 a1 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 16 + l_row][ks]);
            const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[wn * 32 + 0  + l_row][ks]);
            const v4i32 b1 = *reinterpret_cast<const v4i32*>(&sw[wn * 32 + 16 + l_row][ks]);

            acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, acc[0][1], false);
            acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, acc[1][0], false);
            acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, acc[1][1], false);
        }
        __syncthreads();
    }

    const int d_col = lane & 15;
    const int d_half = lane >> 4;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
        const int64_t r = n0 + wn * 32 + nj * 16 + d_col;
        if (r >= w_rows) continue;
        const float ws = w_scales[r];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = m0 + wm * 32 + mi * 16 + d_half + 2 * i;
                if (t < tokens) {
                    const float v = (float) acc[mi][nj][i] * a_scales[t] * ws;
                    store_epilogue(dst, ld_dst, epi, t, r, v);
                }
            }
        }
    }
#endif
}

__device__ __forceinline__ void prefetch_i8_tile_128(
    uint4& v0, uint4& v1, const int8_t* __restrict__ src, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    // 256 threads load 128 rows x 64 bytes = 8192 bytes -> 2 x 16-byte chunks per thread.
    const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
    auto load_one = [&](int p) -> uint4 {
        const int chunk = p * 256 + tid;        // 0..511
        const int lr = chunk >> 2;              // 0..127
        const int lk = (chunk & 3) * 16;        // 0, 16, 32, 48
        const int64_t gr = row_base + lr;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gr < max_rows) {
            if (fast_k) {
                v = *reinterpret_cast<const uint4*>(src + gr * w_cols + k0 + lk);
            } else {
                int8_t* vp = reinterpret_cast<int8_t*>(&v);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int64_t gk = k0 + lk + j;
                    vp[j] = (gk < w_cols) ? src[gr * w_cols + gk] : 0;
                }
            }
        }
        return v;
    };
    v0 = load_one(0);
    v1 = load_one(1);
}

#if defined(BASALT_HIP_GFX11)
__device__ __forceinline__ int swz16_gfx11(int row, int col16) {
    return (col16 ^ ((row >> 1) & 3)) << 4;
}

__device__ __forceinline__ void lds_barrier_gfx11() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ void prefetch_i8_tile_128_fast(
    uint4& v0, uint4& v1, const int8_t* __restrict__ src, int64_t row_base,
    int64_t k0, int64_t w_cols, int tid) {
    const int c0 = tid;
    const int c1 = 256 + tid;
    v0 = *reinterpret_cast<const uint4*>(src + (row_base + (c0 >> 2)) * w_cols + k0 + ((c0 & 3) << 4));
    v1 = *reinterpret_cast<const uint4*>(src + (row_base + (c1 >> 2)) * w_cols + k0 + ((c1 & 3) << 4));
}

__device__ __forceinline__ void store_i8_tile_128_swz(int8_t (&dst)[128][64], uint4 v0, uint4 v1, int tid) {
    const int c0 = tid;
    const int c1 = 256 + tid;
    const int r0 = c0 >> 2, r1 = c1 >> 2;
    *reinterpret_cast<uint4*>(&dst[r0][swz16_gfx11(r0, c0 & 3)]) = v0;
    *reinterpret_cast<uint4*>(&dst[r1][swz16_gfx11(r1, c1 & 3)]) = v1;
}

__device__ __forceinline__ void load_planes_tile_128_swz(
    int8_t (&dst)[128][64], const uint8_t* __restrict__ wb, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    const int lr = tid >> 1;
    const int hb = tid & 1;
    const int64_t gr = row_base + lr;
    const int64_t gk = k0 + hb * 32;
    uint4* out0 = reinterpret_cast<uint4*>(&dst[lr][swz16_gfx11(lr, hb * 2)]);
    uint4* out1 = reinterpret_cast<uint4*>(&dst[lr][swz16_gfx11(lr, hb * 2 + 1)]);
    if (gr < max_rows && gk < w_cols) {
        const int b = (int)(gk >> 5);
        const uint8_t* rowp = wb + gr * basalt::kernels::i8p::kRowBytes;
        basalt::kernels::i8p::Block blk;
        blk.hi4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::hi4_at(b));
        blk.lo4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::lo4_at(b));
        uint32_t q[8];
        basalt::kernels::i8p::codes(blk, q);
        *out0 = make_uint4(q[0], q[1], q[2], q[3]);
        *out1 = make_uint4(q[4], q[5], q[6], q[7]);
    } else {
        *out0 = make_uint4(0, 0, 0, 0);
        *out1 = make_uint4(0, 0, 0, 0);
    }
}
#endif

template <int Stride>
__device__ __forceinline__ void store_i8_tile_128(int8_t (&dst)[128][Stride], uint4 v0, uint4 v1, int tid) {
    const int c0 = tid;
    const int c1 = 256 + tid;
    *reinterpret_cast<uint4*>(&dst[c0 >> 2][(c0 & 3) * 16]) = v0;
    *reinterpret_cast<uint4*>(&dst[c1 >> 2][(c1 & 3) * 16]) = v1;
}

template <int Stride>
__device__ __forceinline__ void load_planes_tile_128(
    int8_t (&dst)[128][Stride], const uint8_t* __restrict__ wb, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    // 256 threads decode 128 rows x 2 blocks (32 bytes each) = 128x64 bytes in parallel.
    const int lr = tid >> 1;                    // 0..127
    const int hb = tid & 1;                     // 0..1
    const int64_t gr = row_base + lr;
    const int64_t gk = k0 + hb * 32;
    uint32_t* out32 = reinterpret_cast<uint32_t*>(&dst[lr][hb * 32]);
    if (gr < max_rows && gk < w_cols) {
        const int b = (int)(gk >> 5);
        const uint8_t* rowp = wb + gr * basalt::kernels::i8p::kRowBytes;
        basalt::kernels::i8p::Block blk;
        blk.hi4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::hi4_at(b));
        blk.lo4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::lo4_at(b));
        uint32_t q[8];
        basalt::kernels::i8p::codes(blk, q);
#pragma unroll
        for (int i = 0; i < 8; ++i) out32[i] = q[i];
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) out32[i] = 0;
    }
}

// High-throughput RDNA4/RDNA3 Wave32 INT8 WMMA GEMM: BM=128, BN=128, BK=64, 8 warps (4x2), each warp computes 32x64 (2x4 WMMA).
// Register-prefetches the next K tile while computing the current tile in 18 KiB LDS.
template <bool Planes>
__global__ __launch_bounds__(256) void i8_gemm_wmma_128x128_kernel(
    const void* __restrict__ w_raw, const float* __restrict__ w_scales, int64_t w_rows, int64_t w_cols,
    const int8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t tokens,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;      // 0..3 (32 rows of M per warp)
    const int wn = warp & 1;       // 0..1 (64 cols of N per warp)

    constexpr int kGrpM = 8;
    const int n_grid = (int) gridDim.x;
    const int m_grid = (int) gridDim.y;
    const int lin = (int) blockIdx.y * n_grid + (int) blockIdx.x;
    const int grp_sz = kGrpM * n_grid;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int m_in_grp = min(m_grid - first_m, kGrpM);
    const int in_grp = lin % grp_sz;
    const int64_t m0 = (int64_t) (first_m + (in_grp % m_in_grp)) * 128;
    const int64_t n0 = (int64_t) (in_grp / m_in_grp) * 128;

#if defined(BASALT_HIP_GFX103)
    const int wm_g10 = warp >> 2;
    const int wn_g10 = warp & 3;
    const int tm_g10 = lane >> 2;
    const int tn_g10 = lane & 3;
    const int m_base0 = wm_g10 * 64 + tm_g10 * 4;
    const int m_base1 = m_base0 + 32;
    const int n_base0 = wn_g10 * 32 + tn_g10 * 4;
    const int n_base1 = n_base0 + 16;

    constexpr int kLdsStride = 132;
    alignas(16) __shared__ int32_t sa[16][kLdsStride];
    alignas(16) __shared__ int32_t sw[16][kLdsStride];

    int32_t acc[8][8] = {};

    const int c0 = tid;
    const int c1 = 256 + tid;
    const int lr0 = c0 >> 2, lk0 = (c0 & 3) * 4;
    const int lr1 = c1 >> 2, lk1 = (c1 & 3) * 4;

    uint4 pa0, pa1, pw0, pw1;
    prefetch_i8_tile_128(pa0, pa1, a, m0, tokens, 0, w_cols, tid);
    if constexpr (!Planes) {
        prefetch_i8_tile_128(pw0, pw1, static_cast<const int8_t*>(w_raw), n0, w_rows, 0, w_cols, tid);
    }

#pragma unroll 1
    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        sa[lk0 + 0][lr0] = static_cast<int32_t>(pa0.x);
        sa[lk0 + 1][lr0] = static_cast<int32_t>(pa0.y);
        sa[lk0 + 2][lr0] = static_cast<int32_t>(pa0.z);
        sa[lk0 + 3][lr0] = static_cast<int32_t>(pa0.w);
        sa[lk1 + 0][lr1] = static_cast<int32_t>(pa1.x);
        sa[lk1 + 1][lr1] = static_cast<int32_t>(pa1.y);
        sa[lk1 + 2][lr1] = static_cast<int32_t>(pa1.z);
        sa[lk1 + 3][lr1] = static_cast<int32_t>(pa1.w);
        if constexpr (!Planes) {
            sw[lk0 + 0][lr0] = static_cast<int32_t>(pw0.x);
            sw[lk0 + 1][lr0] = static_cast<int32_t>(pw0.y);
            sw[lk0 + 2][lr0] = static_cast<int32_t>(pw0.z);
            sw[lk0 + 3][lr0] = static_cast<int32_t>(pw0.w);
            sw[lk1 + 0][lr1] = static_cast<int32_t>(pw1.x);
            sw[lk1 + 1][lr1] = static_cast<int32_t>(pw1.y);
            sw[lk1 + 2][lr1] = static_cast<int32_t>(pw1.z);
            sw[lk1 + 3][lr1] = static_cast<int32_t>(pw1.w);
        } else {
            const int lr = tid >> 1;
            const int hb = tid & 1;
            const int64_t gr = n0 + lr;
            const int64_t gk = k0 + hb * 32;
            if (gr < w_rows && gk < w_cols) {
                const int b = (int)(gk >> 5);
                const uint8_t* rowp = static_cast<const uint8_t*>(w_raw) + gr * basalt::kernels::i8p::kRowBytes;
                basalt::kernels::i8p::Block blk;
                blk.hi4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::hi4_at(b));
                blk.lo4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::lo4_at(b));
                uint32_t q[8];
                basalt::kernels::i8p::codes(blk, q);
#pragma unroll
                for (int i = 0; i < 8; ++i) sw[hb * 8 + i][lr] = static_cast<int32_t>(q[i]);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sw[hb * 8 + i][lr] = 0;
            }
        }
        __syncthreads();

        const int64_t knext = k0 + 64;
        if (knext < w_cols) {
            prefetch_i8_tile_128(pa0, pa1, a, m0, tokens, knext, w_cols, tid);
            if constexpr (!Planes) {
                prefetch_i8_tile_128(pw0, pw1, static_cast<const int8_t*>(w_raw), n0, w_rows, knext, w_cols, tid);
            }
        }

#pragma unroll 4
        for (int kp = 0; kp < 16; ++kp) {
            const int4 a_u0 = *reinterpret_cast<const int4*>(&sa[kp][m_base0]);
            const int4 a_u1 = *reinterpret_cast<const int4*>(&sa[kp][m_base1]);
            const int4 b_u0 = *reinterpret_cast<const int4*>(&sw[kp][n_base0]);
            const int4 b_u1 = *reinterpret_cast<const int4*>(&sw[kp][n_base1]);
            const int32_t va[8] = {a_u0.x, a_u0.y, a_u0.z, a_u0.w, a_u1.x, a_u1.y, a_u1.z, a_u1.w};
            const int32_t vb[8] = {b_u0.x, b_u0.y, b_u0.z, b_u0.w, b_u1.x, b_u1.y, b_u1.z, b_u1.w};
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
#pragma unroll
                for (int nj = 0; nj < 8; ++nj) {
                    acc[mi][nj] = __builtin_amdgcn_sdot4(va[mi], vb[nj], acc[mi][nj], false);
                }
            }
        }
        __syncthreads();
    }

    float ws_arr[8];
#pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
        const int64_t r = n0 + (nj < 4 ? (n_base0 + nj) : (n_base1 + nj - 4));
        ws_arr[nj] = (r < w_rows) ? w_scales[r] : 0.0f;
    }
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        const int64_t t = m0 + (mi < 4 ? (m_base0 + mi) : (m_base1 + mi - 4));
        if (t >= tokens) continue;
        const float as = a_scales[t];
#pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            const int64_t r = n0 + (nj < 4 ? (n_base0 + nj) : (n_base1 + nj - 4));
            if (r < w_rows) {
                const float v = (float) acc[mi][nj] * as * ws_arr[nj];
                store_epilogue(dst, ld_dst, epi, t, r, v);
            }
        }
    }
#else
#if defined(BASALT_HIP_GFX11)
    // XOR-swizzled 16 KiB LDS (zero bank conflicts on ds_store_b128 and ds_read_b128, up to 4 WG/CU).
    constexpr int kLdsStride = 64;
#elif defined(BASALT_HIP_GFX103)
    constexpr int kLdsStride = 80;
#else
    constexpr int kLdsStride = 72;
#endif
    alignas(16) __shared__ int8_t sa[128][kLdsStride];
    alignas(16) __shared__ int8_t sw[128][kLdsStride];

    v8i32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int l_row = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int l_hk = (lane >> 4) * 8;
#endif

    uint4 pa0, pa1, pw0, pw1;
#if defined(BASALT_HIP_GFX11)
    const bool full_m = (m0 + 128 <= tokens) && ((w_cols & 63) == 0);
    const bool full_n = (n0 + 128 <= w_rows) && ((w_cols & 63) == 0);
    if (full_m) {
        prefetch_i8_tile_128_fast(pa0, pa1, a, m0, 0, w_cols, tid);
    } else {
        prefetch_i8_tile_128(pa0, pa1, a, m0, tokens, 0, w_cols, tid);
    }
    if constexpr (!Planes) {
        if (full_n) {
            prefetch_i8_tile_128_fast(pw0, pw1, static_cast<const int8_t*>(w_raw), n0, 0, w_cols, tid);
        } else {
            prefetch_i8_tile_128(pw0, pw1, static_cast<const int8_t*>(w_raw), n0, w_rows, 0, w_cols, tid);
        }
    }
#else
    prefetch_i8_tile_128(pa0, pa1, a, m0, tokens, 0, w_cols, tid);
    if constexpr (!Planes) {
        prefetch_i8_tile_128(pw0, pw1, static_cast<const int8_t*>(w_raw), n0, w_rows, 0, w_cols, tid);
    }
#endif

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
#if defined(BASALT_HIP_GFX11)
        store_i8_tile_128_swz(sa, pa0, pa1, tid);
        if constexpr (!Planes) {
            store_i8_tile_128_swz(sw, pw0, pw1, tid);
        } else {
            load_planes_tile_128_swz(sw, static_cast<const uint8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        }
        lds_barrier_gfx11();

        const int64_t knext = k0 + 64;
        if (knext < w_cols) {
            if (full_m) {
                prefetch_i8_tile_128_fast(pa0, pa1, a, m0, knext, w_cols, tid);
            } else {
                prefetch_i8_tile_128(pa0, pa1, a, m0, tokens, knext, w_cols, tid);
            }
            if constexpr (!Planes) {
                if (full_n) {
                    prefetch_i8_tile_128_fast(pw0, pw1, static_cast<const int8_t*>(w_raw), n0, knext, w_cols, tid);
                } else {
                    prefetch_i8_tile_128(pw0, pw1, static_cast<const int8_t*>(w_raw), n0, w_rows, knext, w_cols, tid);
                }
            }
        }

        const int ra0 = wm * 32 + 0  + l_row;
        const int ra1 = wm * 32 + 16 + l_row;
        const int rb0 = wn * 64 + 0  + l_row;
        const int rb1 = wn * 64 + 16 + l_row;
        const int rb2 = wn * 64 + 32 + l_row;
        const int rb3 = wn * 64 + 48 + l_row;

#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int off_a = swz16_gfx11(l_row, kc);
            const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[ra0][off_a]);
            const v4i32 a1 = *reinterpret_cast<const v4i32*>(&sa[ra1][off_a]);
            const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[rb0][off_a]);
            const v4i32 b1 = *reinterpret_cast<const v4i32*>(&sw[rb1][off_a]);
            const v4i32 b2 = *reinterpret_cast<const v4i32*>(&sw[rb2][off_a]);
            const v4i32 b3 = *reinterpret_cast<const v4i32*>(&sw[rb3][off_a]);

            __builtin_amdgcn_s_setprio(1);
            acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, acc[0][1], false);
            acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b2, acc[0][2], false);
            acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b3, acc[0][3], false);
            acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, acc[1][0], false);
            acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, acc[1][1], false);
            acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b2, acc[1][2], false);
            acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b3, acc[1][3], false);
            __builtin_amdgcn_s_setprio(0);
        }
        lds_barrier_gfx11();
#else
        store_i8_tile_128(sa, pa0, pa1, tid);
        if constexpr (!Planes) {
            store_i8_tile_128(sw, pw0, pw1, tid);
        } else {
            load_planes_tile_128(sw, static_cast<const uint8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        }
        __syncthreads();

        const int64_t knext = k0 + 64;
        if (knext < w_cols) {
            prefetch_i8_tile_128(pa0, pa1, a, m0, tokens, knext, w_cols, tid);
            if constexpr (!Planes) {
                prefetch_i8_tile_128(pw0, pw1, static_cast<const int8_t*>(w_raw), n0, w_rows, knext, w_cols, tid);
            }
        }

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
            const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 0  + l_row][ks + l_hk]);
            const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 16 + l_row][ks + l_hk]);
            const v2i32 b2 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 32 + l_row][ks + l_hk]);
            const v2i32 b3 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 48 + l_row][ks + l_hk]);

            __builtin_amdgcn_s_setprio(1);
            acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, acc[0][1], false);
            acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b2, acc[0][2], false);
            acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b3, acc[0][3], false);
            acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, acc[1][0], false);
            acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, acc[1][1], false);
            acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b2, acc[1][2], false);
            acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b3, acc[1][3], false);
            __builtin_amdgcn_s_setprio(0);
#else
            const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 0  + l_row][ks]);
            const v4i32 a1 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 16 + l_row][ks]);
            const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 0  + l_row][ks]);
            const v4i32 b1 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 16 + l_row][ks]);
            const v4i32 b2 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 32 + l_row][ks]);
            const v4i32 b3 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 48 + l_row][ks]);

            acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, acc[0][1], false);
            acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b2, acc[0][2], false);
            acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b3, acc[0][3], false);
            acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, acc[1][0], false);
            acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, acc[1][1], false);
            acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b2, acc[1][2], false);
            acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b3, acc[1][3], false);
#endif
        }
        __syncthreads();
#endif
    }

    const int d_col = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int d_r0 = (lane >> 4) * 8;
    float ws_arr[4];
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
        ws_arr[nj] = (r < w_rows) ? w_scales[r] : 0.0f;
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = m0 + wm * 32 + mi * 16 + d_r0 + i;
            if (t >= tokens) continue;
            const float as = a_scales[t];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
                if (r < w_rows) {
                    const float v = (float) acc[mi][nj][i] * as * ws_arr[nj];
                    store_epilogue(dst, ld_dst, epi, t, r, v);
                }
            }
        }
    }
#elif defined(BASALT_HIP_GFX11)
    const int d_half = lane >> 4;
    float ws_arr[4];
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
        ws_arr[nj] = (r < w_rows) ? w_scales[r] : 0.0f;
    }
    float* const ws = reinterpret_cast<float*>(sa) + warp * 256;
    const bool aligned4 = ((ld_dst & 3) == 0) &&
        ((epi == (int) Epilogue::StoreBF16) ? (((uintptr_t) dst & 7) == 0) : (((uintptr_t) dst & 15) == 0));
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int base_t = wm * 32 + mi * 16;
        float as_arr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = m0 + base_t + d_half + 2 * i;
            as_arr[i] = (t < tokens) ? a_scales[t] : 0.0f;
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int base_n = wn * 64 + nj * 16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ws[(d_half + 2 * i) * 16 + d_col] = (float) acc[mi][nj][i] * as_arr[i] * ws_arr[nj];
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (m0 + base_t + 16 <= tokens && n0 + base_n + 16 <= w_rows && aligned4) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int idx = lane + k * 32;
                    const int r = idx >> 2, c4 = (idx & 3) * 4;
                    const float4 v = *reinterpret_cast<const float4*>(ws + r * 16 + c4);
                    const int64_t out_idx = (m0 + base_t + r) * ld_dst + n0 + base_n + c4;
                    if (epi == (int) Epilogue::Store) {
                        *reinterpret_cast<float4*>(static_cast<float*>(dst) + out_idx) = v;
                    } else if (epi == (int) Epilogue::Add) {
                        float4* const p = reinterpret_cast<float4*>(static_cast<float*>(dst) + out_idx);
                        float4 cur = *p;
                        cur.x += v.x; cur.y += v.y; cur.z += v.z; cur.w += v.w;
                        *p = cur;
                    } else {
                        const uint32_t b0 = (uint32_t) basalt::kernels::bf16_from_f32(v.x) |
                                            ((uint32_t) basalt::kernels::bf16_from_f32(v.y) << 16);
                        const uint32_t b1 = (uint32_t) basalt::kernels::bf16_from_f32(v.z) |
                                            ((uint32_t) basalt::kernels::bf16_from_f32(v.w) << 16);
                        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(dst) + out_idx) = make_uint2(b0, b1);
                    }
                }
            } else {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int idx = lane + k * 32;
                    const int r = idx >> 2, c4 = (idx & 3) * 4;
                    const int64_t t = m0 + base_t + r;
                    if (t < tokens) {
                        const float4 v = *reinterpret_cast<const float4*>(ws + r * 16 + c4);
                        const int64_t n = n0 + base_n + c4;
                        if (n + 0 < w_rows) store_epilogue(dst, ld_dst, epi, t, n + 0, v.x);
                        if (n + 1 < w_rows) store_epilogue(dst, ld_dst, epi, t, n + 1, v.y);
                        if (n + 2 < w_rows) store_epilogue(dst, ld_dst, epi, t, n + 2, v.z);
                        if (n + 3 < w_rows) store_epilogue(dst, ld_dst, epi, t, n + 3, v.w);
                    }
                }
            }
        }
    }
#else
    const int d_half = lane >> 4;
    float ws_arr[4];
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
        ws_arr[nj] = (r < w_rows) ? w_scales[r] : 0.0f;
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = m0 + wm * 32 + mi * 16 + d_half + 2 * i;
            if (t >= tokens) continue;
            const float as = a_scales[t];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
                if (r < w_rows) {
                    const float v = (float) acc[mi][nj][i] * as * ws_arr[nj];
                    store_epilogue(dst, ld_dst, epi, t, r, v);
                }
            }
        }
    }
#endif
#endif
#endif
}

// Native gfx1201 Wave32 INT8 WMMA v3 GEMM (non-planes):
// - 16-byte XOR-swizzled [128][64] LDS (16 KiB -> 4 WG/WGP, 0 bank conflicts on ds_load_b128)
// - Pipelined ds_load_b128 (fetches 2 K-substeps per instruction) overlapped with WMMA & global prefetch
// - LDS-only barrier (s_wait_dscnt 0 + s_barrier)
__global__ __launch_bounds__(256, 4) void i8_gemm_wmma_128x128_gfx12_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ w_scales, int64_t w_rows, int64_t w_cols,
    const int8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t tokens,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int kGroupN = 8;
    const int num_m = (int)((tokens + 127) >> 7);
    const int num_n = (int)((w_rows + 127) >> 7);
    const int pid = (int) blockIdx.x;
    const int tiles_per_group = kGroupN * num_m;
    const int grp = pid / tiles_per_group;
    const int first_n = grp * kGroupN;
    const int grp_n = min(num_n - first_n, kGroupN);
    const int in_grp = pid - grp * tiles_per_group;
    const int bn = first_n + (in_grp % grp_n);
    const int bm = in_grp / grp_n;

    const int64_t m0 = (int64_t) bm * 128;
    const int64_t n0 = (int64_t) bn * 128;

    alignas(16) __shared__ int8_t sa[128][64];
    alignas(16) __shared__ int8_t sw[128][64];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;      // 0..3 -> 32 M rows per warp
    const int wn = warp & 1;       // 0..1 -> 64 N rows per warp
    const int l_row = lane & 15;
    const int lh2 = (lane >> 4) * 2;  // 0 or 2

    const int load_r0 = tid >> 2;  // 0..63
    const int col16   = tid & 3;   // 0..3 -> ks = 0..3
    const int load_c  = col16 * 16;
    const int st_swz  = (load_r0 >> 1) & 3;
    const int sub8    = (col16 & 1) << 3;
    const int st_off0 = (((col16 >> 1) ^ st_swz) << 4) + sub8;
    const int st_off1 = (((2 + (col16 >> 1)) ^ st_swz) << 4) + sub8;

    const int64_t ga0 = m0 + load_r0;
    const int64_t ga1 = ga0 + 64;
    const int64_t gw0 = n0 + load_r0;
    const int64_t gw1 = gw0 + 64;
    const bool a0_ok = (ga0 < tokens);
    const bool a1_ok = (ga1 < tokens);
    const bool w0_ok = (gw0 < w_rows);
    const bool w1_ok = (gw1 < w_rows);

    const int8_t* pa0 = a + ga0 * w_cols + load_c;
    const int8_t* pa1 = a + ga1 * w_cols + load_c;
    const int8_t* pw0 = w + gw0 * w_cols + load_c;
    const int8_t* pw1 = w + gw1 * w_cols + load_c;

    const int a_r0 = wm * 32 + l_row;
    const int b_r0 = wn * 64 + l_row;
    const int a_swz = (a_r0 >> 1) & 3;
    const int b_swz = (b_r0 >> 1) & 3;
    const int a_off01 = ((lh2 + 0) ^ a_swz) << 4;
    const int a_off23 = ((lh2 + 1) ^ a_swz) << 4;
    const int b_off01 = ((lh2 + 0) ^ b_swz) << 4;
    const int b_off23 = ((lh2 + 1) ^ b_swz) << 4;

    v8i32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto lds_sync = []() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };

    auto store_lds = [&](uint4 va0, uint4 va1, uint4 vw0, uint4 vw1) {
        *reinterpret_cast<uint2*>(&sa[load_r0     ][st_off0]) = make_uint2(va0.x, va0.y);
        *reinterpret_cast<uint2*>(&sa[load_r0     ][st_off1]) = make_uint2(va0.z, va0.w);
        *reinterpret_cast<uint2*>(&sa[load_r0 + 64][st_off0]) = make_uint2(va1.x, va1.y);
        *reinterpret_cast<uint2*>(&sa[load_r0 + 64][st_off1]) = make_uint2(va1.z, va1.w);
        *reinterpret_cast<uint2*>(&sw[load_r0     ][st_off0]) = make_uint2(vw0.x, vw0.y);
        *reinterpret_cast<uint2*>(&sw[load_r0     ][st_off1]) = make_uint2(vw0.z, vw0.w);
        *reinterpret_cast<uint2*>(&sw[load_r0 + 64][st_off0]) = make_uint2(vw1.x, vw1.y);
        *reinterpret_cast<uint2*>(&sw[load_r0 + 64][st_off1]) = make_uint2(vw1.z, vw1.w);
    };

    auto wmma_step = [&](v2i32 a0, v2i32 a1, v2i32 b0, v2i32 b1, v2i32 b2, v2i32 b3) {
        acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc[0][0], false);
        acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, acc[0][1], false);
        acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b2, acc[0][2], false);
        acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b3, acc[0][3], false);
        acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, acc[1][0], false);
        acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, acc[1][1], false);
        acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b2, acc[1][2], false);
        acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b3, acc[1][3], false);
    };

    auto compute_tile = [&]() {
        const v4i32 A0_01 = *reinterpret_cast<const v4i32*>(&sa[a_r0     ][a_off01]);
        const v4i32 A1_01 = *reinterpret_cast<const v4i32*>(&sa[a_r0 + 16][a_off01]);
        const v4i32 B0_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0     ][b_off01]);
        const v4i32 B1_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 16][b_off01]);
        const v4i32 B2_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 32][b_off01]);
        const v4i32 B3_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 48][b_off01]);
        __builtin_amdgcn_sched_barrier(0);

        wmma_step(v2i32{A0_01[0], A0_01[1]}, v2i32{A1_01[0], A1_01[1]},
                  v2i32{B0_01[0], B0_01[1]}, v2i32{B1_01[0], B1_01[1]},
                  v2i32{B2_01[0], B2_01[1]}, v2i32{B3_01[0], B3_01[1]});

        const v4i32 A0_23 = *reinterpret_cast<const v4i32*>(&sa[a_r0     ][a_off23]);
        const v4i32 A1_23 = *reinterpret_cast<const v4i32*>(&sa[a_r0 + 16][a_off23]);
        const v4i32 B0_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0     ][b_off23]);
        const v4i32 B1_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 16][b_off23]);
        const v4i32 B2_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 32][b_off23]);
        const v4i32 B3_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 48][b_off23]);
        __builtin_amdgcn_sched_barrier(0);

        wmma_step(v2i32{A0_01[2], A0_01[3]}, v2i32{A1_01[2], A1_01[3]},
                  v2i32{B0_01[2], B0_01[3]}, v2i32{B1_01[2], B1_01[3]},
                  v2i32{B2_01[2], B2_01[3]}, v2i32{B3_01[2], B3_01[3]});
        __builtin_amdgcn_sched_barrier(0);

        wmma_step(v2i32{A0_23[0], A0_23[1]}, v2i32{A1_23[0], A1_23[1]},
                  v2i32{B0_23[0], B0_23[1]}, v2i32{B1_23[0], B1_23[1]},
                  v2i32{B2_23[0], B2_23[1]}, v2i32{B3_23[0], B3_23[1]});
        wmma_step(v2i32{A0_23[2], A0_23[3]}, v2i32{A1_23[2], A1_23[3]},
                  v2i32{B0_23[2], B0_23[3]}, v2i32{B1_23[2], B1_23[3]},
                  v2i32{B2_23[2], B2_23[3]}, v2i32{B3_23[2], B3_23[3]});
        __builtin_amdgcn_sched_barrier(0);
    };

    if (w_cols > 0) {
        const bool k0_ok = (load_c < w_cols);
        uint4 va0 = (a0_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pa0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 va1 = (a1_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pa1) : make_uint4(0u, 0u, 0u, 0u);
        uint4 vw0 = (w0_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pw0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 vw1 = (w1_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pw1) : make_uint4(0u, 0u, 0u, 0u);
        store_lds(va0, va1, vw0, vw1);
        lds_sync();

        const int64_t k_main = (w_cols & ~63LL) - 64;
        const bool full_tile = (m0 + 128 <= tokens) && (n0 + 128 <= w_rows);
        if (full_tile) {
            for (int64_t k0 = 0; k0 < k_main; k0 += 64) {
                const int64_t kn = k0 + 64;
                va0 = *reinterpret_cast<const uint4*>(pa0 + kn);
                va1 = *reinterpret_cast<const uint4*>(pa1 + kn);
                vw0 = *reinterpret_cast<const uint4*>(pw0 + kn);
                vw1 = *reinterpret_cast<const uint4*>(pw1 + kn);
                __builtin_amdgcn_sched_barrier(0);
                compute_tile();
                lds_sync();
                store_lds(va0, va1, vw0, vw1);
                lds_sync();
            }
        } else {
            for (int64_t k0 = 0; k0 < k_main; k0 += 64) {
                const int64_t kn = k0 + 64;
                va0 = a0_ok ? *reinterpret_cast<const uint4*>(pa0 + kn) : make_uint4(0u, 0u, 0u, 0u);
                va1 = a1_ok ? *reinterpret_cast<const uint4*>(pa1 + kn) : make_uint4(0u, 0u, 0u, 0u);
                vw0 = w0_ok ? *reinterpret_cast<const uint4*>(pw0 + kn) : make_uint4(0u, 0u, 0u, 0u);
                vw1 = w1_ok ? *reinterpret_cast<const uint4*>(pw1 + kn) : make_uint4(0u, 0u, 0u, 0u);
                __builtin_amdgcn_sched_barrier(0);
                compute_tile();
                lds_sync();
                store_lds(va0, va1, vw0, vw1);
                lds_sync();
            }
        }
        compute_tile();
        if (w_cols & 63LL) {
            const int64_t kn = w_cols & ~63LL;
            const bool kn_ok = (kn + load_c < w_cols);
            va0 = (a0_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pa0 + kn) : make_uint4(0u, 0u, 0u, 0u);
            va1 = (a1_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pa1 + kn) : make_uint4(0u, 0u, 0u, 0u);
            vw0 = (w0_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pw0 + kn) : make_uint4(0u, 0u, 0u, 0u);
            vw1 = (w1_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pw1 + kn) : make_uint4(0u, 0u, 0u, 0u);
            lds_sync();
            store_lds(va0, va1, vw0, vw1);
            lds_sync();
            compute_tile();
        }
    }

    const int d_col = lane & 15;
    const int d_r0 = (lane >> 4) * 8;
    float ws_arr[4];
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
        ws_arr[nj] = (r < w_rows) ? w_scales[r] : 0.0f;
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = m0 + wm * 32 + mi * 16 + d_r0 + i;
            if (t >= tokens) continue;
            const float as = a_scales[t];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
                if (r < w_rows) {
                    const float v = (float) acc[mi][nj][i] * as * ws_arr[nj];
                    store_epilogue(dst, ld_dst, epi, t, r, v);
                }
            }
        }
    }
#endif
}

// Native gfx1201 Wave32 INT8 WMMA v2 GEMM for small M (tokens <= 16): BM=16, BN=64, BK=64, 4 warps (1x4).
template <bool Planes>
__global__ __launch_bounds__(128) void i8_gemm_wmma_16x64_kernel(
    const void* __restrict__ w_raw, const float* __restrict__ w_scales, int64_t w_rows, int64_t w_cols,
    const int8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t tokens,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;     // 0..3 along N (16 cols each)
    const int lane = tid & 31;

    const int64_t m0 = (int64_t) blockIdx.y * 16;
    const int64_t n0 = (int64_t) blockIdx.x * 64;

    alignas(16) __shared__ int8_t sa[16][72];
    alignas(16) __shared__ int8_t sw[64][72];

    v8i32 acc = {0,0,0,0,0,0,0,0};

    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        load_i8_tile_16(sa, a, m0, tokens, k0, w_cols, tid);
        if constexpr (!Planes) {
            load_i8_tile_64(sw, static_cast<const int8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        } else {
            load_planes_tile_64(sw, static_cast<const uint8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[l_row][ks + l_hk]);
            const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[warp * 16 + l_row][ks + l_hk]);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc, false);
        }
        __syncthreads();
    }

    const int64_t r = n0 + warp * 16 + (lane & 15);
    if (r >= w_rows) return;
    const float ws = w_scales[r];
    const int d_r0 = (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t t = m0 + d_r0 + i;
        if (t < tokens) {
            const float v = (float) acc[i] * a_scales[t] * ws;
            store_epilogue(dst, ld_dst, epi, t, r, v);
        }
    }
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t m0 = (int64_t) blockIdx.y * 16;
    const int64_t n0 = (int64_t) blockIdx.x * 64;

    alignas(16) __shared__ int8_t sa[16][72];
    alignas(16) __shared__ int8_t sw[64][72];

    v8i32 acc = {0,0,0,0,0,0,0,0};

    const int l_row = lane & 15;
    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        load_i8_tile_16(sa, a, m0, tokens, k0, w_cols, tid);
        if constexpr (!Planes) {
            load_i8_tile_64(sw, static_cast<const int8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        } else {
            load_planes_tile_64(sw, static_cast<const uint8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[l_row][ks]);
            const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[warp * 16 + l_row][ks]);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, acc, false);
        }
        __syncthreads();
    }

    const int64_t r = n0 + warp * 16 + (lane & 15);
    if (r >= w_rows) return;
    const float ws = w_scales[r];
    const int d_half = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t t = m0 + d_half + 2 * i;
        if (t < tokens) {
            const float v = (float) acc[i] * a_scales[t] * ws;
            store_epilogue(dst, ld_dst, epi, t, r, v);
        }
    }
#endif
}

__global__ __launch_bounds__(256) void i8_gemm_hip_fallback_kernel(
    const void* __restrict__ w_raw, const float* __restrict__ w_scales, int64_t w_rows, int64_t w_cols, bool planes,
    const int8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t tokens,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int64_t r = (int64_t) blockIdx.x * 16 + tx;
    const int64_t t = (int64_t) blockIdx.y * 16 + ty;
    const auto* w = static_cast<const int8_t*>(w_raw);
    const auto* wb = static_cast<const uint8_t*>(w_raw);

    __shared__ int sa[16][8];
    __shared__ int sw[16][8];

    int acc = 0;
    const int lin = ty * 16 + tx;
    for (int64_t k0 = 0; k0 < w_cols; k0 += 32) {
        if (lin < 128) {
            const int lt = lin >> 3, lk = lin & 7;
            const int64_t gt = (int64_t) blockIdx.y * 16 + lt;
            sa[lt][lk] = (gt < tokens) ? reinterpret_cast<const int*>(a + gt * w_cols + k0)[lk] : 0;
        }
        if (!planes) {
            if (lin < 128) {
                const int lt = lin >> 3, lk = lin & 7;
                const int64_t gr = (int64_t) blockIdx.x * 16 + lt;
                sw[lt][lk] = (gr < w_rows) ? reinterpret_cast<const int*>(w + gr * w_cols + k0)[lk] : 0;
            }
        } else {
            if (lin < 16) {
                const int64_t gr = (int64_t) blockIdx.x * 16 + lin;
                if (gr < w_rows) {
                    const int b = (int)(k0 / 32);
                    const uint8_t* rowp = wb + gr * basalt::kernels::i8p::kRowBytes;
                    basalt::kernels::i8p::Block blk;
                    blk.hi4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::hi4_at(b));
                    blk.lo4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::lo4_at(b));
                    uint32_t q[8];
                    basalt::kernels::i8p::codes(blk, q);
#pragma unroll
                    for (int lk = 0; lk < 8; ++lk) sw[lin][lk] = (int) q[lk];
                } else {
#pragma unroll
                    for (int lk = 0; lk < 8; ++lk) sw[lin][lk] = 0;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) acc = DP4A(sa[ty][kk], sw[tx][kk], acc);
        __syncthreads();
    }
    if (t >= tokens || r >= w_rows) return;
    const float v = (float) acc * a_scales[t] * w_scales[r];
    store_epilogue(dst, ld_dst, epi, t, r, v);
}

int rdna_i8_device_tier() {
    static int cached = -1;
    if (cached >= 0) return cached;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        if (prop.major == 12) {
            cached = 2;
        } else if (prop.major == 11 || (prop.major == 10 && prop.minor >= 3)) {
            cached = 1;
        } else {
            cached = 0;
        }
    } else {
        cached = 0;
    }
    return cached;
}

}  // namespace

size_t plane_bytes(int64_t rows, int64_t cols) {
    return pad16((size_t) rows * (size_t) cols) + pad16((size_t) rows * sizeof(float));
}
float* plane_scales(void* plane, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(plane) + pad16((size_t) rows * (size_t) cols));
}
void quantize_into(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, int8_t* codes, float* scales, void* stream) {
    if (rows <= 0) return;
    if (in == In::F32) i8_quantize_kernel<0><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, codes, scales);
    else if (in == In::F16) i8_quantize_kernel<1><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, codes, scales);
    else i8_quantize_kernel<2><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, codes, scales);
}
void quantize(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, void* plane, void* stream) {
    quantize_into(x, in, rows, cols, ld, static_cast<int8_t*>(plane), plane_scales(plane, rows, cols), stream);
}
Route route(const Segment*, int, int64_t, int64_t, Epilogue, size_t) {
    return Route{64, 64, 1, 0, 0, false};
}
void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void*, size_t) {
    if (tokens <= 0) return;
    const auto* a = static_cast<const int8_t*>(act);
    const auto* as = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + pad16((size_t) tokens * (size_t) w_cols));
    const int tier = rdna_i8_device_tier();
    const bool has_rdna = tier >= 1;
    const bool is_gfx12 = tier >= 2;
    for (int i = 0; i < nseg; ++i) {
        if (seg[i].rows <= 0) continue;
        const float* ws = seg[i].scales ? seg[i].scales
            : reinterpret_cast<const float*>(static_cast<const uint8_t*>(seg[i].w) + pad16((size_t) seg[i].rows * (size_t) w_cols));
        if (has_rdna) {
            if (tokens <= 16) {
                dim3 grid((unsigned)((seg[i].rows + 63) / 64), (unsigned)((tokens + 15) / 16));
                if (seg[i].planes)
                    i8_gemm_wmma_16x64_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
                else
                    i8_gemm_wmma_16x64_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
            } else if (tokens >= 128 && seg[i].rows >= 128 && (((seg[i].rows + 127) / 128) * ((tokens + 127) / 128) >= 128)) {
                if (seg[i].planes) {
                    dim3 grid((unsigned)((seg[i].rows + 127) / 128), (unsigned)((tokens + 127) / 128));
                    i8_gemm_wmma_128x128_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
                } else if (is_gfx12 && (w_cols & 15) == 0) {
                    const unsigned total_tiles = (unsigned)(((seg[i].rows + 127) / 128) * ((tokens + 127) / 128));
                    i8_gemm_wmma_128x128_gfx12_kernel<<<total_tiles, 256, 0, (cudaStream_t) stream>>>(
                        static_cast<const int8_t*>(seg[i].w), ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
                } else {
                    dim3 grid((unsigned)((seg[i].rows + 127) / 128), (unsigned)((tokens + 127) / 128));
                    i8_gemm_wmma_128x128_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
                }
            } else {
                dim3 grid((unsigned)((seg[i].rows + 63) / 64), (unsigned)((tokens + 63) / 64));
                if (seg[i].planes)
                    i8_gemm_wmma_64x64_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
                else
                    i8_gemm_wmma_64x64_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
            }
        } else {
            dim3 grid((unsigned)((seg[i].rows + 15) / 16), (unsigned)((tokens + 15) / 16));
            i8_gemm_hip_fallback_kernel<<<grid, dim3(16, 16), 0, (cudaStream_t) stream>>>(
                seg[i].w, ws, seg[i].rows, w_cols, seg[i].planes, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
        }
    }
}
void gemv_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream) {
    gemm_segmented(seg, nseg, w_cols, act, tokens, epi, stream);
}
void gemm(const void* w, int64_t w_rows, int64_t w_cols, const void* act, int64_t tokens, float* dst, int64_t ld_dst,
          Epilogue epi, void* stream) {
    Segment s{w, w_rows, dst, ld_dst, nullptr, false};
    gemm_segmented(&s, 1, w_cols, act, tokens, epi, stream);
}

}  // namespace basalt::prefill::i8
#else
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#include "basalt/kernels/i8p.cuh"
#include "basalt/log.hpp"

namespace basalt::prefill::i8 {
namespace {

constexpr int BK = 128;   // K per stage (one 128-byte swizzle row)

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "i8 gemm: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

struct Seg {
    const float* scale;   // [rows]
    void* dst;            // FP32, or BF16 (StoreBF16)
    int64_t ld;
    int rows, tile0;
    int part_off;         // split K: the segment's first row in a split's sums
    int wide;             // the tile epilogue stores 16-byte runs (wide_stores)
    int planes;           // the weights are the int8 head's bit planes (i8p.cuh): each stage decoded before its reads
};
struct Args {
    TmaDesc tm[1 + kMaxSegments];   // activations, then each segment's weights
    Seg seg[kMaxSegments];
    const float* a_scale;           // [tokens]
    int* part;                      // split K: the splits' int32 sums [split][tokens][part_ld] (each segment's rows from its
                                    // part_off), or null
    int part_ld;
    int nseg, ntok, tok_tiles, k_tiles, epi;
    int tiles, splits;              // the output tiles; the K splits (each k_tiles / splits stages)
    int group;                      // the raster: token tiles a group (raster_group)
    // stream-K (one segment): the CTAs past the tiles' share sk_units = the sk tiles x k_tiles stages evenly, the sk tiles
    // being every row tile of the token tiles from sk_tok0 on; each adds its exact int32 sums into sk [token - sk_tok0 *
    // BT][rows] (zeroed first), and i8_finish stores them
    int* sk;
    int sk_tok0, sk_ctas, sk_units;
    int persist;   // the tile CTAs loop over the tiles (tile += gridDim.x): the next tile's loads under this one's stores
};
// the stored value of a sum: (float) sum * s_token * s_row, then added to the output (Add)
__device__ __forceinline__ float i8_value(int acc, float sa, float sw) { return __fmul_rn(__fmul_rn((float) acc, sa), sw); }
// two neighbouring outputs (r even) of token tk as the epilogue stores them
__device__ __forceinline__ void i8_store2(void* dst, int64_t ld, int tk, int r, float2 v, int epi) {
    if (epi == (int) Epilogue::StoreBF16) {
        *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(dst) + (int64_t) tk * ld + r) = __floats2bfloat162_rn(v.x, v.y);
        return;
    }
    float2* o = reinterpret_cast<float2*>(static_cast<float*>(dst) + (int64_t) tk * ld + r);
    if (epi == (int) Epilogue::Add) {
        const float2 prev = *o;
        v = make_float2(__fadd_rn(prev.x, v.x), __fadd_rn(prev.y, v.y));
    }
    *o = v;
}
// a quad's 4 x 4 words transposed: lane q's word j becomes lane j's word q
__device__ __forceinline__ void quad_transpose(unsigned (&w)[4], int q) {
#pragma unroll
    for (int x = 2; x >= 1; x >>= 1)
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a & x) continue;
            const bool hi = (q & x) != 0;
            const unsigned got = __shfl_xor_sync(0xffffffffu, hi ? w[a] : w[a | x], x);
            if (hi) w[a] = got;
            else w[a | x] = got;
        }
}

// The schedule: a BT x BR output tile per CTA, WT x WR consumer warps, ST stages (NInfer's Fp8A8TmaMmaSchedule).
template <int BT_, int BR_, int WT_, int WR_, int ST_>
struct Cfg {
    static constexpr int BT = BT_, BR = BR_, WT = WT_, WR = WR_, ST = ST_;
    static constexpr int NT = WT * WR * 32 + 32;
    static constexpr int WTOK = BT / WT, WROW = BR / WR;
    static constexpr int MT = WTOK / 16, MR = WROW / 8;
    static constexpr int ACT = ST * BT * BK, WGT = ST * BR * BK;
    static constexpr int SCALES = (BT + BR) * 4;   // a tile's token scales, then its row scales
    static constexpr int SMEM = ACT + WGT + (2 * ST + 1) * 8 + SCALES;   // the ring's barriers, then `landed`
    static_assert(WTOK % 16 == 0 && WROW % 8 == 0 && BR <= 256 && BT <= 256 && SMEM <= 99 * 1024);
};
using Big = Cfg<128, 256, 2, 4, 2>;     // NInfer's 128x256x128, warps 2x4, two stages
using Mid = Cfg<128, 128, 4, 2, 2>;     // 128x128x128, warps 4x2
using Small = Cfg<64, 128, 2, 4, 3>;    // 64x128x128, warps 2x4, three stages
using Tiny = Cfg<32, 128, 1, 4, 3>;     // a few dozen tokens (batch windows)

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* map, int k, int row, unsigned long long* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(su(dst)), "l"(map), "r"(k), "r"(row), "r"(su(bar)) : "memory");
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(su(dst)), "l"(src) : "memory");
}
// the barrier's arrival once every cp.async this thread issued has landed
__device__ __forceinline__ void cp_async_arrive(unsigned long long* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory");
}
// the consumer warps alone (the producer warp has its own loop): named barrier 1
template <class C> __device__ __forceinline__ void consumers_sync() {
    asm volatile("bar.sync 1, %0;" ::"n"(C::NT - 32) : "memory");
}
// the TMA 128-byte swizzle of a [rows][128] tile
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

// A stage's [BR][128] weight tile of the int8 head's bit planes (a 128-value tile of a row keeps its 128 bytes) decoded in
// place into the int8 codes: four adjacent lanes a row, each its block of 32 values; a row's reads end before its writes.
template <class C>
__device__ __forceinline__ void decode_planes(unsigned char* ws, int tid) {
    static_assert((C::BR * 4) % (C::NT - 32) == 0, "every lane runs the same rounds");
    for (int it = tid; it < C::BR * 4; it += C::NT - 32) {
        const int row = it >> 2, j = it & 3;
        basalt::kernels::i8p::Block b;
        b.hi4 = *reinterpret_cast<const uint4*>(ws + sw(row, 16 * j));
        b.lo4 = *reinterpret_cast<const uint4*>(ws + sw(row, 64 + 16 * j));
        uint32_t q[8];
        basalt::kernels::i8p::codes(b, q);
        __syncwarp();
        *reinterpret_cast<uint4*>(ws + sw(row, 32 * j)) = make_uint4(q[0], q[1], q[2], q[3]);
        *reinterpret_cast<uint4*>(ws + sw(row, 32 * j + 16)) = make_uint4(q[4], q[5], q[6], q[7]);
    }
}

template <class C>
__global__ void __launch_bounds__(C::NT, 1) gemm_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + C::ACT;
    unsigned long long* full = reinterpret_cast<unsigned long long*>(raw + C::ACT + C::WGT);
    unsigned long long* empty = full + C::ST;
    unsigned long long* landed = empty + C::ST;   // a tile's scales are in shared memory (one phase a tile)
    float* sc_tok = reinterpret_cast<float*>(landed + 1);
    float* sc_row = sc_tok + C::BT;
    // a piece: the stages [kt0, kt0 + kn) of one output tile. A tile CTA runs one piece (its tile, or its split's share of
    // it); a stream-K CTA runs its share of the sk units, a piece per tile the share touches
    struct Piece {
        int si, row0, tok0, kt0, kn;
    };
    const int row_tiles = p.tiles / p.tok_tiles;
    auto tile_piece = [&](int row_tile, int tok_tile, int kt0, int kn) {
        int si = 0;
        for (int i = 1; i < p.nseg; ++i)
            if (row_tile >= p.seg[i].tile0) si = i;
        return Piece{si, (row_tile - p.seg[si].tile0) * C::BR, tok_tile * C::BT, kt0, kn};
    };
    const bool skc = !p.persist && (int) blockIdx.x >= p.tiles * p.splits;
    int u0 = 0, u1 = 0, split = 0;
    if (skc) {
        const int j = (int) blockIdx.x - p.tiles * p.splits;
        u0 = (int) ((int64_t) p.sk_units * j / p.sk_ctas);
        u1 = (int) ((int64_t) p.sk_units * (j + 1) / p.sk_ctas);
    }
    // a tile CTA's piece (blockIdx.x then, persistent, every gridDim.x-th tile after it)
    auto piece_of = [&](int b) {
        split = b / p.tiles;
        const int tile = b - split * p.tiles;
        // the raster: p.group token tiles at a time, token tiles fastest inside the group, then the next row tile (a
        // group of every token tile: tokens fastest; a group of one: rows fastest). The CTAs resident at once read a row
        // tile's weights from L2 for the group's token tiles while the group's activations stay in L2 as its row tiles
        // sweep by: each weight is read once a group, each activation once a sweep
        const int first = tile / (p.group * row_tiles) * p.group;
        const int gsz = min(p.group, p.tok_tiles - first), in = tile - first * row_tiles;
        const int kps = p.k_tiles / p.splits;
        return tile_piece(in / gsz, first + in % gsz, split * kps, kps);
    };
    // the pieces in order: a stream-K share's units u0..u1, tile by tile (row tiles fastest)
    auto for_pieces = [&](auto&& f) {
        if (!skc) {
            if (!p.persist) { f(piece_of((int) blockIdx.x)); return; }
            for (int b = (int) blockIdx.x; b < p.tiles; b += (int) gridDim.x) f(piece_of(b));
            return;
        }
        for (int u = u0; u < u1;) {
            const int t = u / p.k_tiles, k0 = u - t * p.k_tiles, kn = min(p.k_tiles - k0, u1 - u);
            f(tile_piece(t % row_tiles, p.sk_tok0 + t / row_tiles, k0, kn));
            u += kn;
        }
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < C::ST; ++s) {
            mb_init(full + s, 1);
            mb_init(empty + s, C::WT * C::WR);
        }
        mb_init(landed, C::NT - 32);   // every consumer thread's copies
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        if (threadIdx.x == 0) {
            int n = 0;   // the stages issued so far: the ring's slot and phase run on across pieces
            for_pieces([&](const Piece& pc) {
                for (int kt = 0; kt < pc.kn; ++kt, ++n) {
                    const int st = n % C::ST;
                    mb_wait(empty + st, 1u ^ ((n / C::ST) & 1u));
                    mb_expect(full + st, (C::BT + C::BR) * BK);
                    tma2d(act + st * C::BT * BK, &p.tm[0], (pc.kt0 + kt) * BK, pc.tok0, full + st);
                    tma2d(wt + st * C::BR * BK, &p.tm[1 + pc.si], (pc.kt0 + kt) * BK, pc.row0, full + st);
                }
            });
        }
        return;
    }
    const int tid = threadIdx.x - 32, lane = tid & 31, warp = tid >> 5, wtk = warp / C::WR, wrw = warp % C::WR;
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    // B: two 8-row tiles a ldmatrix.x4 (matrices: rows 0-7 then 8-15 of the pair, bytes 0-15 then 16-31 of the k32 step)
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    static_assert(C::MR % 2 == 0);
    int n = 0;
    // the epilogue applies the scales itself (not a split's or a stream-K share's sums): the consumer threads copy the
    // tile's token and row scales into shared memory by cp.async during its stages; the epilogue waits on `landed`
    const bool scaled = !skc && p.part == nullptr;
    unsigned landed_phase = 0;
    for_pieces([&](const Piece& pc) {
        // The copy overwrites the last tile's scales, so every consumer must be past that tile's epilogue. At stage
        // kt >= ST it is: this stage's full wait returns only after the producer refilled the slot, which waited for every
        // consumer warp to release stage kt - ST of this tile, and each warp released that stage after its last
        // epilogue. A piece of at most ST stages has no such stage: the consumers meet at a barrier and copy at stage 0.
        // The same holds for `landed`: a thread arrives for this tile only past that point, after every thread's wait on
        // the last tile's phase.
        const int copy_kt = pc.kn > C::ST ? C::ST : 0;
        if (scaled && copy_kt == 0) consumers_sync<C>();
        int acc[C::MT][C::MR][4] = {};
        for (int kt = 0; kt < pc.kn; ++kt, ++n) {
            const int st = n % C::ST;
            mb_wait(full + st, (n / C::ST) & 1u);
            if (scaled && kt == copy_kt) {
                const int rows = p.seg[pc.si].rows;
                const float* row_scale = p.seg[pc.si].scale;
                for (int i = tid; i < C::BT + C::BR; i += C::NT - 32) {
                    if (i < C::BT) {
                        if (pc.tok0 + i < p.ntok) cp_async4(sc_tok + i, p.a_scale + pc.tok0 + i);
                    } else if (pc.row0 + i - C::BT < rows) {
                        cp_async4(sc_row + (i - C::BT), row_scale + pc.row0 + i - C::BT);
                    }
                }
                cp_async_arrive(landed);
            }
            const unsigned char* as = act + st * C::BT * BK;
            const unsigned char* ws = wt + st * C::BR * BK;
            if (p.seg[pc.si].planes) {   // every consumer decodes its share of the stage, then all of them read it
                decode_planes<C>(wt + st * C::BR * BK, tid);
                consumers_sync<C>();
            }
            unsigned af[2][C::MT][4], bf[2][C::MR][2];
            auto load = [&](int ks, unsigned (&a)[C::MT][4], unsigned (&b)[C::MR][2]) {
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
                    ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * C::WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
                for (int mr = 0; mr < C::MR; mr += 2)
                    ldsm4(b[mr][0], b[mr][1], b[mr + 1][0], b[mr + 1][1], su(ws + sw(wrw * C::WROW + mr * 8 + b_row, ks * 32 + b_col)));
            };
            load(0, af[0], bf[0]);
#pragma unroll
            for (int ks = 0; ks < BK / 32; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < BK / 32) load(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr)
                        mma_s8(acc[mt][mr], af[slot][mt][0], af[slot][mt][1], af[slot][mt][2], af[slot][mt][3], bf[slot][mr][0],
                               bf[slot][mr][1]);
            }
            // the stage's reads (generic proxy) are ordered before the producer's async-proxy refill
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            // release once every lane of the warp has finished its shared reads
            __syncwarp();
            if (lane == 0) mb_arrive(empty + st);
        }
        if (scaled) {
            mb_wait(landed, landed_phase);   // every consumer's copies are in
            landed_phase ^= 1u;
        }
        const Seg sg = p.seg[pc.si];
        const int g = lane >> 2, q = lane & 3, c2 = 2 * q;
        // a token's 16-byte runs of columns: the quad transposes its pairs so a lane stores an 8-column group (BF16) or
        // half of one (FP32) at once; every lane takes part, a token past the end stores nothing
        const bool bf = p.epi == (int) Epilogue::StoreBF16;
        const bool wide = !skc && p.part == nullptr && sg.wide;
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = pc.tok0 + wtk * C::WTOK + mt * 16 + g + h * 8;
                if (wide) {
                    // a token or row past the end takes a defined scale: its copy was skipped
                    const float sa = tk < p.ntok ? sc_tok[wtk * C::WTOK + mt * 16 + g + h * 8] : 0.0f;
                    const int rw = pc.row0 + wrw * C::WROW;
                    float2 v[C::MR];
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr) {
                        const float2 swv = rw + mr * 8 < sg.rows
                                               ? *reinterpret_cast<const float2*>(sc_row + wrw * C::WROW + mr * 8 + c2)
                                               : make_float2(0.0f, 0.0f);
                        v[mr] = make_float2(i8_value(acc[mt][mr][2 * h], sa, swv.x), i8_value(acc[mt][mr][2 * h + 1], sa, swv.y));
                    }
                    static_assert(C::MR % 4 == 0, "the BF16 runs store four row pairs at a time");
                    if (bf) {
#pragma unroll
                        for (int j = 0; j < C::MR; j += 4) {
                            unsigned w[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const __nv_bfloat162 b = __floats2bfloat162_rn(v[j + i].x, v[j + i].y);
                                w[i] = *reinterpret_cast<const unsigned*>(&b);
                            }
                            quad_transpose(w, q);
                            const int r = rw + (j + q) * 8;
                            if (tk >= p.ntok || r >= sg.rows) continue;
                            *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(sg.dst) + (int64_t) tk * sg.ld + r) =
                                make_uint4(w[0], w[1], w[2], w[3]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < C::MR; j += 2) {
                            const bool odd = (q & 1) != 0;
                            const float2 v0 = v[j], v1 = v[j + 1], send = odd ? v0 : v1;
                            const float2 got =
                                make_float2(__shfl_xor_sync(0xffffffffu, send.x, 1), __shfl_xor_sync(0xffffffffu, send.y, 1));
                            const float4 o = odd ? make_float4(got.x, got.y, v1.x, v1.y) : make_float4(v0.x, v0.y, got.x, got.y);
                            const int r = rw + (j + odd) * 8 + 4 * (q >> 1);
                            if (tk >= p.ntok || r >= sg.rows) continue;
                            *reinterpret_cast<float4*>(static_cast<float*>(sg.dst) + (int64_t) tk * sg.ld + r) = o;
                        }
                    }
                    continue;
                }
                if (tk >= p.ntok) continue;
                if (skc) {   // the share's exact sums, added in any order (int32): i8_finish stores the total
                    int* prow = p.sk + (int64_t) (tk - p.sk_tok0 * C::BT) * sg.rows;
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr) {
                        const int r = pc.row0 + wrw * C::WROW + mr * 8 + c2;
                        if (r < sg.rows) {
                            atomicAdd(prow + r, acc[mt][mr][2 * h]);
                            atomicAdd(prow + r + 1, acc[mt][mr][2 * h + 1]);
                        }
                    }
                    continue;
                }
                if (p.part != nullptr) {   // the split's exact sums; i8_finish adds the splits and scales them
                    int* prow = p.part + ((int64_t) split * p.ntok + tk) * p.part_ld + sg.part_off;
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr) {
                        const int r = pc.row0 + wrw * C::WROW + mr * 8 + c2;
                        if (r < sg.rows) *reinterpret_cast<int2*>(prow + r) = make_int2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                    }
                    continue;
                }
                const float sa = sc_tok[wtk * C::WTOK + mt * 16 + g + h * 8];
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    const int r = pc.row0 + wrw * C::WROW + mr * 8 + c2;
                    if (r >= sg.rows) continue;   // the segment's last tile past its rows
                    const float2 swv = *reinterpret_cast<const float2*>(sc_row + wrw * C::WROW + mr * 8 + c2);
                    i8_store2(sg.dst, sg.ld, tk, r,
                              make_float2(i8_value(acc[mt][mr][2 * h], sa, swv.x), i8_value(acc[mt][mr][2 * h + 1], sa, swv.y)),
                              p.epi);
                }
            }
    });
}

// The splits' sums of a split-K product added (exact in int32, so in any order) and stored as the GEMM's epilogue would:
// the same bits as one CTA over the whole K. Two rows a thread.
__global__ void __launch_bounds__(256) finish_kernel(const int* __restrict__ part, int64_t pld, int splits, int ntok, int rows,
                                                     const float* __restrict__ a_scale, const float* __restrict__ w_scale,
                                                     void* __restrict__ dst, int64_t ld, int epi) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x, half = rows / 2;
    if (i >= (int64_t) ntok * half) return;
    const int tk = (int) (i / half), r = 2 * (int) (i - (int64_t) tk * half);
    int2 s = make_int2(0, 0);
    for (int k = 0; k < splits; ++k) {
        const int2 v = *reinterpret_cast<const int2*>(part + ((int64_t) k * ntok + tk) * pld + r);
        s.x += v.x;
        s.y += v.y;
    }
    const float sa = a_scale[tk];
    const float2 swv = *reinterpret_cast<const float2*>(w_scale + r);
    i8_store2(dst, ld, tk, r, make_float2(i8_value(s.x, sa, swv.x), i8_value(s.y, sa, swv.y)), epi);
}

// The few-token form (decode and verify windows): one warp per weight row, the row read once for every token, the
// exact int32 dot product and then the GEMM's own epilogue arithmetic, so the bits are the GEMM's.
constexpr int GV_WARPS = 8;
template <int T>
__global__ void __launch_bounds__(GV_WARPS * 32) gemv_kernel(const __grid_constant__ Args p, const void* __restrict__ act,
                                                             int64_t K) {
    const int lane = threadIdx.x & 31;
    int64_t row = (int64_t) blockIdx.x * GV_WARPS + (threadIdx.x >> 5);
    int si = 0;
    while (si + 1 < p.nseg && row >= p.seg[si].rows) { row -= p.seg[si].rows; ++si; }
    const Seg sg = p.seg[si];
    if (row >= sg.rows) return;
    const int8_t* wr = reinterpret_cast<const int8_t*>(p.tm[1 + si].w[0]) + row * K;
    const int8_t* a = static_cast<const int8_t*>(act);
    int sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0;
    for (int64_t off = lane * 16; off < K; off += 512) {
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wr + off));
#pragma unroll
        for (int t = 0; t < T; ++t)
            if (t < p.ntok) {
                const int4 av = __ldg(reinterpret_cast<const int4*>(a + (int64_t) t * K + off));
                sum[t] = __dp4a(wv.x, av.x, sum[t]);
                sum[t] = __dp4a(wv.y, av.y, sum[t]);
                sum[t] = __dp4a(wv.z, av.z, sum[t]);
                sum[t] = __dp4a(wv.w, av.w, sum[t]);
            }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], o);
    if (lane < T && lane < p.ntok) {
        int s = sum[0];
#pragma unroll
        for (int t = 1; t < T; ++t) if (lane == t) s = sum[t];
        const float v = i8_value(s, p.a_scale[lane], sg.scale[row]);
        if (p.epi == (int) Epilogue::StoreBF16) {
            static_cast<__nv_bfloat16*>(sg.dst)[(int64_t) lane * sg.ld + row] = __float2bfloat16_rn(v);
        } else {
            float* o = static_cast<float*>(sg.dst) + (int64_t) lane * sg.ld + row;
            *o = p.epi == (int) Epilogue::Add ? __fadd_rn(*o, v) : v;
        }
    }
}

// Rows into a plane: one block per row, with i8_rows.cuh's arithmetic (the producers' fused form gives the same bits).
template <class T> __device__ __forceinline__ float4 load4(const T* p);
template <> __device__ __forceinline__ float4 load4<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <> __device__ __forceinline__ float4 load4<__half>(const __half* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
template <> __device__ __forceinline__ float4 load4<__nv_bfloat16>(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
constexpr int QT = 256;
template <class T>
__global__ void __launch_bounds__(QT) quantize_kernel(const T* __restrict__ x, int64_t cols, int64_t ld,
                                                      int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[QT / 32];
    const int64_t r = blockIdx.x;
    const T* xr = x + r * ld;
    float amax = 0.0f;
    for (int64_t c = threadIdx.x * 4; c < cols; c += QT * 4) {
        const float4 v = load4<T>(xr + c);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = block_amax<QT>(amax, red);
    const float s = row_scale(amax), inv = row_inv(amax);
    for (int64_t c = threadIdx.x * 4; c < cols; c += QT * 4) {
        const float4 v = load4<T>(xr + c);
        codes4(codes + r * cols + c, v.x, v.y, v.z, v.w, inv);
    }
    if (threadIdx.x == 0) scales[r] = s;
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) cols, (cuuint64_t) rows}, str[1] = {(cuuint64_t) cols};
    const cuuint32_t box[2] = {(cuuint32_t) BK, (cuuint32_t) box_rows}, es[2] = {1, 1};
    if (f == nullptr || f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "i8 gemm: tensor map for a [%lld x %lld] matrix", (long long) rows, (long long) cols);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

int sm_count() {
    static std::atomic<int> n{0};
    int v = n.load(std::memory_order_relaxed);
    if (v == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        if (v <= 0) v = 1;
        n.store(v, std::memory_order_relaxed);
    }
    return v;
}

void check(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, int64_t& rows) {
    if (nseg > kMaxSegments || w_cols % BK != 0) {
        basalt::log::error("basalt", "i8 gemm: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    rows = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 128 != 0 || ((uintptr_t) s.w & 15) != 0 || ((uintptr_t) s.dst & 7) != 0 ||
            s.ld_dst % 2 != 0 || s.ld_dst < s.rows) {
            basalt::log::error("basalt", "i8 gemm: segment %d: [%lld x %lld] matrix, ld %lld, %lld tokens", i,
                               (long long) s.rows, (long long) w_cols, (long long) s.ld_dst, (long long) tokens);
            std::exit(1);
        }
        rows += s.rows;
    }
}

// The raster's group (token tiles): BASALT_I8_RASTER (0: tokens fastest, else that many token tiles a group), else by
// the card's L2: tokens fastest below 64 MB (the weights would not stay in L2 across a group), 4 token tiles above.
int raster_group(int tok_tiles) {
    static std::atomic<int> cached[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int g = dev >= 0 && dev < 64 ? cached[dev].load(std::memory_order_relaxed) : 0;
    if (g == 0) {
        int l2 = 0;
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
        const char* e = std::getenv("BASALT_I8_RASTER");
        const bool set = e != nullptr && *e != '\0';   // set but empty: unset
        g = set ? std::atoi(e) : l2 >= (64 << 20) ? 4 : -1;
        if (g <= 0) g = -1;   // tokens fastest
        basalt::log::info("basalt", "i8 gemm: CUDA%d (L2 %d MB) raster %s%s", dev, l2 >> 20,
                          g < 0 ? "tokens fastest" : (std::to_string(g) + " token tiles a group").c_str(),
                          set ? " (BASALT_I8_RASTER)" : "");
        if (dev >= 0 && dev < 64) cached[dev].store(g, std::memory_order_relaxed);
    }
    return g < 0 || g > tok_tiles ? tok_tiles : g;
}

template <class C>
int tiles_of(const Segment* seg, int nseg) {
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) tiles += (int) ((seg[i].rows + C::BR - 1) / C::BR);
    return tiles;
}
// the tile epilogue stores 16-byte runs: a Store or StoreBF16 output whose rows start 16-byte aligned
bool wide_stores(const Segment& s, Epilogue epi) {
    const int64_t esz = epi == Epilogue::StoreBF16 ? 2 : 4;
    return epi != Epilogue::Add && ((uintptr_t) s.dst & 15) == 0 && (s.ld_dst * esz) % 16 == 0;
}
// stream-K: the token tiles before sk_tok0 as tiles, the rest shared by sk_ctas CTAs through the int32 sums in sk
struct StreamK {
    int tok0 = 0, ctas = 0;
    int* sums = nullptr;
};
template <class C>
void launch(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, cudaStream_t stream,
            int splits = 1, int* part = nullptr, StreamK sk = {}, bool persist = false) {
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "i8 gemm: device %d out of range", dev); std::exit(1); }
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gemm_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) {
            basalt::log::error("basalt", "i8 gemm: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    Args p{};
    tmap(&p.tm[0], act, tokens, w_cols, C::BT);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        tmap(&p.tm[1 + i], s.w, s.rows, w_cols, C::BR);
        p.seg[i] = {s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols), s.dst, s.ld_dst, (int) s.rows,
                    tiles, p.part_ld, wide_stores(s, epi), s.planes ? 1 : 0};
        tiles += (int) ((s.rows + C::BR - 1) / C::BR);
        p.part_ld += (int) s.rows;
    }
    p.a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.nseg = nseg;
    p.ntok = (int) tokens;
    const int tok_all = (int) ((tokens + C::BT - 1) / C::BT);
    p.tok_tiles = sk.ctas > 0 ? sk.tok0 : tok_all;
    p.group = raster_group(p.tok_tiles);
    p.k_tiles = (int) (w_cols / BK);
    p.epi = (int) epi;
    p.tiles = tiles * p.tok_tiles;
    p.splits = splits;
    p.part = splits > 1 ? part : nullptr;
    if (sk.ctas > 0) {
        p.sk = sk.sums;
        p.sk_tok0 = sk.tok0;
        p.sk_ctas = sk.ctas;
        p.sk_units = tiles * (tok_all - sk.tok0) * p.k_tiles;
        cudaMemsetAsync(sk.sums, 0, (size_t) (tokens - (int64_t) sk.tok0 * C::BT) * (size_t) seg[0].rows * 4, stream);
    }
    p.persist = persist;
    const int64_t grid = persist ? std::min<int64_t>(p.tiles, sm_count()) : (int64_t) p.tiles * splits + sk.ctas;
    gemm_kernel<C><<<(unsigned) grid, C::NT, C::SMEM, stream>>>(p);
    ck("gemm");
    if (sk.ctas > 0) {
        const int64_t t0 = (int64_t) sk.tok0 * C::BT, nt = tokens - t0, n = nt * (seg[0].rows / 2);
        void* dst = epi == Epilogue::StoreBF16 ? (void*) (static_cast<__nv_bfloat16*>(seg[0].dst) + t0 * seg[0].ld_dst)
                                               : (void*) (static_cast<float*>(seg[0].dst) + t0 * seg[0].ld_dst);
        finish_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(sk.sums, seg[0].rows, 1, (int) nt, (int) seg[0].rows,
                                                                       p.a_scale + t0, p.seg[0].scale, dst, seg[0].ld_dst, (int) epi);
        ck("finish");
    }
    for (int i = 0; splits > 1 && i < nseg; ++i) {
        const int64_t n = tokens * (seg[i].rows / 2);
        finish_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(part + p.seg[i].part_off, p.part_ld, splits, (int) tokens,
                                                                       (int) seg[i].rows, p.a_scale, p.seg[i].scale, seg[i].dst,
                                                                       seg[i].ld_dst, (int) epi);
        ck("finish");
    }
}

}  // namespace

size_t plane_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * sizeof(float); }
float* plane_scales(void* plane, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(plane) + scale_off(rows, cols));
}

void quantize_into(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, int8_t* codes, float* sc, void* stream) {
    if (rows <= 0) return;
    if (cols % 4 != 0 || ld % 4 != 0) {
        basalt::log::error("basalt", "i8 gemm: rows of %lld values (ld %lld)", (long long) cols, (long long) ld);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned grid = (unsigned) rows;
    if (in == In::F32)
        quantize_kernel<float><<<grid, QT, 0, s>>>(static_cast<const float*>(x), cols, ld, codes, sc);
    else if (in == In::F16)
        quantize_kernel<__half><<<grid, QT, 0, s>>>(static_cast<const __half*>(x), cols, ld, codes, sc);
    else
        quantize_kernel<__nv_bfloat16><<<grid, QT, 0, s>>>(static_cast<const __nv_bfloat16*>(x), cols, ld, codes, sc);
    ck("quantize");
}

void quantize(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, void* plane, void* stream) {
    quantize_into(x, in, rows, cols, ld, static_cast<int8_t*>(plane), plane_scales(plane, rows, cols), stream);
}

namespace {
// gemm_segmented's schedule for a product of more than kGemvMaxT tokens: the tile (bt x br), its K splits, stream-K,
// persistent CTAs. `ws_bytes` 0: no workspace.
struct Plan {
    int bt = 0, br = 0, splits = 1;
    StreamK sk;
    bool persist = false;
};
Plan plan_of(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, int64_t rows, size_t ws_bytes) {
    const int64_t sms = sm_count(), k_tiles = w_cols / BK;
    const auto waves = [&](int64_t ctas) { return (ctas + sms - 1) / sms; };
    // K split where the output tiles leave SMs idle (a window of a few hundred tokens): the cost in stage times, a
    // split's waves times its stages plus its ring's fill, and the pass that adds the splits (its int32 sums written and
    // read, in the stages' bytes over every SM)
    const auto split_of = [&](int64_t tiles, int bt, int br) {
        double best = (double) waves(tiles) * (double) (k_tiles + 1);
        int split = 1;
        for (int sp = 2; ws_bytes > 0 && sp <= 16; sp *= 2) {
            if (k_tiles % sp != 0 || k_tiles / sp < 2 || (size_t) sp * (size_t) tokens * (size_t) rows * 4 > ws_bytes) continue;
            const double fin = 8.0 * (double) sp * (double) tokens * (double) rows / ((double) sms * (double) (bt + br) * BK);
            const double c = (double) waves(tiles * sp) * (double) (k_tiles / sp + 1) + fin;
            if (c < 0.85 * best) { best = c; split = sp; }
        }
        return split;
    };
    if (tokens <= 32)
        return {Tiny::BT, Tiny::BR, split_of(tiles_of<Tiny>(seg, nseg) * ((tokens + Tiny::BT - 1) / Tiny::BT), Tiny::BT, Tiny::BR)};
    if (tokens < 128)
        return {Small::BT, Small::BR,
                split_of(tiles_of<Small>(seg, nseg) * ((tokens + Small::BT - 1) / Small::BT), Small::BT, Small::BR)};
    // NInfer's routing: the 128 x 256 tile, or 128 x 128 where it fills the card in fewer waves, and K split (the splits'
    // int32 sums in ws) where the tiles leave SMs idle. The cost in a 128 x 256 tile's stage times: the waves
    // times the stages a CTA runs (plus one to fill its ring); a 128 x 128 stage takes about 0.77 of one.
    const int64_t tok_big = (tokens + Big::BT - 1) / Big::BT;
    const int64_t t_big = tiles_of<Big>(seg, nseg) * tok_big, t_mid = tiles_of<Mid>(seg, nseg) * ((tokens + Mid::BT - 1) / Mid::BT);
    double best = (double) waves(t_big) * (double) (k_tiles + 1);
    int split = 1;
    bool mid = false;
    if (const double c = 0.77 * (double) waves(t_mid) * (double) (k_tiles + 1); c < best) { best = c; mid = true; }
    if (ws_bytes > 0)
        for (int s = 2; s <= 16; s *= 2) {
            if (k_tiles % s != 0 || k_tiles / s < 2 || (size_t) s * (size_t) tokens * (size_t) rows * 4 > ws_bytes) continue;
            const double c = (double) waves(t_big * s) * (double) (k_tiles / s + 1);
            if (c < 0.85 * best) { best = c; split = s; mid = false; }
        }
    // stream-K where the tiles leave a part wave: the whole waves' token tiles as tiles, the rest shared evenly by every
    // SM (the stages over the SMs, plus the ring's fill and the zeroing and finishing of the shared tiles' sums)
    StreamK sk;
    if (nseg == 1 && ws_bytes > 0) {
        const int64_t rt = tiles_of<Big>(seg, nseg), dp_tok = t_big / sms * sms / rt;
        const int64_t sk_tiles = t_big - dp_tok * rt, sk_tok = tokens - dp_tok * Big::BT;
        if (dp_tok > 0 && sk_tiles > 0 && (size_t) sk_tok * (size_t) rows * 4 <= ws_bytes) {
            const double c = (double) waves(dp_tok * rt) * (double) (k_tiles + 1) +
                             std::ceil((double) (sk_tiles * k_tiles) / (double) sms) + 2.0 + 8.0 * (double) sk_tiles / (double) sms;
            if (c < 0.85 * best) {
                best = c;
                split = 1;
                mid = false;
                sk = {(int) dp_tok, (int) std::min<int64_t>(sms, sk_tiles * k_tiles), nullptr};
            }
        }
    }
    if (sk.ctas > 0) return {Big::BT, Big::BR, 1, sk};
    if (split > 1) return {Big::BT, Big::BR, split};
    if (mid) return {Mid::BT, Mid::BR};
    // a short K (a few stages a tile) over many waves: persistent CTAs, each tile's stores under the next tile's loads
    return {Big::BT, Big::BR, 1, {}, t_big > sms};
}
}  // namespace

Route route(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, Epilogue epi, size_t ws_bytes) {
    Route r;
    if (tokens <= kGemvMaxT) return r;
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    const Plan pl = plan_of(seg, nseg, w_cols, tokens, rows, ws_bytes);
    r.bt = pl.bt;
    r.br = pl.br;
    r.splits = pl.splits;
    r.sk_ctas = pl.sk.ctas;
    r.persistent = pl.persist;
    for (int i = 0; i < nseg && pl.splits == 1; ++i) r.wide += wide_stores(seg[i], epi);
    return r;
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void* ws, size_t ws_bytes) {
    if (tokens <= 0 || nseg < 1) return;
    if (tokens <= kGemvMaxT) return gemv_segmented(seg, nseg, w_cols, act, tokens, epi, stream);
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    const cudaStream_t st = (cudaStream_t) stream;
    int* part = static_cast<int*>(ws);
    Plan pl = plan_of(seg, nseg, w_cols, tokens, rows, part != nullptr ? ws_bytes : 0);
    if (pl.sk.ctas > 0) {
        pl.sk.sums = part;
        return launch<Big>(seg, nseg, w_cols, act, tokens, epi, st, 1, nullptr, pl.sk);
    }
    if (pl.bt == Tiny::BT) return launch<Tiny>(seg, nseg, w_cols, act, tokens, epi, st, pl.splits, part);
    if (pl.bt == Small::BT) return launch<Small>(seg, nseg, w_cols, act, tokens, epi, st, pl.splits, part);
    if (pl.bt == Mid::BT && pl.br == Mid::BR) return launch<Mid>(seg, nseg, w_cols, act, tokens, epi, st);
    launch<Big>(seg, nseg, w_cols, act, tokens, epi, st, pl.splits, part, {}, pl.persist);
}

void gemv_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream) {
    if (tokens <= 0 || nseg < 1) return;
    if (nseg > kMaxSegments || w_cols % 16 != 0 || tokens > kGemvMaxT) {
        basalt::log::error("basalt", "i8 gemv: %d segments of %lld columns, %lld tokens", nseg, (long long) w_cols,
                           (long long) tokens);
        std::exit(1);
    }
    Args p{};
    int64_t rows = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.tm[1 + i].w[0] = (unsigned long long) (uintptr_t) s.w;   // the row pointers ride in the unused descriptors
        if (s.planes) {
            basalt::log::error("basalt", "i8 gemv: bit planes take the head's own kernels (i8p_head)");
            std::exit(1);
        }
        p.seg[i] = {s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols), s.dst, s.ld_dst, (int) s.rows, 0};
        rows += s.rows;
    }
    p.a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.epi = (int) epi;
    const unsigned grid = (unsigned) ((rows + GV_WARPS - 1) / GV_WARPS);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (tokens) {
    case 1: gemv_kernel<1><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    case 2: gemv_kernel<2><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    case 3: case 4: gemv_kernel<4><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    default: gemv_kernel<8><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    }
    ck("gemv");
}

void gemm(const void* w, int64_t w_rows, int64_t w_cols, const void* act, int64_t tokens, float* dst, int64_t ld_dst,
          Epilogue epi, void* stream) {
    const Segment s{w, w_rows, dst, ld_dst, nullptr};
    gemm_segmented(&s, 1, w_cols, act, tokens, epi, stream, nullptr, 0);
}

}  // namespace basalt::prefill::i8
#endif  // BASALT_BACKEND_HIP
