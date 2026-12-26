// src/kernels/cuda/fp8_gemm.cu - see include/basalt/kernels/fp8_gemm.hpp.  NInfer's row-scaled A8 TMA GEMM and its
// activation quantizer (ninfer src/ops/linear/kernels/fp8/fp8_a8.cu, fp8_a8_tma_mma.cuh; Apache-2.0).
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/gpu/runtime.hpp"
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
#include "basalt/gpu/hip_mma.cuh"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/silu.cuh"

#include <cmath>
#include <cstdlib>
#include <type_traits>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ float fp8_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

template <class In>
__device__ __forceinline__ float2 fp8_load_pair(const In* x, std::int64_t pair) {
    if constexpr (std::is_same_v<In, float>)
        return reinterpret_cast<const float2*>(x)[pair];
    else {
        const std::uint32_t bits = reinterpret_cast<const std::uint32_t*>(x)[pair];
        return make_float2(f32_from_bf16(static_cast<std::uint16_t>(bits & 0xFFFFu)),
                           f32_from_bf16(static_cast<std::uint16_t>(bits >> 16)));
    }
}

template <class In>
__device__ __forceinline__ float4 fp8_load_quad(const In* x, std::int64_t quad) {
    if constexpr (std::is_same_v<In, float>)
        return reinterpret_cast<const float4*>(x)[quad];
    else {
        const uint2 bits = reinterpret_cast<const uint2*>(x)[quad];
        return make_float4(f32_from_bf16(static_cast<std::uint16_t>(bits.x & 0xFFFFu)),
                           f32_from_bf16(static_cast<std::uint16_t>(bits.x >> 16)),
                           f32_from_bf16(static_cast<std::uint16_t>(bits.y & 0xFFFFu)),
                           f32_from_bf16(static_cast<std::uint16_t>(bits.y >> 16)));
    }
}

__device__ __forceinline__ std::uint32_t fp8_pack_quad(float4 v, float inv) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const float a0 = fmaxf(-448.0F, fminf(448.0F, v.x * inv));
    const float a1 = fmaxf(-448.0F, fminf(448.0F, v.y * inv));
    const float a2 = fmaxf(-448.0F, fminf(448.0F, v.z * inv));
    const float a3 = fmaxf(-448.0F, fminf(448.0F, v.w * inv));
    std::uint32_t packed = __builtin_amdgcn_cvt_pk_fp8_f32(a0, a1, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(a2, a3, packed, true);
#else
    const std::uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
#endif
}

template <class In, int Threads>
__global__ __launch_bounds__(Threads) void fp8_a8_quantize_hip_kernel(const In* __restrict__ input, int k,
                                                                      std::uint8_t* __restrict__ codes,
                                                                      float* __restrict__ scales) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float maximum = 0.0F;
    if ((k & 3) == 0) {
        const int quads_per_token = k >> 2;
        const std::int64_t qbase = static_cast<std::int64_t>(token) * quads_per_token;
        for (int q = tid; q < quads_per_token; q += Threads) {
            const float4 v = fp8_load_quad(input, qbase + q);
            maximum = fmaxf(maximum, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        const int pairs_per_token = k / 2;
        const std::int64_t base = static_cast<std::int64_t>(token) * pairs_per_token;
        for (int pair = tid; pair < pairs_per_token; pair += Threads) {
            const float2 v = fp8_load_pair(input, base + pair);
            maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
    }
    maximum = fp8_warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = fp8_warp_max(maximum);
        if (lane == 0) token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    }
    __syncthreads();
    const float scale = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    if ((k & 3) == 0) {
        const int quads_per_token = k >> 2;
        const std::int64_t qbase = static_cast<std::int64_t>(token) * quads_per_token;
        auto* output_quads = reinterpret_cast<std::uint32_t*>(codes + static_cast<std::int64_t>(token) * k);
        for (int q = tid; q < quads_per_token; q += Threads) {
            const float4 v = fp8_load_quad(input, qbase + q);
            output_quads[q] = fp8_pack_quad(v, inverse);
        }
    } else {
        const int pairs_per_token = k / 2;
        const std::int64_t base = static_cast<std::int64_t>(token) * pairs_per_token;
        auto* output_pairs = reinterpret_cast<std::uint16_t*>(codes + static_cast<std::int64_t>(token) * k);
        for (int pair = tid; pair < pairs_per_token; pair += Threads) {
            const float2 v = fp8_load_pair(input, base + pair);
            output_pairs[pair] = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
        }
    }
    if (tid == 0) scales[token] = scale;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t(b) & 0x80u) << 24;
    const uint32_t exp = (uint32_t(b) >> 3) & 0xFu;
    const uint32_t mant = uint32_t(b) & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        const float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7FC00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

// Tiled Wave32 FP8 GEMM: each block computes 16 tokens x 16 rows (or 16x16 gate+up for SwiGLU)
template <int Mode>  // 0=bf16, 1=f32, 2=swiglu_bf16, 3=shared_down_f32
__global__ __launch_bounds__(256) void fp8_a8_gemm_hip_kernel(
    const uint8_t* __restrict__ x, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ ws,
    int rows, int k, int tokens,
    void* __restrict__ y, const float* __restrict__ beta, const float* __restrict__ routed) {
    const int tx = threadIdx.x;  // 0..15 -> col (row index)
    const int ty = threadIdx.y;  // 0..15 -> token index
    const int t = blockIdx.y * 16 + ty;
    const int r = blockIdx.x * 16 + tx;
    const int out_rows = (Mode == 2) ? (rows / 2) : rows;

    __shared__ float sx[16][32];
    __shared__ float sw0[16][32];
    __shared__ float sw1[16][32];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int lin = ty * 16 + tx;  // 0..255
    for (int k0 = 0; k0 < k; k0 += 32) {
        for (int i = lin; i < 16 * 32; i += 256) {
            const int lt = i >> 5, lk = i & 31;
            const int gt = blockIdx.y * 16 + lt;
            const int gr = blockIdx.x * 16 + lt;
            sx[lt][lk] = (gt < tokens) ? e4m3_to_f32(x[(int64_t) gt * k + k0 + lk]) : 0.0f;
            sw0[lt][lk] = (gr < out_rows) ? e4m3_to_f32(w[(int64_t) gr * k + k0 + lk]) : 0.0f;
            if constexpr (Mode == 2) {
                sw1[lt][lk] = (gr < out_rows) ? e4m3_to_f32(w[(int64_t) (gr + out_rows) * k + k0 + lk]) : 0.0f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float xv = sx[ty][kk];
            acc0 = fmaf(xv, sw0[tx][kk], acc0);
            if constexpr (Mode == 2) acc1 = fmaf(xv, sw1[tx][kk], acc1);
        }
        __syncthreads();
    }
    if (t >= tokens || r >= out_rows) return;
    const float sc_x = xs[t];
    const float sc_w0 = f32_from_bf16(ws[r]);
    const float v0 = acc0 * sc_x * sc_w0;
    const int64_t idx = (int64_t) t * out_rows + r;
    if constexpr (Mode == 0) {
        reinterpret_cast<uint16_t*>(y)[idx] = bf16_from_f32(v0);
    } else if constexpr (Mode == 1) {
        reinterpret_cast<float*>(y)[idx] = v0;
    } else if constexpr (Mode == 2) {
        const float sc_w1 = f32_from_bf16(ws[r + out_rows]);
        const float v1 = acc1 * sc_x * sc_w1;
        reinterpret_cast<uint16_t*>(y)[idx] = bf16_from_f32((v0 / (1.0f + expf(-v0))) * v1);
    } else if constexpr (Mode == 3) {
        const float loc = routed ? routed[idx] : 0.0f;
        reinterpret_cast<float*>(y)[idx] = fmaf(beta[t], v0, loc);
    }
}


using fp8_v2i32 = int __attribute__((ext_vector_type(2)));
using fp8_v8f32 = float __attribute__((ext_vector_type(8)));

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
__device__ __forceinline__ uint16_t fp8_e4m3_to_f16_bits(uint8_t b) {
    const uint32_t s = (uint32_t(b) & 0x80u) << 8;
    const uint32_t em = uint32_t(b) & 0x7Fu;
    if (em >= 8u) {
        return static_cast<uint16_t>(s | (em == 0x7Fu ? 0x7E00u : ((em << 7) + 0x2000u)));
    }
    const uint32_t tbl = (em & 4u) ? 0x23222120u : 0x1E1C1800u;
    return static_cast<uint16_t>(s | (((tbl >> ((em & 3u) << 3)) & 0xFFu) << 8));
}
__device__ __forceinline__ void fp8_e4m3x16_to_f16x16(uint4 v, uint16_t* dst) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    uint32_t out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t x = w[i];
        const uint16_t h0 = fp8_e4m3_to_f16_bits(static_cast<uint8_t>(x & 0xFFu));
        const uint16_t h1 = fp8_e4m3_to_f16_bits(static_cast<uint8_t>((x >> 8) & 0xFFu));
        const uint16_t h2 = fp8_e4m3_to_f16_bits(static_cast<uint8_t>((x >> 16) & 0xFFu));
        const uint16_t h3 = fp8_e4m3_to_f16_bits(static_cast<uint8_t>((x >> 24) & 0xFFu));
        out[2 * i]     = uint32_t(h0) | (uint32_t(h1) << 16);
        out[2 * i + 1] = uint32_t(h2) | (uint32_t(h3) << 16);
    }
    *reinterpret_cast<uint4*>(dst)     = make_uint4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(out[4], out[5], out[6], out[7]);
}
#endif

static __device__ __forceinline__ void lds_barrier_fp8_gfx11() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
#else
    __syncthreads();
#endif
}

#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ void lds_sync_fp8_gfx12() {
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" ::: "memory");
}
#endif

// Native RDNA4 (gfx12) 128x128x64 (Mode 0/1/3) and 128x64-pair x 64 (Mode 2 SwiGLU) double-buffered
// FP8 WMMA kernel: 256 threads (4x2 warps), 16 KiB XOR-swizzled LDS (4 WGs/CU, zero bank conflicts),
// LDS-only K-loop barriers, unbranched main K-loop, GROUP_N=8 L2 tile swizzle.
template <int Mode>
__global__ __launch_bounds__(256, 4) void fp8_a8_gemm_wmma_gfx12_kernel(
    const uint8_t* __restrict__ x, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ ws,
    int rows, int k, int tokens,
    void* __restrict__ y, const float* __restrict__ beta, const float* __restrict__ routed) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 128;
    constexpr int BN = (Mode == 2) ? 64 : 128;
    constexpr int BK = 64;
    constexpr int LDS_STRIDE = 64;
    constexpr int GROUP_N = 8;

    const int out_rows = (Mode == 2) ? (rows / 2) : rows;
    const int tiles_n = (int) gridDim.x;
    const int tiles_m = (int) gridDim.y;
    const int linear_id = (int) blockIdx.y * tiles_n + (int) blockIdx.x;
    const int group_size = tiles_m * GROUP_N;
    const int group_id = linear_id / group_size;
    const int first_n = group_id * GROUP_N;
    const int group_n = min(tiles_n - first_n, GROUP_N);
    const int in_group = linear_id % group_size;
    const int tile_m = in_group / group_n;
    const int tile_n = first_n + (in_group % group_n);

    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    alignas(16) __shared__ uint8_t sa[128][LDS_STRIDE];
    alignas(16) __shared__ uint8_t sw[128][LDS_STRIDE];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    const int load_r0 = tid >> 2;        // 0..63
    const int load_c  = (tid & 3) * 16;  // 0, 16, 32, 48

    const bool full_m = (m0 + BM <= tokens);
    const bool full_n = (n0 + BN <= out_rows);
    const bool full_tile = full_m && full_n;

    const uint8_t* x_base0 = x + (int64_t) (m0 + load_r0) * k + load_c;
    const uint8_t* x_base1 = x_base0 + (int64_t) 64 * k;
    const uint8_t* w_base0 = w + (int64_t) (n0 + load_r0) * k + load_c;
    const uint8_t* w_base1 = (Mode == 2)
        ? (w + (int64_t) (n0 + load_r0 + out_rows) * k + load_c)
        : (w_base0 + (int64_t) 64 * k);

    const int swz_ld = ((load_r0 >> 1) & 7) * 8;
    const int lc0 = load_c ^ swz_ld;
    const int lc1 = (load_c + 8) ^ swz_ld;
    auto store_tile = [&](const uint4& rx0, const uint4& rx1, const uint4& rw0, const uint4& rw1) {
        *reinterpret_cast<uint2*>(&sa[load_r0     ][lc0]) = make_uint2(rx0.x, rx0.y);
        *reinterpret_cast<uint2*>(&sa[load_r0     ][lc1]) = make_uint2(rx0.z, rx0.w);
        *reinterpret_cast<uint2*>(&sa[load_r0 + 64][lc0]) = make_uint2(rx1.x, rx1.y);
        *reinterpret_cast<uint2*>(&sa[load_r0 + 64][lc1]) = make_uint2(rx1.z, rx1.w);
        *reinterpret_cast<uint2*>(&sw[load_r0     ][lc0]) = make_uint2(rw0.x, rw0.y);
        *reinterpret_cast<uint2*>(&sw[load_r0     ][lc1]) = make_uint2(rw0.z, rw0.w);
        *reinterpret_cast<uint2*>(&sw[load_r0 + 64][lc0]) = make_uint2(rw1.x, rw1.y);
        *reinterpret_cast<uint2*>(&sw[load_r0 + 64][lc1]) = make_uint2(rw1.z, rw1.w);
    };

    auto prefetch_edge = [&](int k0, uint4& rx0, uint4& rx1, uint4& rw0, uint4& rw1) {
        const bool k_ok = (k0 + load_c < k);
        const int gt0 = m0 + load_r0;
        const int gt1 = gt0 + 64;
        rx0 = (gt0 < tokens && k_ok) ? *reinterpret_cast<const uint4*>(x_base0 + k0) : make_uint4(0, 0, 0, 0);
        rx1 = (gt1 < tokens && k_ok) ? *reinterpret_cast<const uint4*>(x_base1 + k0) : make_uint4(0, 0, 0, 0);
        if constexpr (Mode == 2) {
            const bool gr_ok = (n0 + load_r0 < out_rows) && k_ok;
            rw0 = gr_ok ? *reinterpret_cast<const uint4*>(w_base0 + k0) : make_uint4(0, 0, 0, 0);
            rw1 = gr_ok ? *reinterpret_cast<const uint4*>(w_base1 + k0) : make_uint4(0, 0, 0, 0);
        } else {
            const int gr0 = n0 + load_r0;
            const int gr1 = gr0 + 64;
            rw0 = (gr0 < out_rows && k_ok) ? *reinterpret_cast<const uint4*>(w_base0 + k0) : make_uint4(0, 0, 0, 0);
            rw1 = (gr1 < out_rows && k_ok) ? *reinterpret_cast<const uint4*>(w_base1 + k0) : make_uint4(0, 0, 0, 0);
        }
    };

    const int wm = warp >> 1;  // 0..3 -> 32 M-rows each
    const int wn = warp & 1;   // 0..1 -> 64 N-cols each (or 32 gate+32 up pairs for Mode 2)

    fp8_v8f32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int swz_rd = ((l_row >> 1) & 7) * 8;
    auto compute_stage = [&]() {
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const int col = (ks + l_hk) ^ swz_rd;
            const fp8_v2i32 a0 = *reinterpret_cast<const fp8_v2i32*>(&sa[wm * 32 + 0  + l_row][col]);
            const fp8_v2i32 a1 = *reinterpret_cast<const fp8_v2i32*>(&sa[wm * 32 + 16 + l_row][col]);
            fp8_v2i32 b[4];
            if constexpr (Mode == 2) {
                // b[0..1] = gate (sw[wn*32..wn*32+31]), b[2..3] = up (sw[64+wn*32..64+wn*32+31])
                b[0] = *reinterpret_cast<const fp8_v2i32*>(&sw[wn * 32 + 0  + l_row][col]);
                b[1] = *reinterpret_cast<const fp8_v2i32*>(&sw[wn * 32 + 16 + l_row][col]);
                b[2] = *reinterpret_cast<const fp8_v2i32*>(&sw[64 + wn * 32 + 0  + l_row][col]);
                b[3] = *reinterpret_cast<const fp8_v2i32*>(&sw[64 + wn * 32 + 16 + l_row][col]);
            } else {
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    b[nj] = *reinterpret_cast<const fp8_v2i32*>(&sw[wn * 64 + nj * 16 + l_row][col]);
                }
            }
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                acc[0][nj] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b[nj], acc[0][nj]);
                acc[1][nj] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b[nj], acc[1][nj]);
            }
        }
    };

    const int n_tiles_k = (k + BK - 1) / BK;
    if (n_tiles_k > 0) {
        uint4 rx0, rx1, rw0, rw1;
        if (full_tile && (k & 63) == 0) {
            rx0 = *reinterpret_cast<const uint4*>(x_base0);
            rx1 = *reinterpret_cast<const uint4*>(x_base1);
            rw0 = *reinterpret_cast<const uint4*>(w_base0);
            rw1 = *reinterpret_cast<const uint4*>(w_base1);
            for (int kt = 1; kt < n_tiles_k; ++kt) {
                store_tile(rx0, rx1, rw0, rw1);
                lds_sync_fp8_gfx12();
                const int k0 = kt * BK;
                rx0 = *reinterpret_cast<const uint4*>(x_base0 + k0);
                rx1 = *reinterpret_cast<const uint4*>(x_base1 + k0);
                rw0 = *reinterpret_cast<const uint4*>(w_base0 + k0);
                rw1 = *reinterpret_cast<const uint4*>(w_base1 + k0);
                compute_stage();
                lds_sync_fp8_gfx12();
            }
            store_tile(rx0, rx1, rw0, rw1);
            lds_sync_fp8_gfx12();
            compute_stage();
        } else {
            prefetch_edge(0, rx0, rx1, rw0, rw1);
            for (int kt = 1; kt < n_tiles_k; ++kt) {
                store_tile(rx0, rx1, rw0, rw1);
                lds_sync_fp8_gfx12();
                prefetch_edge(kt * BK, rx0, rx1, rw0, rw1);
                compute_stage();
                lds_sync_fp8_gfx12();
            }
            store_tile(rx0, rx1, rw0, rw1);
            lds_sync_fp8_gfx12();
            compute_stage();
        }
    }

    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;

    if constexpr (Mode == 2) {
        int gr_c[2];
        float sw_g[2], sw_u[2];
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            gr_c[nj] = n0 + wn * 32 + nj * 16 + d_col;
            sw_g[nj] = (gr_c[nj] < out_rows) ? f32_from_bf16(ws[gr_c[nj]]) : 0.0f;
            sw_u[nj] = (gr_c[nj] < out_rows) ? f32_from_bf16(ws[gr_c[nj] + out_rows]) : 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gt = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (gt >= tokens) continue;
                const float sc_x = xs[gt];
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const int gr = gr_c[nj];
                    if (gr < out_rows) {
                        const float v0 = acc[mi][nj][i] * sc_x * sw_g[nj];
                        const float v1 = acc[mi][nj + 2][i] * sc_x * sw_u[nj];
                        reinterpret_cast<uint16_t*>(y)[(int64_t) gt * out_rows + gr] =
                            bf16_from_f32((v0 / (1.0f + expf(-v0))) * v1);
                    }
                }
            }
        }
    } else {
        int gr_c[4];
        float sc_w[4];
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            gr_c[nj] = n0 + wn * 64 + nj * 16 + d_col;
            sc_w[nj] = (gr_c[nj] < out_rows) ? f32_from_bf16(ws[gr_c[nj]]) : 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gt = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (gt >= tokens) continue;
                const float sc_x = xs[gt];
                const float bt = (Mode == 3) ? beta[gt] : 0.0f;
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const int gr = gr_c[nj];
                    if (gr < out_rows) {
                        const float v0 = acc[mi][nj][i] * sc_x * sc_w[nj];
                        const int64_t idx = (int64_t) gt * out_rows + gr;
                        if constexpr (Mode == 0) {
                            reinterpret_cast<uint16_t*>(y)[idx] = bf16_from_f32(v0);
                        } else if constexpr (Mode == 1) {
                            reinterpret_cast<float*>(y)[idx] = v0;
                        } else if constexpr (Mode == 3) {
                            const float loc = routed ? routed[idx] : 0.0f;
                            reinterpret_cast<float*>(y)[idx] = fmaf(bt, v0, loc);
                        }
                    }
                }
            }
        }
    }
#endif
}

bool fp8_is_gfx12() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        (void) cudaGetDevice(&dev);
        cudaDeviceProp prop{};
        cached = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major == 12) ? 1 : 0;
    }
    return cached != 0;
}

static bool fp8_is_gfx11() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        (void) cudaGetDevice(&dev);
        cudaDeviceProp prop{};
        cached = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major == 11) ? 1 : 0;
    }
    return cached != 0;
}

static bool fp8_has_wmma() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cached = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && (prop.major == 11 || prop.major == 12 || (prop.major == 10 && prop.minor >= 3))) ? 1 : 0;
    return cached != 0;
}

template <int Mode>
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(BASALT_HIP_GFX103)
__global__ __launch_bounds__(128) void fp8_a8_gemm_wmma_kernel(
#else
__global__ __launch_bounds__(256, 2) void fp8_a8_gemm_wmma_kernel(
#endif
    const uint8_t* __restrict__ x, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ ws,
    int rows, int k, int tokens,
    void* __restrict__ y, const float* __restrict__ beta, const float* __restrict__ routed) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int out_rows = (Mode == 2) ? (rows / 2) : rows;
    const int m0 = (int) blockIdx.y * 64;
    const int n0 = (int) blockIdx.x * ((Mode == 2) ? 32 : 64);

    alignas(16) __shared__ uint8_t sa[64][72];
    alignas(16) __shared__ uint8_t sw[64][72];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    const int load_r0 = tid >> 2;
    const int load_c  = (tid & 3) * 16;

    if constexpr (Mode == 2) {
        // 4 warps along M (16 rows each), 32 gate rows in sw[0..31], 32 up rows in sw[32..63].
        fp8_v8f32 acc_g0 = {0,0,0,0,0,0,0,0}, acc_g1 = {0,0,0,0,0,0,0,0};
        fp8_v8f32 acc_u0 = {0,0,0,0,0,0,0,0}, acc_u1 = {0,0,0,0,0,0,0,0};
        for (int k0 = 0; k0 < k; k0 += 64) {
            const bool k_ok = (k0 + load_c < k);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int lr = load_r0 + p * 32;
                const int gt = m0 + lr;
                uint4 vx = {0, 0, 0, 0};
                if (gt < tokens && k_ok) {
                    vx = *reinterpret_cast<const uint4*>(x + (int64_t) gt * k + k0 + load_c);
                }
                *reinterpret_cast<uint4*>(&sa[lr][load_c]) = vx;

                const int gr = (p == 0) ? (n0 + load_r0) : (n0 + load_r0 + out_rows);
                const int gr_ok = (n0 + load_r0 < out_rows);
                uint4 vw = {0, 0, 0, 0};
                if (gr_ok && k_ok) {
                    vw = *reinterpret_cast<const uint4*>(w + (int64_t) gr * k + k0 + load_c);
                }
                *reinterpret_cast<uint4*>(&sw[lr][load_c]) = vw;
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const fp8_v2i32 a0  = *reinterpret_cast<const fp8_v2i32*>(&sa[warp * 16 + l_row][ks + l_hk]);
                const fp8_v2i32 bg0 = *reinterpret_cast<const fp8_v2i32*>(&sw[0  + l_row][ks + l_hk]);
                const fp8_v2i32 bg1 = *reinterpret_cast<const fp8_v2i32*>(&sw[16 + l_row][ks + l_hk]);
                const fp8_v2i32 bu0 = *reinterpret_cast<const fp8_v2i32*>(&sw[32 + l_row][ks + l_hk]);
                const fp8_v2i32 bu1 = *reinterpret_cast<const fp8_v2i32*>(&sw[48 + l_row][ks + l_hk]);
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg0, acc_g0);
                acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg1, acc_g1);
                acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu0, acc_u0);
                acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu1, acc_u1);
            }
            __syncthreads();
        }
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
        const int r0 = n0 + d_col, r1 = n0 + 16 + d_col;
        const float sw_g0 = (r0 < out_rows) ? f32_from_bf16(ws[r0]) : 0.0f;
        const float sw_u0 = (r0 < out_rows) ? f32_from_bf16(ws[r0 + out_rows]) : 0.0f;
        const float sw_g1 = (r1 < out_rows) ? f32_from_bf16(ws[r1]) : 0.0f;
        const float sw_u1 = (r1 < out_rows) ? f32_from_bf16(ws[r1 + out_rows]) : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gt = m0 + warp * 16 + d_r0 + i;
            if (gt >= tokens) continue;
            const float sc_x = xs[gt];
            if (r0 < out_rows) {
                const float v0 = acc_g0[i] * sc_x * sw_g0;
                const float v1 = acc_u0[i] * sc_x * sw_u0;
                reinterpret_cast<uint16_t*>(y)[(int64_t) gt * out_rows + r0] =
                    bf16_from_f32((v0 / (1.0f + expf(-v0))) * v1);
            }
            if (r1 < out_rows) {
                const float v0 = acc_g1[i] * sc_x * sw_g1;
                const float v1 = acc_u1[i] * sc_x * sw_u1;
                reinterpret_cast<uint16_t*>(y)[(int64_t) gt * out_rows + r1] =
                    bf16_from_f32((v0 / (1.0f + expf(-v0))) * v1);
            }
        }
    } else {
        const int wm = warp >> 1;
        const int wn = warp & 1;
        fp8_v8f32 acc[2][2] = {
            { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
            { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
        };
        for (int k0 = 0; k0 < k; k0 += 64) {
            const bool k_ok = (k0 + load_c < k);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int lr = load_r0 + p * 32;
                const int gt = m0 + lr;
                uint4 vx = {0, 0, 0, 0};
                if (gt < tokens && k_ok) {
                    vx = *reinterpret_cast<const uint4*>(x + (int64_t) gt * k + k0 + load_c);
                }
                *reinterpret_cast<uint4*>(&sa[lr][load_c]) = vx;

                const int gr = n0 + lr;
                uint4 vw = {0, 0, 0, 0};
                if (gr < out_rows && k_ok) {
                    vw = *reinterpret_cast<const uint4*>(w + (int64_t) gr * k + k0 + load_c);
                }
                *reinterpret_cast<uint4*>(&sw[lr][load_c]) = vw;
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const fp8_v2i32 a0 = *reinterpret_cast<const fp8_v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                const fp8_v2i32 a1 = *reinterpret_cast<const fp8_v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
                const fp8_v2i32 b0 = *reinterpret_cast<const fp8_v2i32*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
                const fp8_v2i32 b1 = *reinterpret_cast<const fp8_v2i32*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, acc[1][1]);
            }
            __syncthreads();
        }
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
        float sc_w[2];
        int gr_c[2];
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            gr_c[nj] = n0 + wn * 32 + nj * 16 + d_col;
            sc_w[nj] = (gr_c[nj] < out_rows) ? f32_from_bf16(ws[gr_c[nj]]) : 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gt = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (gt >= tokens) continue;
                const float sc_x = xs[gt];
                const float bt = (Mode == 3) ? beta[gt] : 0.0f;
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const int gr = gr_c[nj];
                    if (gr < out_rows) {
                        const float v0 = acc[mi][nj][i] * sc_x * sc_w[nj];
                        const int64_t idx = (int64_t) gt * out_rows + gr;
                        if constexpr (Mode == 0) {
                            reinterpret_cast<uint16_t*>(y)[idx] = bf16_from_f32(v0);
                        } else if constexpr (Mode == 1) {
                            reinterpret_cast<float*>(y)[idx] = v0;
                        } else if constexpr (Mode == 3) {
                            const float loc = routed ? routed[idx] : 0.0f;
                            reinterpret_cast<float*>(y)[idx] = fmaf(bt, v0, loc);
                        }
                    }
                }
            }
        }
    }
#elif defined(BASALT_HIP_GFX103)
    using fp8_v2f16 = _Float16 __attribute__((ext_vector_type(2)));
    const int out_rows = (Mode == 2) ? (rows / 2) : rows;
    const int m0 = (int) blockIdx.y * 64;
    const int n0 = (int) blockIdx.x * ((Mode == 2) ? 32 : 64);

    alignas(8) __shared__ _Float16 sa[64][36];
    alignas(8) __shared__ _Float16 sw[64][36];
    __shared__ uint16_t s_e4m3_f16[256];

    const int tid = (int) threadIdx.x;
    s_e4m3_f16[tid]       = fp8_e4m3_to_f16_bits(static_cast<uint8_t>(tid));
    s_e4m3_f16[tid + 128] = fp8_e4m3_to_f16_bits(static_cast<uint8_t>(tid + 128));
    __syncthreads();
    auto lut_unpack = [&](uint4 v, uint16_t* dst) {
        const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
        uint32_t out[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = wv[i];
            const uint32_t h0 = s_e4m3_f16[q & 0xFFu];
            const uint32_t h1 = s_e4m3_f16[(q >> 8) & 0xFFu];
            const uint32_t h2 = s_e4m3_f16[(q >> 16) & 0xFFu];
            const uint32_t h3 = s_e4m3_f16[(q >> 24) & 0xFFu];
            out[2 * i]     = h0 | (h1 << 16);
            out[2 * i + 1] = h2 | (h3 << 16);
        }
        reinterpret_cast<uint2*>(dst)[0] = make_uint2(out[0], out[1]);
        reinterpret_cast<uint2*>(dst)[1] = make_uint2(out[2], out[3]);
        reinterpret_cast<uint2*>(dst)[2] = make_uint2(out[4], out[5]);
        reinterpret_cast<uint2*>(dst)[3] = make_uint2(out[6], out[7]);
    };

    const int ty = tid >> 4;   // 0..7
    const int tx = tid & 15;   // 0..15
    const int load_r = tid >> 1;
    const int load_c = (tid & 1) * 16;

    if constexpr (Mode == 2) {
        float acc_g[8][2] = {};
        float acc_u[8][2] = {};
        const int gt = m0 + load_r;
        const int gr = (load_r < 32) ? (n0 + load_r) : (n0 + (load_r - 32) + out_rows);
        const bool gr_ok = (n0 + (load_r & 31) < out_rows);
        auto load_tile = [&](int k0, uint4& vx, uint4& vw) {
            const bool k_ok = (k0 + load_c < k);
            vx = (gt < tokens && k_ok) ? *reinterpret_cast<const uint4*>(x + (int64_t) gt * k + k0 + load_c)
                                       : make_uint4(0u, 0u, 0u, 0u);
            vw = (gr_ok && k_ok) ? *reinterpret_cast<const uint4*>(w + (int64_t) gr * k + k0 + load_c)
                                 : make_uint4(0u, 0u, 0u, 0u);
        };
        uint4 vx, vw;
        if (k > 0) load_tile(0, vx, vw);
        for (int k0 = 0; k0 < k; k0 += 32) {
            lut_unpack(vx, reinterpret_cast<uint16_t*>(&sa[load_r][load_c]));
            lut_unpack(vw, reinterpret_cast<uint16_t*>(&sw[load_r][load_c]));
            __syncthreads();
            if (k0 + 32 < k) load_tile(k0 + 32, vx, vw);
#pragma unroll
            for (int ks = 0; ks < 32; ks += 4) {
                uint2 a[8];
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    a[mi] = *reinterpret_cast<const uint2*>(&sa[ty * 8 + mi][ks]);
                }
                const uint2 bg0 = *reinterpret_cast<const uint2*>(&sw[tx     ][ks]);
                const uint2 bg1 = *reinterpret_cast<const uint2*>(&sw[tx + 16][ks]);
                const uint2 bu0 = *reinterpret_cast<const uint2*>(&sw[tx + 32][ks]);
                const uint2 bu1 = *reinterpret_cast<const uint2*>(&sw[tx + 48][ks]);
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    acc_g[mi][0] = __builtin_amdgcn_fdot2(*reinterpret_cast<const fp8_v2f16*>(&a[mi].x), *reinterpret_cast<const fp8_v2f16*>(&bg0.x), acc_g[mi][0], false);
                    acc_g[mi][0] = __builtin_amdgcn_fdot2(*reinterpret_cast<const fp8_v2f16*>(&a[mi].y), *reinterpret_cast<const fp8_v2f16*>(&bg0.y), acc_g[mi][0], false);
                    acc_g[mi][1] = __builtin_amdgcn_fdot2(*reinterpret_cast<const fp8_v2f16*>(&a[mi].x), *reinterpret_cast<const fp8_v2f16*>(&bg1.x), acc_g[mi][1], false);
                    acc_g[mi][1] = __builtin_amdgcn_fdot2(*reinterpret_cast<const fp8_v2f16*>(&a[mi].y), *reinterpret_cast<const fp8_v2f16*>(&bg1.y), acc_g[mi][1], false);
                    acc_u[mi][0] = __builtin_amdgcn_fdot2(*reinterpret_cast<const fp8_v2f16*>(&a[mi].x), *reinterpret_cast<const fp8_v2f16*>(&bu0.x), acc_u[mi][0], false);
                    acc_u[mi][0] = __builtin_amdgcn_fdot2(*reinterpret_cast<const fp8_v2f16*>(&a[mi].y), *reinterpret_cast<const fp8_v2f16*>(&bu0.y), acc_u[mi][0], false);
                    acc_u[mi][1] = __builtin_amdgcn_fdot2(*reinterpret_cast<const fp8_v2f16*>(&a[mi].x), *reinterpret_cast<const fp8_v2f16*>(&bu1.x), acc_u[mi][1], false);
                    acc_u[mi][1] = __builtin_amdgcn_fdot2(*reinterpret_cast<const fp8_v2f16*>(&a[mi].y), *reinterpret_cast<const fp8_v2f16*>(&bu1.y), acc_u[mi][1], false);
                }
            }
            __syncthreads();
        }
        const int r0 = n0 + tx, r1 = n0 + 16 + tx;
        const float sw_g0 = (r0 < out_rows) ? f32_from_bf16(ws[r0]) : 0.0f;
        const float sw_u0 = (r0 < out_rows) ? f32_from_bf16(ws[r0 + out_rows]) : 0.0f;
        const float sw_g1 = (r1 < out_rows) ? f32_from_bf16(ws[r1]) : 0.0f;
        const float sw_u1 = (r1 < out_rows) ? f32_from_bf16(ws[r1 + out_rows]) : 0.0f;
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int gt_o = m0 + ty * 8 + mi;
            if (gt_o >= tokens) continue;
            const float sc_x = xs[gt_o];
            if (r0 < out_rows) {
                const float v0 = acc_g[mi][0] * sc_x * sw_g0;
                const float v1 = acc_u[mi][0] * sc_x * sw_u0;
                reinterpret_cast<uint16_t*>(y)[(int64_t) gt_o * out_rows + r0] =
                    bf16_from_f32((v0 / (1.0f + expf(-v0))) * v1);
            }
            if (r1 < out_rows) {
                const float v0 = acc_g[mi][1] * sc_x * sw_g1;
                const float v1 = acc_u[mi][1] * sc_x * sw_u1;
                reinterpret_cast<uint16_t*>(y)[(int64_t) gt_o * out_rows + r1] =
                    bf16_from_f32((v0 / (1.0f + expf(-v0))) * v1);
            }
        }
    } else {
        float acc[8][4] = {};
        const int gt = m0 + load_r;
        const int gr = n0 + load_r;
        auto load_tile = [&](int k0, uint4& vx, uint4& vw) {
            const bool k_ok = (k0 + load_c < k);
            vx = (gt < tokens && k_ok) ? *reinterpret_cast<const uint4*>(x + (int64_t) gt * k + k0 + load_c)
                                       : make_uint4(0u, 0u, 0u, 0u);
            vw = (gr < out_rows && k_ok) ? *reinterpret_cast<const uint4*>(w + (int64_t) gr * k + k0 + load_c)
                                         : make_uint4(0u, 0u, 0u, 0u);
        };
        uint4 vx, vw;
        if (k > 0) load_tile(0, vx, vw);
        for (int k0 = 0; k0 < k; k0 += 32) {
            lut_unpack(vx, reinterpret_cast<uint16_t*>(&sa[load_r][load_c]));
            lut_unpack(vw, reinterpret_cast<uint16_t*>(&sw[load_r][load_c]));
            __syncthreads();
            if (k0 + 32 < k) load_tile(k0 + 32, vx, vw);
#pragma unroll
            for (int ks = 0; ks < 32; ks += 4) {
                uint2 a[8];
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    a[mi] = *reinterpret_cast<const uint2*>(&sa[ty * 8 + mi][ks]);
                }
                uint2 b[4];
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    b[nj] = *reinterpret_cast<const uint2*>(&sw[tx + 16 * nj][ks]);
                }
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        acc[mi][nj] = __builtin_amdgcn_fdot2(*reinterpret_cast<const fp8_v2f16*>(&a[mi].x), *reinterpret_cast<const fp8_v2f16*>(&b[nj].x), acc[mi][nj], false);
                        acc[mi][nj] = __builtin_amdgcn_fdot2(*reinterpret_cast<const fp8_v2f16*>(&a[mi].y), *reinterpret_cast<const fp8_v2f16*>(&b[nj].y), acc[mi][nj], false);
                    }
                }
            }
            __syncthreads();
        }
        float sc_w[4];
        int gr_c[4];
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            gr_c[nj] = n0 + tx + 16 * nj;
            sc_w[nj] = (gr_c[nj] < out_rows) ? f32_from_bf16(ws[gr_c[nj]]) : 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int gt_o = m0 + ty * 8 + mi;
            if (gt_o >= tokens) continue;
            const float sc_x = xs[gt_o];
            const float bt = (Mode == 3) ? beta[gt_o] : 0.0f;
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int gr_o = gr_c[nj];
                if (gr_o < out_rows) {
                    const float v0 = acc[mi][nj] * sc_x * sc_w[nj];
                    const int64_t idx = (int64_t) gt_o * out_rows + gr_o;
                    if constexpr (Mode == 0) {
                        reinterpret_cast<uint16_t*>(y)[idx] = bf16_from_f32(v0);
                    } else if constexpr (Mode == 1) {
                        reinterpret_cast<float*>(y)[idx] = v0;
                    } else if constexpr (Mode == 3) {
                        const float loc = routed ? routed[idx] : 0.0f;
                        reinterpret_cast<float*>(y)[idx] = fmaf(bt, v0, loc);
                    }
                }
            }
        }
    }
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    using fp8_v16f16 = _Float16 __attribute__((ext_vector_type(16)));
    const int out_rows = (Mode == 2) ? (rows / 2) : rows;
    const int m0 = (int) blockIdx.y * 64;
    const int n0 = (int) blockIdx.x * ((Mode == 2) ? 32 : 64);

    alignas(16) __shared__ _Float16 sa[64][72];
    alignas(16) __shared__ _Float16 sw[64][72];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int d_half = lane >> 4;

    const int load_r = tid >> 2;
    const int load_c = (tid & 3) * 16;

    if constexpr (Mode == 2) {
        fp8_v8f32 acc_g = {0,0,0,0,0,0,0,0};
        fp8_v8f32 acc_u = {0,0,0,0,0,0,0,0};
        const int gt = m0 + load_r;
        const int gr = (load_r < 32) ? (n0 + load_r) : (n0 + (load_r - 32) + out_rows);
        const bool gr_ok = (n0 + (load_r & 31) < out_rows);
        auto load_tile = [&](int k0, uint4& vx, uint4& vw) {
            const bool k_ok = (k0 + load_c < k);
            vx = (gt < tokens && k_ok) ? *reinterpret_cast<const uint4*>(x + (int64_t) gt * k + k0 + load_c)
                                       : make_uint4(0u, 0u, 0u, 0u);
            vw = (gr_ok && k_ok) ? *reinterpret_cast<const uint4*>(w + (int64_t) gr * k + k0 + load_c)
                                 : make_uint4(0u, 0u, 0u, 0u);
        };
        uint4 vx, vw;
        if (k > 0) load_tile(0, vx, vw);
        for (int k0 = 0; k0 < k; k0 += 64) {
            fp8_e4m3x16_to_f16x16(vx, reinterpret_cast<uint16_t*>(&sa[load_r][load_c]));
            fp8_e4m3x16_to_f16x16(vw, reinterpret_cast<uint16_t*>(&sw[load_r][load_c]));
            lds_barrier_fp8_gfx11();
            if (k0 + 64 < k) load_tile(k0 + 64, vx, vw);
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(1);
#endif
            const int wm = warp & 3;
            const int wn = warp >> 2;
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const fp8_v16f16 a0 = *reinterpret_cast<const fp8_v16f16*>(&sa[wm * 16 + l_row][ks]);
                const fp8_v16f16 bg = *reinterpret_cast<const fp8_v16f16*>(&sw[wn * 16 + l_row][ks]);
                const fp8_v16f16 bu = *reinterpret_cast<const fp8_v16f16*>(&sw[32 + wn * 16 + l_row][ks]);
                acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, acc_g);
                acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, acc_u);
            }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(0);
#endif
            lds_barrier_fp8_gfx11();
        }
        const int wm = warp & 3;
        const int wn = warp >> 2;
        const int row_out = n0 + wn * 16 + l_row;
        const float sw_g = (row_out < out_rows) ? f32_from_bf16(ws[row_out]) : 0.0f;
        const float sw_u = (row_out < out_rows) ? f32_from_bf16(ws[row_out + out_rows]) : 0.0f;
        if (row_out < out_rows) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gt_o = m0 + wm * 16 + d_half + 2 * i;
                if (gt_o >= tokens) continue;
                const float sc_x = xs[gt_o];
                const float v0 = acc_g[i] * sc_x * sw_g;
                const float v1 = acc_u[i] * sc_x * sw_u;
                reinterpret_cast<uint16_t*>(y)[(int64_t) gt_o * out_rows + row_out] =
                    bf16_from_f32((v0 / (1.0f + expf(-v0))) * v1);
            }
        }
    } else {
        fp8_v8f32 acc0 = {0,0,0,0,0,0,0,0};
        fp8_v8f32 acc1 = {0,0,0,0,0,0,0,0};
        const int gt = m0 + load_r;
        const int gr = n0 + load_r;
        auto load_tile = [&](int k0, uint4& vx, uint4& vw) {
            const bool k_ok = (k0 + load_c < k);
            vx = (gt < tokens && k_ok) ? *reinterpret_cast<const uint4*>(x + (int64_t) gt * k + k0 + load_c)
                                       : make_uint4(0u, 0u, 0u, 0u);
            vw = (gr < out_rows && k_ok) ? *reinterpret_cast<const uint4*>(w + (int64_t) gr * k + k0 + load_c)
                                         : make_uint4(0u, 0u, 0u, 0u);
        };
        uint4 vx, vw;
        if (k > 0) load_tile(0, vx, vw);
        for (int k0 = 0; k0 < k; k0 += 64) {
            fp8_e4m3x16_to_f16x16(vx, reinterpret_cast<uint16_t*>(&sa[load_r][load_c]));
            fp8_e4m3x16_to_f16x16(vw, reinterpret_cast<uint16_t*>(&sw[load_r][load_c]));
            lds_barrier_fp8_gfx11();
            if (k0 + 64 < k) load_tile(k0 + 64, vx, vw);
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(1);
#endif
            const int wm = warp & 3;
            const int wn = warp >> 2;
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const fp8_v16f16 a0 = *reinterpret_cast<const fp8_v16f16*>(&sa[wm * 16 + l_row][ks]);
                const fp8_v16f16 b0 = *reinterpret_cast<const fp8_v16f16*>(&sw[wn * 32 + 0  + l_row][ks]);
                const fp8_v16f16 b1 = *reinterpret_cast<const fp8_v16f16*>(&sw[wn * 32 + 16 + l_row][ks]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc1);
            }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
            __builtin_amdgcn_s_setprio(0);
#endif
            lds_barrier_fp8_gfx11();
        }
        const int wm = warp & 3;
        const int wn = warp >> 2;
        const int gr_c0 = n0 + wn * 32 + l_row;
        const int gr_c1 = gr_c0 + 16;
        const float sc_w0 = (gr_c0 < out_rows) ? f32_from_bf16(ws[gr_c0]) : 0.0f;
        const float sc_w1 = (gr_c1 < out_rows) ? f32_from_bf16(ws[gr_c1]) : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gt_o = m0 + wm * 16 + d_half + 2 * i;
            if (gt_o >= tokens) continue;
            const float sc_x = xs[gt_o];
            const float bt = (Mode == 3) ? beta[gt_o] : 0.0f;
            if (gr_c0 < out_rows) {
                const float v0 = acc0[i] * sc_x * sc_w0;
                const int64_t idx = (int64_t) gt_o * out_rows + gr_c0;
                if constexpr (Mode == 0) {
                    reinterpret_cast<uint16_t*>(y)[idx] = bf16_from_f32(v0);
                } else if constexpr (Mode == 1) {
                    reinterpret_cast<float*>(y)[idx] = v0;
                } else if constexpr (Mode == 3) {
                    const float loc = routed ? routed[idx] : 0.0f;
                    reinterpret_cast<float*>(y)[idx] = fmaf(bt, v0, loc);
                }
            }
            if (gr_c1 < out_rows) {
                const float v0 = acc1[i] * sc_x * sc_w1;
                const int64_t idx = (int64_t) gt_o * out_rows + gr_c1;
                if constexpr (Mode == 0) {
                    reinterpret_cast<uint16_t*>(y)[idx] = bf16_from_f32(v0);
                } else if constexpr (Mode == 1) {
                    reinterpret_cast<float*>(y)[idx] = v0;
                } else if constexpr (Mode == 3) {
                    const float loc = routed ? routed[idx] : 0.0f;
                    reinterpret_cast<float*>(y)[idx] = fmaf(bt, v0, loc);
                }
            }
        }
    }
#endif
}

template <int Mode>
__global__ __launch_bounds__(256, 3) void fp8_a8_gemm_wmma_gfx11_128_kernel(
    const uint8_t* __restrict__ x, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ ws,
    int rows, int k, int tokens,
    void* __restrict__ y, const float* __restrict__ beta, const float* __restrict__ routed) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    using fp8_v16f16 = _Float16 __attribute__((ext_vector_type(16)));
    const int tid = (int) threadIdx.x;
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
    const int m0 = (first_m + (in_grp % m_in_grp)) * 128;
    const int n0 = (in_grp / m_in_grp) * 128;

    alignas(16) __shared__ _Float16 sa[128][40];
    alignas(16) __shared__ _Float16 sw[128][40];
    __shared__ uint16_t s_e4m3_f16[256];
    s_e4m3_f16[tid] = fp8_e4m3_to_f16_bits(static_cast<uint8_t>(tid));
    lds_barrier_fp8_gfx11();
    auto lut_unpack = [&](uint4 v, uint16_t* dst) {
        const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
        uint32_t out[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = wv[i];
            const uint32_t h0 = s_e4m3_f16[q & 0xFFu];
            const uint32_t h1 = s_e4m3_f16[(q >> 8) & 0xFFu];
            const uint32_t h2 = s_e4m3_f16[(q >> 16) & 0xFFu];
            const uint32_t h3 = s_e4m3_f16[(q >> 24) & 0xFFu];
            out[2 * i]     = h0 | (h1 << 16);
            out[2 * i + 1] = h2 | (h3 << 16);
        }
        *reinterpret_cast<uint4*>(dst)     = make_uint4(out[0], out[1], out[2], out[3]);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(out[4], out[5], out[6], out[7]);
    };

    fp8_v8f32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int l_row = lane & 15;
    const int d_half = lane >> 4;
    const int load_r = tid >> 1;
    const int load_c = (tid & 1) * 16;

    const int gt = m0 + load_r;
    const int gr = n0 + load_r;
    const bool full_m = (m0 + 128 <= tokens);
    const bool full_n = (n0 + 128 <= rows);

    auto load_tile = [&](int k0, uint4& vx, uint4& vw) {
        const bool k_ok = (k0 + load_c < k);
        vx = ((full_m || gt < tokens) && k_ok)
            ? *reinterpret_cast<const uint4*>(x + (int64_t) gt * k + k0 + load_c)
            : make_uint4(0u, 0u, 0u, 0u);
        vw = ((full_n || gr < rows) && k_ok)
            ? *reinterpret_cast<const uint4*>(w + (int64_t) gr * k + k0 + load_c)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    uint4 vx, vw;
    if (k > 0) load_tile(0, vx, vw);
    for (int k0 = 0; k0 < k; k0 += 32) {
        lut_unpack(vx, reinterpret_cast<uint16_t*>(&sa[load_r][load_c]));
        lut_unpack(vw, reinterpret_cast<uint16_t*>(&sw[load_r][load_c]));
        lds_barrier_fp8_gfx11();
        if (k0 + 32 < k) load_tile(k0 + 32, vx, vw);
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(1);
#endif
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            fp8_v16f16 b[4];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                b[nj] = *reinterpret_cast<const fp8_v16f16*>(&sw[wn * 64 + nj * 16 + l_row][ks]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const fp8_v16f16 a_frag = *reinterpret_cast<const fp8_v16f16*>(&sa[wm * 32 + mi * 16 + l_row][ks]);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    acc[mi][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b[nj], acc[mi][nj]);
                }
            }
        }
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        __builtin_amdgcn_s_setprio(0);
#endif
        lds_barrier_fp8_gfx11();
    }

    float sc_w[4];
    int gr_c[4];
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        gr_c[nj] = n0 + wn * 64 + nj * 16 + l_row;
        sc_w[nj] = (gr_c[nj] < rows) ? f32_from_bf16(ws[gr_c[nj]]) : 0.0f;
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gt_o = m0 + wm * 32 + mi * 16 + d_half + 2 * i;
            if (gt_o >= tokens) continue;
            const float sc_x = xs[gt_o];
            const float bt = (Mode == 3) ? beta[gt_o] : 0.0f;
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int gr_o = gr_c[nj];
                if (gr_o < rows) {
                    const float v0 = acc[mi][nj][i] * sc_x * sc_w[nj];
                    const int64_t idx = (int64_t) gt_o * rows + gr_o;
                    if constexpr (Mode == 0) {
                        reinterpret_cast<uint16_t*>(y)[idx] = bf16_from_f32(v0);
                    } else if constexpr (Mode == 1) {
                        reinterpret_cast<float*>(y)[idx] = v0;
                    } else if constexpr (Mode == 3) {
                        const float loc = routed ? routed[idx] : 0.0f;
                        reinterpret_cast<float*>(y)[idx] = fmaf(bt, v0, loc);
                    }
                }
            }
        }
    }
#endif
}

void check_hip(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 32 != 0 || g.rows <= 0) {
        basalt::log::error("basalt", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}

}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_hip_kernel<__nv_bfloat16, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales);
    if (cudaGetLastError() != cudaSuccess) { basalt::log::error("basalt", "fp8_a8_quantize_bf16 failed"); std::abort(); }
}

void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_hip_kernel<float, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
    if (cudaGetLastError() != cudaSuccess) { basalt::log::error("basalt", "fp8_a8_quantize_f32 failed"); std::abort(); }
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check_hip(g);
    if (fp8_is_gfx12() && g.tokens >= 64 && g.rows >= 64) {
        const dim3 grid((g.rows + 127) / 128, (g.tokens + 127) / 128);
        fp8_a8_gemm_wmma_gfx12_kernel<0><<<grid, 256, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    } else if (fp8_is_gfx11() && g.tokens >= 64 && g.rows >= 64) {
        const dim3 grid((g.rows + 127) / 128, (g.tokens + 127) / 128);
        fp8_a8_gemm_wmma_gfx11_128_kernel<0><<<grid, 256, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    } else if (fp8_has_wmma()) {
        const dim3 grid((g.rows + 63) / 64, (g.tokens + 63) / 64);
        const int block = fp8_is_gfx11() ? 256 : 128;
        fp8_a8_gemm_wmma_kernel<0><<<grid, block, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    } else {
        const dim3 grid((g.rows + 15) / 16, (g.tokens + 15) / 16);
        fp8_a8_gemm_hip_kernel<0><<<grid, dim3(16, 16), 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    }
    if (cudaGetLastError() != cudaSuccess) { basalt::log::error("basalt", "fp8_a8_gemm_bf16 failed"); std::abort(); }
}

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check_hip(g);
    if (fp8_is_gfx12() && g.tokens >= 64 && g.rows >= 64) {
        const dim3 grid((g.rows + 127) / 128, (g.tokens + 127) / 128);
        fp8_a8_gemm_wmma_gfx12_kernel<1><<<grid, 256, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    } else if (fp8_is_gfx11() && g.tokens >= 64 && g.rows >= 64) {
        const dim3 grid((g.rows + 127) / 128, (g.tokens + 127) / 128);
        fp8_a8_gemm_wmma_gfx11_128_kernel<1><<<grid, 256, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    } else if (fp8_has_wmma()) {
        const dim3 grid((g.rows + 63) / 64, (g.tokens + 63) / 64);
        const int block = fp8_is_gfx11() ? 256 : 128;
        fp8_a8_gemm_wmma_kernel<1><<<grid, block, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    } else {
        const dim3 grid((g.rows + 15) / 16, (g.tokens + 15) / 16);
        fp8_a8_gemm_hip_kernel<1><<<grid, dim3(16, 16), 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    }
    if (cudaGetLastError() != cudaSuccess) { basalt::log::error("basalt", "fp8_a8_gemm_f32 failed"); std::abort(); }
}

void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check_hip(g);
    if (fp8_is_gfx12() && g.tokens >= 64 && (g.rows / 2) >= 64) {
        const dim3 grid((g.rows / 2 + 63) / 64, (g.tokens + 127) / 128);
        fp8_a8_gemm_wmma_gfx12_kernel<2><<<grid, 256, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    } else if (fp8_has_wmma()) {
        const dim3 grid((g.rows / 2 + 31) / 32, (g.tokens + 63) / 64);
        const int block = fp8_is_gfx11() ? 256 : 128;
        fp8_a8_gemm_wmma_kernel<2><<<grid, block, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    } else {
        const dim3 grid((g.rows / 2 + 15) / 16, (g.tokens + 15) / 16);
        fp8_a8_gemm_hip_kernel<2><<<grid, dim3(16, 16), 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    }
    if (cudaGetLastError() != cudaSuccess) { basalt::log::error("basalt", "fp8_a8_swiglu_bf16 failed"); std::abort(); }
}

void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream) {
    check_hip(g);
    if (fp8_is_gfx12() && g.tokens >= 64 && g.rows >= 64) {
        const dim3 grid((g.rows + 127) / 128, (g.tokens + 127) / 128);
        fp8_a8_gemm_wmma_gfx12_kernel<3><<<grid, 256, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, beta, routed);
    } else if (fp8_is_gfx11() && g.tokens >= 64 && g.rows >= 64) {
        const dim3 grid((g.rows + 127) / 128, (g.tokens + 127) / 128);
        fp8_a8_gemm_wmma_gfx11_128_kernel<3><<<grid, 256, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, beta, routed);
    } else if (fp8_has_wmma()) {
        const dim3 grid((g.rows + 63) / 64, (g.tokens + 63) / 64);
        const int block = fp8_is_gfx11() ? 256 : 128;
        fp8_a8_gemm_wmma_kernel<3><<<grid, block, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, beta, routed);
    } else {
        const dim3 grid((g.rows + 15) / 16, (g.tokens + 15) / 16);
        fp8_a8_gemm_hip_kernel<3><<<grid, dim3(16, 16), 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, beta, routed);
    }
    if (cudaGetLastError() != cudaSuccess) { basalt::log::error("basalt", "fp8_a8_shared_down_f32 failed"); std::abort(); }
}

}  // namespace basalt::kernels
#else
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"

#include <cuda.h>

#include <type_traits>

namespace basalt::kernels {
namespace fp8_tma {

namespace {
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
}  // namespace

TmaMap fp8_tma_map(const std::uint8_t* pointer, int rows, int k, int block_rows, int block_k) {
    CUtensorMap result{};
    const cuuint64_t dimensions[]{static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[]{static_cast<cuuint64_t>(k)};
    const cuuint32_t box[]{static_cast<cuuint32_t>(block_k), static_cast<cuuint32_t>(block_rows)};
    const cuuint32_t steps[]{1, 1};
    const auto swizzle = block_k == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    const EncodeFn f = encode_fn();
    // Copy the represented E4M3 bytes; the row scales remain explicit epilogue operands.
    if (f == nullptr || f(&result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
                          strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp8 gemm: FP8 TMA descriptor for [%d x %d] (box %d x %d) failed", rows, k, block_rows,
                     block_k);
        std::abort();
    }
    TmaMap m;
    std::memcpy(&m, &result, sizeof m);
    return m;
}

}  // namespace fp8_tma

namespace {
using namespace fp8_tma;

template <class In>
__device__ __forceinline__ float2 load_pair(const In* x, std::int64_t pair) {
    if constexpr (std::is_same_v<In, float>)
        return reinterpret_cast<const float2*>(x)[pair];
    else {
        const std::uint32_t bits = reinterpret_cast<const std::uint32_t*>(x)[pair];
        return make_float2(basalt::kernels::f32_from_bf16(static_cast<std::uint16_t>(bits & 0xFFFFu)),
                           basalt::kernels::f32_from_bf16(static_cast<std::uint16_t>(bits >> 16)));
    }
}

// ninfer fp8_a8_quantize_kernel: one CTA a token, amax / 448 as the token's scale, E4M3 codes saturated.
template <class In, int Threads>
__global__ __launch_bounds__(Threads, 2) void fp8_a8_quantize_kernel(const In* __restrict__ input, int k,
                                                                     std::uint8_t* __restrict__ codes,
                                                                     float* __restrict__ scales) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pairs_per_token = k / 2;
    const std::int64_t base = static_cast<std::int64_t>(token) * pairs_per_token;
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(codes + static_cast<std::int64_t>(token) * k);
    float maximum = 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    }
    __syncthreads();
    const float scale = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        output_pairs[pair] = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) scales[token] = scale;
}

struct LinearF32Output {
    float* data;
    std::int32_t rows;
    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] = value;
    }
};

// The plain projection: NInfer's RTX 5090 tile tiers (32x64 for short windows, 64x128 mid, 128x128 bulk).
using Thin = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Mid = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Bulk = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
// Bulk with exactly 256 rows into FP32 (the hyper-connection down product): 64-token tiles on four consumer warps, two
// CTAs a SM, a token tile's two row tiles launched next to each other (the second can find the activations in L2); the
// same K order per output
using Narrow = Fp8A8TmaMmaSchedule<64, 128, 128, 1, 4, 2, 2, Fp8MmaRaster::RowFast>;

template <class Output>
void gemm(const Fp8A8Gemm& g, Output out, cudaStream_t s) {
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    if (g.tokens <= 32 || g.rows % 128 != 0)
        launch_fp8_a8_tma_mma<Thin>(p, out, LinearIdentityEpilogue{}, s);
    else if (g.tokens <= 256)
        launch_fp8_a8_tma_mma<Mid>(p, out, LinearIdentityEpilogue{}, s);
    else if constexpr (std::is_same_v<Output, LinearF32Output>) {
        if (g.rows == 256)
            launch_fp8_a8_tma_mma<Narrow>(p, out, LinearIdentityEpilogue{}, s);
        else
            launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
    } else
        launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
}

void check(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 128 != 0 || g.rows % 64 != 0) {
        basalt::log::error("basalt", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}
}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<__nv_bfloat16, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<float, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check(g);
    gemm(g, LinearBf16Output{reinterpret_cast<__nv_bfloat16*>(y), g.rows}, (cudaStream_t) stream);
}

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check(g);
    gemm(g, LinearF32Output{y, g.rows}, (cudaStream_t) stream);
}

void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream_) {
    check(g);
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const LinearBf16Output out{reinterpret_cast<__nv_bfloat16*>(y), g.rows / 2};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, SwiGluTokenMajorMmaRows<S>{});
        return;
    }
    const auto launch = [&]<class Schedule> {
        using S = Schedule;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr, SwiGluTokenMajorMmaRows<S>{});
    };
    if (g.tokens <= 256)
        launch.template operator()<Fp8A8TmaMmaSchedule<32, 64, 128, 2, 2, 2, 2>>();
    else if (g.tokens <= 512)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 4, 2, 2>>();
    else if (g.tokens < 2048)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>>();
    else
        launch.template operator()<Fp8A8TmaMmaSchedule<128, 128, 128, 4, 4, 2, 1>>();
}

void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream_) {
    check(g);
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const SharedF32Output out{y, beta, routed, g.rows};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SharedA8Epilogue{}, stream);
    } else if (g.tokens <= 256) {
        using S = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    } else {
        using S = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    }
}

}  // namespace basalt::kernels
#endif  // BASALT_BACKEND_HIP
