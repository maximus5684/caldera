// src/prefill/moe_mxfp8.cu - see include/basalt/prefill/moe_mxfp8.hpp.
#include "basalt/prefill/moe_mxfp8.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/f16_bits.hpp"

#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
#if defined(BASALT_MXFP4_WMMA_GFX1101)
#include "moe_mxfp8_w4_dispatch.hpp"
#endif
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace basalt::prefill::mxfp8 {
namespace {

__host__ __device__ __forceinline__ size_t scale_off(int64_t rows, int64_t cols) {
    return ((size_t) rows * (size_t) cols + 15) & ~size_t(15);
}
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return __uint_as_float(0x00400000u);  // 2^-127
    return __uint_as_float((uint32_t) e << 23);
}
__device__ __forceinline__ float ue8m0_to_f32_x256(uint8_t e) {
    // Returns ue8m0_to_f32(e) * 256.0f (2^8) to cancel the 2^-8 factor in e4m3x2_to_f16x2_2m8.
    const uint32_t eb = min((uint32_t) e + 8u, 255u);
    return __uint_as_float(eb << 23);
}
__device__ __forceinline__ uint8_t f32_to_ue8m0(float amax) {
    if (amax <= 0.0f) return 0;
    const float sc = amax / 448.0f;
    int exp = 0;
    float m = frexpf(sc, &exp);
    // sc = m * 2^exp, m in [0.5, 1). Ceil power of two: 2^exp if m > 0.5 else 2^(exp-1).
    int e = (m > 0.5f) ? exp : (exp - 1);
    int biased = e + 127;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    return (uint8_t) biased;
}
__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    return (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0u, false) & 0xFFu);
#else
    return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
#endif
}
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t(b) & 0x80u) << 24;
    const uint32_t exp = (uint32_t(b) >> 3) & 0xFu;
    const uint32_t mant = uint32_t(b) & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7FC00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

template <int BT>
__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    if (threadIdx.x != 0) return;
    int32_t acc = 0;
    blk_off[0] = 0;
    for (int i = 0; i < n; ++i) {
        int32_t cnt = bounds[i + 1] - bounds[i];
        acc += (cnt + BT - 1) / BT;
        blk_off[i + 1] = acc;
    }
}

template <bool IsF16>
__global__ void quantize_mxfp8_kernel(const void* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int64_t r = blockIdx.y;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t nb = cols / 32;
    if (r >= rows || b >= nb) return;
    const int64_t idx = r * ld + b * 32 + lane;
    const float v = IsF16 ? basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[idx])
                          : reinterpret_cast<const float*>(x)[idx];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t e = f32_to_ue8m0(amax);
    const float s = ue8m0_to_f32(e);
    const float inv = (amax > 0.0f) ? (1.0f / s) : 0.0f;
    codes[r * cols + b * 32 + lane] = f32_to_e4m3(v * inv);
    if (lane == 0) scales[r * nb + b] = e;
}

__global__ void quantize_range_mxfp8_kernel(const float* __restrict__ x, int64_t cols, int64_t ld,
                                            uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                            const int32_t* __restrict__ first, const int32_t* __restrict__ end) {
    const int64_t r = (int64_t)(*first) + blockIdx.y;
    if (r >= (int64_t)(*end)) return;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t nb = cols / 32;
    if (b >= nb) return;
    const float v = x[r * ld + b * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t e = f32_to_ue8m0(amax);
    const float s = ue8m0_to_f32(e);
    const float inv = (amax > 0.0f) ? (1.0f / s) : 0.0f;
    codes[r * cols + b * 32 + lane] = f32_to_e4m3(v * inv);
    if (lane == 0) scales[r * nb + b] = e;
}

__global__ void write_table_kernel(BlobTable t, unsigned long long* __restrict__ dst) {
    const int i = threadIdx.x;
    if (i < t.n) dst[i] = reinterpret_cast<unsigned long long>(t.blob[i]);
}

__device__ __forceinline__ float dot_mxfp8_row(const uint8_t* w_row_blocks, const uint8_t* ac,
                                               const uint8_t* as, int64_t w_cols) {
    const int64_t nblk = w_cols / 128;
    float sum = 0.0f;
    for (int64_t b = 0; b < nblk; ++b) {
        const uint8_t* wb = w_row_blocks + b * 132;
        const uint8_t* wd = wb;
        const uint8_t* wq = wb + 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float scale = ue8m0_to_f32(wd[s]) * ue8m0_to_f32(as[b * 4 + s]);
            float sub = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j)
                sub = fmaf(e4m3_to_f32(wq[s * 32 + j]), e4m3_to_f32(ac[b * 128 + s * 32 + j]), sub);
            sum = fmaf(sub, scale, sum);
        }
    }
    return sum;
}

__device__ __forceinline__ float dot_mxfp4_row(const uint8_t* w_row_blocks, const uint8_t* ac,
                                               const uint8_t* as, int64_t w_cols) {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const int64_t nblk = w_cols / 32;
    float sum = 0.0f;
    for (int64_t b = 0; b < nblk; ++b) {
        const uint8_t* wb = w_row_blocks + b * 17;
        const float scale = ue8m0_to_f32(wb[0]) * ue8m0_to_f32(as[b]);
        float sub = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = wb[1 + j];
            sub = fmaf(kE2M1[q & 0xFu], e4m3_to_f32(ac[b * 32 + j]), sub);
            sub = fmaf(kE2M1[q >> 4], e4m3_to_f32(ac[b * 32 + 16 + j]), sub);
        }
        sum = fmaf(sub, scale, sum);
    }
    return sum;
}

using v8f32   = float __attribute__((ext_vector_type(8)));
using v8bf16  = __bf16 __attribute__((ext_vector_type(8)));
using v16bf16 = __bf16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ float eval_mxfp8_swiglu(float g, float u, bool gelu, float cg, float cu) {
    if (gelu) return gelu_tanh(g) * u;
    if (cg > 0.0f || cu > 0.0f) {
        const float gc = cg > 0.0f ? cg * tanhf(g / cg) : g;
        const float uc = cu > 0.0f ? cu * tanhf(u / cu) : u;
        return (gc / (1.0f + expf(-g))) * uc;
    }
    return (g / (1.0f + expf(-g))) * u;
}

// Bit-exact 3-op E4M3 -> 2^-8 * FP16 for both normal (e>=1) and subnormal (e==0) values:
// placing each E4M3 byte in bits [15:8] / [31:24], (p & 0x80008000) | ((p >> 1) & 0x3F803F80)
// yields exact FP16 scaled by 2^-8; the 2^8 factor is folded into ue8m0_to_f32_x256(e).
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_2m8(uint32_t word, uint32_t sel) {
    const uint32_t p = __builtin_amdgcn_perm(0u, word, sel);
    return (p & 0x80008000u) | ((p >> 1) & 0x3F803F80u);
}

__device__ __forceinline__ uint32_t pack_2x_e4m3_scaled_bf16(uint32_t word, uint32_t sel, float s) {
    const uint32_t f16x2 = e4m3x2_to_f16x2_2m8(word, sel);
    using v2f16_t = _Float16 __attribute__((ext_vector_type(2)));
    v2f16_t h;
    __builtin_memcpy(&h, &f16x2, 4);
    const uint32_t lo = __float_as_uint((float) h[0] * s);
    const uint32_t hi = __float_as_uint((float) h[1] * s);
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

struct MxRaw16 {
    uint4 w[2];
    float sc[2];
};

__device__ __forceinline__ void store_mx_tile_64_swz(uint4 (&sm)[64][8], const MxRaw16& r,
                                                     const bool valid[2], int tid) {
    const int q4 = tid & 3;
    const int base_lr = tid >> 2;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = p * 32 + base_lr;
        const int swz = lr & 7;
        if (valid[p]) {
            const float s = r.sc[p];
            const uint4 u = r.w[p];
            const uint4 v0 = make_uint4(
                pack_2x_e4m3_scaled_bf16(u.x, 0x010C000Cu, s),
                pack_2x_e4m3_scaled_bf16(u.x, 0x030C020Cu, s),
                pack_2x_e4m3_scaled_bf16(u.y, 0x010C000Cu, s),
                pack_2x_e4m3_scaled_bf16(u.y, 0x030C020Cu, s));
            const uint4 v1 = make_uint4(
                pack_2x_e4m3_scaled_bf16(u.z, 0x010C000Cu, s),
                pack_2x_e4m3_scaled_bf16(u.z, 0x030C020Cu, s),
                pack_2x_e4m3_scaled_bf16(u.w, 0x010C000Cu, s),
                pack_2x_e4m3_scaled_bf16(u.w, 0x030C020Cu, s));
            sm[lr][(q4 * 2) ^ swz]     = v0;
            sm[lr][(q4 * 2 + 1) ^ swz] = v1;
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            sm[lr][(q4 * 2) ^ swz]     = z;
            sm[lr][(q4 * 2 + 1) ^ swz] = z;
        }
    }
}

template <bool Swiglu>
__global__ __launch_bounds__(128, 4) void moe_mxfp8_run_wmma_kernel(Product p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(BASALT_HIP_GFX103)
    const int64_t blk_id = (int64_t)(blockIdx.y >> 1);
    const int64_t half   = (int64_t)(blockIdx.y & 1);
    const int64_t total_blks = p.blk_off[p.n];
    if (blk_id >= total_blks) return;

    int lo = 0, hi = p.n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (p.blk_off[mid] <= blk_id) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t local_blk = (int32_t)(blk_id - p.blk_off[e]);
    const int32_t row_base = r0 + (local_blk * 2 + (int32_t) half) * 64;
    const int32_t tile_rows = min(64, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 32 : 64);
    const uintptr_t w_addr = (p.blobs ? (uintptr_t) p.blobs[e] : reinterpret_cast<uintptr_t>(p.base + (size_t) e * p.stride)) + p.w_off;
    const auto* w = reinterpret_cast<const uint8_t __attribute__((address_space(1)))*>(w_addr);
    const int64_t row_bytes = (p.w_cols / 128) * 132;
    const int64_t n_sub64 = p.w_cols / 64;
    const auto* a_codes = static_cast<const uint8_t*>(p.act);
    const auto* a_scales = a_codes + scale_off(p.act_rows, p.w_cols);
    const int64_t nb = p.w_cols / 32;

    // Exact 16 KiB XOR-8 swizzled LDS (up to 4 WG/CU, 0 bank conflicts).
    __shared__ __align__(16) uint4 sa[64][8];
    __shared__ __align__(16) uint4 sw[64][8];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int q4 = tid & 3;
    const int base_lr = tid >> 2;

#if defined(__gfx1200__) || defined(__gfx1201__)
    auto load_frag = [lane](const uint4* row_u4, int ks, int row_id) -> v8bf16 {
        const uint4 v = row_u4[(ks * 2 + (lane >> 4)) ^ (row_id & 7)];
        v8bf16 f;
        __builtin_memcpy(&f, &v, 16);
        return f;
    };
#else
    auto load_frag = [](const uint4* row_u4, int ks, int row_id) -> v16bf16 {
        const int swz = row_id & 7;
        uint4 v[2];
        v[0] = row_u4[(ks * 2) ^ swz];
        v[1] = row_u4[(ks * 2 + 1) ^ swz];
        v16bf16 f;
        __builtin_memcpy(&f, v, 32);
        return f;
    };
#endif

    // Hoist integer byte offsets off global base pointers (no nullable generic pointers -> global_load, 0 flat_load).
    size_t a_c_off[2];
    size_t a_s_off[2];
    bool a_valid[2];
    size_t w_row_off[2];
    bool w_valid[2];
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
        const int lr = pr * 32 + base_lr;
        a_valid[pr] = (lr < tile_rows);
        if (a_valid[pr]) {
            const int64_t ar_idx = p.ids ? (int64_t) p.ids[row_base + lr] : (int64_t)(row_base + lr);
            a_c_off[pr] = (size_t)(ar_idx * p.w_cols + q4 * 16);
            a_s_off[pr] = (size_t)(ar_idx * nb + (q4 >> 1));
        } else {
            a_c_off[pr] = 0u;
            a_s_off[pr] = 0u;
        }
        int64_t wrow;
        if constexpr (Swiglu) {
            const int64_t ch = n0 + base_lr;
            w_valid[pr] = (ch < out_cols);
            wrow = (pr == 0) ? ch : (out_cols + ch);
        } else {
            wrow = n0 + lr;
            w_valid[pr] = (wrow < out_cols);
        }
        w_row_off[pr] = w_valid[pr] ? (size_t)(wrow * row_bytes) : 0u;
    }

    auto load_act = [&](MxRaw16& r, int64_t sb) {
        const size_t coff = (size_t) sb * 64u;
        const size_t soff = (size_t) sb * 2u;
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            if (a_valid[pr]) {
                r.w[pr]  = *reinterpret_cast<const uint4*>(a_codes + a_c_off[pr] + coff);
                r.sc[pr] = ue8m0_to_f32_x256(a_scales[a_s_off[pr] + soff]);
            }
        }
    };
    auto load_w = [&](MxRaw16& r, int64_t sb) {
        const int64_t b = sb >> 1;
        const int64_t half_k = sb & 1;
        const size_t blk_off = (size_t) b * 132u;
        const size_t q_off = blk_off + 4u + (size_t) half_k * 64u + (size_t) q4 * 16u;
        const size_t s_off = blk_off + (size_t) half_k * 2u + (size_t)(q4 >> 1);
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            if (w_valid[pr]) {
                const auto* qp = reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(w + w_row_off[pr] + q_off);
                r.w[pr]  = make_uint4(qp[0], qp[1], qp[2], qp[3]);
                r.sc[pr] = ue8m0_to_f32_x256(w[w_row_off[pr] + s_off]);
            }
        }
    };

    MxRaw16 ar, wr;
    if (n_sub64 > 0) {
        load_act(ar, 0);
        load_w(wr, 0);
        store_mx_tile_64_swz(sa, ar, a_valid, tid);
        store_mx_tile_64_swz(sw, wr, w_valid, tid);
        __syncthreads();
    }

    if constexpr (Swiglu) {
        v8f32 acc_g0 = {0,0,0,0,0,0,0,0}, acc_g1 = {0,0,0,0,0,0,0,0};
        v8f32 acc_u0 = {0,0,0,0,0,0,0,0}, acc_u1 = {0,0,0,0,0,0,0,0};
        const int ma0 = warp * 16 + l_row;
        for (int64_t sb = 0; sb < n_sub64; ++sb) {
            if (sb + 1 < n_sub64) {
                load_act(ar, sb + 1);
                load_w(wr, sb + 1);
            }
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int ks = 0; ks < 4; ++ks) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                const v8bf16 a0  = load_frag(sa[ma0], ks, ma0);
                const v8bf16 bg0 = load_frag(sw[0  + l_row], ks, 0  + l_row);
                const v8bf16 bg1 = load_frag(sw[16 + l_row], ks, 16 + l_row);
                const v8bf16 bu0 = load_frag(sw[32 + l_row], ks, 32 + l_row);
                const v8bf16 bu1 = load_frag(sw[48 + l_row], ks, 48 + l_row);
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bg0, acc_g0);
                acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bg1, acc_g1);
                acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bu0, acc_u0);
                acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bu1, acc_u1);
#else
                const v16bf16 a0 = load_frag(sa[ma0], ks, ma0);
                v16bf16 b0 = load_frag(sw[0  + l_row], ks, 0  + l_row);
                v16bf16 b1 = load_frag(sw[16 + l_row], ks, 16 + l_row);
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc_g0);
                b0 = load_frag(sw[32 + l_row], ks, 32 + l_row);
                acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc_g1);
                b1 = load_frag(sw[48 + l_row], ks, 48 + l_row);
                acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc_u0);
                acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc_u1);
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
            if (sb + 1 < n_sub64) {
                __syncthreads();
                store_mx_tile_64_swz(sa, ar, a_valid, tid);
                store_mx_tile_64_swz(sw, wr, w_valid, tid);
                __syncthreads();
            }
        }
        const int d_col = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
        const int d_r0 = (lane >> 4) * 8;
#else
        const int d_half = lane >> 4;
#endif
        const int64_t oc0 = n0 + d_col;
        const int64_t oc1 = n0 + 16 + d_col;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            const int lr = warp * 16 + d_r0 + i;
#else
            const int lr = warp * 16 + d_half + 2 * i;
#endif
            if (lr >= tile_rows) continue;
            const int32_t row = row_base + lr;
            const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
            if (oc0 < out_cols) {
                const float v0 = eval_mxfp8_swiglu(acc_g0[i], acc_u0[i], p.gelu, p.gate_softcap, p.up_softcap);
                if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc0] = basalt::kernels::f16_from_f32(v0);
                else p.dst[dr * p.ld_dst + oc0] = v0;
            }
            if (oc1 < out_cols) {
                const float v1 = eval_mxfp8_swiglu(acc_g1[i], acc_u1[i], p.gelu, p.gate_softcap, p.up_softcap);
                if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc1] = basalt::kernels::f16_from_f32(v1);
                else p.dst[dr * p.ld_dst + oc1] = v1;
            }
        }
    } else {
        const int wm = warp >> 1;
        const int wn = warp & 1;
        v8f32 acc[2][2] = {
            {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}},
            {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}},
        };
        const int ma0 = wm * 32 + 0  + l_row;
        const int ma1 = wm * 32 + 16 + l_row;
        const int wb0 = wn * 32 + 0  + l_row;
        const int wb1 = wn * 32 + 16 + l_row;
        for (int64_t sb = 0; sb < n_sub64; ++sb) {
            if (sb + 1 < n_sub64) {
                load_act(ar, sb + 1);
                load_w(wr, sb + 1);
            }
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int ks = 0; ks < 4; ++ks) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                const v8bf16 a0 = load_frag(sa[ma0], ks, ma0);
                const v8bf16 a1 = load_frag(sa[ma1], ks, ma1);
                const v8bf16 b0 = load_frag(sw[wb0], ks, wb0);
                const v8bf16 b1 = load_frag(sw[wb1], ks, wb1);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, acc[1][1]);
#else
                const v16bf16 b0 = load_frag(sw[wb0], ks, wb0);
                const v16bf16 b1 = load_frag(sw[wb1], ks, wb1);
                const v16bf16 a0 = load_frag(sa[ma0], ks, ma0);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0][0]);
                const v16bf16 a1 = load_frag(sa[ma1], ks, ma1);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[1][1]);
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
            if (sb + 1 < n_sub64) {
                __syncthreads();
                store_mx_tile_64_swz(sa, ar, a_valid, tid);
                store_mx_tile_64_swz(sw, wr, w_valid, tid);
                __syncthreads();
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                const int lr = wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
#else
                const int lr = wm * 32 + mi * 16 + (lane >> 4) + 2 * i;
#endif
                if (lr >= tile_rows) continue;
                const int32_t row = row_base + lr;
                const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int64_t oc = n0 + wn * 32 + ni * 16 + l_row;
                    if (oc < out_cols) {
                        const float v = acc[mi][ni][i];
                        if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc] = basalt::kernels::f16_from_f32(v);
                        else p.dst[dr * p.ld_dst + oc] = v;
                    }
                }
            }
        }
    }
#else
    (void) p;
#endif
}

#if defined(__gfx1200__) || defined(__gfx1201__)
using v2i32_mx = int __attribute__((ext_vector_type(2)));
#endif

// Native gfx12 FP8 WMMA MoE MXFP8 kernel:
// - 256 threads = 8 warps (2x4 over M x N)
// - BM=64 tokens, BK=64 (two 32-element MXFP8 blocks), BN_W=128 weight rows
//   - Swiglu=true : 64 output channels (64 gate + 64 up rows in sw[stage][0..63] / [64..127])
//   - Swiglu=false: 128 output channels (sw[stage][0..127])
// - Raw uint8_t E4M3 double-buffered LDS (~31 KiB -> 2 WGs/CU), 1 __syncthreads() per K=64 step
// - Native __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12 (zero E4M3->F32->BF16 LUT)
using MXGBytePtr = const uint8_t __attribute__((address_space(1)))*;
using MXGU32Ptr  = const uint32_t __attribute__((address_space(1)))*;

template <bool Swiglu>
__global__ __launch_bounds__(256, 2) void moe_mxfp8_run_wmma_gfx12_kernel(Product p) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int64_t blk_id = (int64_t)(blockIdx.y >> 1);
    const int64_t half   = (int64_t)(blockIdx.y & 1);
    const int64_t total_blks = p.blk_off[p.n];
    if (blk_id >= total_blks) return;

    int lo = 0, hi = p.n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (p.blk_off[mid] <= blk_id) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t local_blk = (int32_t)(blk_id - p.blk_off[e]);
    const int32_t row_base = r0 + (local_blk * 2 + (int32_t) half) * 64;
    const int32_t tile_rows = min(64, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const uintptr_t blob_u = p.blobs ? (uintptr_t) p.blobs[e] : (uintptr_t)(p.base + (size_t) e * p.stride);
    MXGBytePtr w = reinterpret_cast<MXGBytePtr>(blob_u + p.w_off);
    const int64_t row_bytes = (p.w_cols / 128) * 132;
    const int64_t n_sub64 = p.w_cols / 64;
    const auto* a_codes = static_cast<const uint8_t*>(p.act);
    const auto* a_scales = a_codes + scale_off(p.act_rows, p.w_cols);
    const int64_t nb = p.w_cols / 32;

    alignas(16) __shared__ uint8_t sa[64][72];
    alignas(16) __shared__ uint8_t sw[128][72];
    alignas(16) __shared__ float   sa_sc[64][2];
    alignas(16) __shared__ float   sw_sc[128][2];
    alignas(16) __shared__ int32_t s_arow[64];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;  // 0..1 (32 tokens/warp)
    const int wn   = warp & 3;   // 0..3 (16 SwiGLU ch or 32 Down ch per warp)
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;

    if (tid < 64) {
        s_arow[tid] = (tid < tile_rows)
                          ? (p.ids ? p.ids[row_base + tid] : (row_base + tid))
                          : -1;
    }
    __syncthreads();

    // Load coordinates for this thread (256 threads = 64 rows x 4 uint4s)
    const int a_lr  = tid >> 2;  // 0..63
    const int q4    = tid & 3;   // 0..3
    const int sb_th = q4 >> 1;   // 0..1
    const int32_t arow = s_arow[a_lr];

    int64_t w_row0, w_row1;
    bool w_ok0, w_ok1;
    if constexpr (Swiglu) {
        const int64_t ch = n0 + a_lr;
        w_ok0  = ch < out_cols;
        w_row0 = ch;
        w_ok1  = w_ok0;
        w_row1 = out_cols + ch;
    } else {
        w_row0 = n0 + a_lr;
        w_ok0  = w_row0 < out_cols;
        w_row1 = n0 + 64 + a_lr;
        w_ok1  = w_row1 < out_cols;
    }
    MXGBytePtr wp0 = w_ok0 ? (w + w_row0 * row_bytes) : nullptr;
    MXGBytePtr wp1 = w_ok1 ? (w + w_row1 * row_bytes) : nullptr;

    auto prefetch_step = [&](int64_t sb, uint4& pa, float& pas, uint4& pw0, float& pws0, uint4& pw1, float& pws1) {
        if (arow >= 0) {
            pa = *reinterpret_cast<const uint4*>(a_codes + (int64_t) arow * p.w_cols + sb * 64 + q4 * 16);
            if ((q4 & 1) == 0) pas = ue8m0_to_f32(a_scales[(int64_t) arow * nb + sb * 2 + sb_th]);
        } else {
            pa = make_uint4(0u, 0u, 0u, 0u);
            pas = 0.0f;
        }
        const int64_t blk_off = (sb >> 1) * 132;
        const int64_t half_k  = sb & 1;
        const int64_t q_off   = blk_off + 4 + half_k * 64 + q4 * 16;
        const int64_t s_off   = blk_off + half_k * 2 + sb_th;
        if (wp0) {
            MXGU32Ptr qp = reinterpret_cast<MXGU32Ptr>(wp0 + q_off);
            pw0 = make_uint4(qp[0], qp[1], qp[2], qp[3]);
            if ((q4 & 1) == 0) pws0 = ue8m0_to_f32(wp0[s_off]);
        } else {
            pw0 = make_uint4(0u, 0u, 0u, 0u);
            pws0 = 0.0f;
        }
        if (wp1) {
            MXGU32Ptr qp = reinterpret_cast<MXGU32Ptr>(wp1 + q_off);
            pw1 = make_uint4(qp[0], qp[1], qp[2], qp[3]);
            if ((q4 & 1) == 0) pws1 = ue8m0_to_f32(wp1[s_off]);
        } else {
            pw1 = make_uint4(0u, 0u, 0u, 0u);
            pws1 = 0.0f;
        }
    };

    auto store_stage = [&](uint4 pa, float pas, uint4 pw0, float pws0, uint4 pw1, float pws1) {
        *reinterpret_cast<uint4*>(&sa[a_lr][q4 * 16])       = pa;
        *reinterpret_cast<uint4*>(&sw[a_lr][q4 * 16])       = pw0;
        *reinterpret_cast<uint4*>(&sw[64 + a_lr][q4 * 16])  = pw1;
        if ((q4 & 1) == 0) {
            sa_sc[a_lr][sb_th]       = pas;
            sw_sc[a_lr][sb_th]       = pws0;
            sw_sc[64 + a_lr][sb_th]  = pws1;
        }
    };

    float acc[2][2][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mi][ni][i] = 0.0f;

    uint4 pa, pw0, pw1;
    float pas = 0.0f, pws0 = 0.0f, pws1 = 0.0f;
    if (n_sub64 > 0) {
        prefetch_step(0, pa, pas, pw0, pws0, pw1, pws1);
        store_stage(pa, pas, pw0, pws0, pw1, pws1);
        __syncthreads();
    }

    for (int64_t sb = 0; sb < n_sub64; ++sb) {
        if (sb + 1 < n_sub64) {
            prefetch_step(sb + 1, pa, pas, pw0, pws0, pw1, pws1);
        }

#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            v8f32 d00 = {0, 0, 0, 0, 0, 0, 0, 0};
            v8f32 d01 = {0, 0, 0, 0, 0, 0, 0, 0};
            v8f32 d10 = {0, 0, 0, 0, 0, 0, 0, 0};
            v8f32 d11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ks = kb * 32 + kh * 16;
                const v2i32_mx a0 = *reinterpret_cast<const v2i32_mx*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                const v2i32_mx a1 = *reinterpret_cast<const v2i32_mx*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
                v2i32_mx b0, b1;
                if constexpr (Swiglu) {
                    b0 = *reinterpret_cast<const v2i32_mx*>(&sw[     wn * 16 + l_row][ks + l_hk]);
                    b1 = *reinterpret_cast<const v2i32_mx*>(&sw[64 + wn * 16 + l_row][ks + l_hk]);
                } else {
                    b0 = *reinterpret_cast<const v2i32_mx*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
                    b1 = *reinterpret_cast<const v2i32_mx*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
                }
                d00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, d00);
                d01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, d01);
                d10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, d10);
                d11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, d11);
            }
            float ws0, ws1;
            if constexpr (Swiglu) {
                ws0 = sw_sc[     wn * 16 + d_col][kb];
                ws1 = sw_sc[64 + wn * 16 + d_col][kb];
            } else {
                ws0 = sw_sc[wn * 32 + 0  + d_col][kb];
                ws1 = sw_sc[wn * 32 + 16 + d_col][kb];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float as0 = sa_sc[wm * 32 + 0  + d_r0 + i][kb];
                const float as1 = sa_sc[wm * 32 + 16 + d_r0 + i][kb];
                acc[0][0][i] = fmaf(d00[i], as0 * ws0, acc[0][0][i]);
                acc[0][1][i] = fmaf(d01[i], as0 * ws1, acc[0][1][i]);
                acc[1][0][i] = fmaf(d10[i], as1 * ws0, acc[1][0][i]);
                acc[1][1][i] = fmaf(d11[i], as1 * ws1, acc[1][1][i]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        if (sb + 1 < n_sub64) {
            __syncthreads();
            store_stage(pa, pas, pw0, pws0, pw1, pws1);
            __syncthreads();
        }
    }

    if constexpr (Swiglu) {
        const int64_t oc = n0 + wn * 16 + d_col;
        if (oc < out_cols) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lr = wm * 32 + mi * 16 + d_r0 + i;
                    if (lr >= tile_rows) continue;
                    const int32_t row = row_base + lr;
                    const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
                    const float v = eval_mxfp8_swiglu(acc[mi][0][i], acc[mi][1][i], p.gelu, p.gate_softcap, p.up_softcap);
                    if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc] = basalt::kernels::f16_from_f32(v);
                    else p.dst[dr * p.ld_dst + oc] = v;
                }
            }
        }
    } else {
        const int64_t oc0 = n0 + wn * 32 + d_col;
        const int64_t oc1 = n0 + wn * 32 + 16 + d_col;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr = wm * 32 + mi * 16 + d_r0 + i;
                if (lr >= tile_rows) continue;
                const int32_t row = row_base + lr;
                const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
                if (oc0 < out_cols) {
                    const float v0 = acc[mi][0][i];
                    if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc0] = basalt::kernels::f16_from_f32(v0);
                    else p.dst[dr * p.ld_dst + oc0] = v0;
                }
                if (oc1 < out_cols) {
                    const float v1 = acc[mi][1][i];
                    if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc1] = basalt::kernels::f16_from_f32(v1);
                    else p.dst[dr * p.ld_dst + oc1] = v1;
                }
            }
        }
    }
#else
    (void) p;
#endif
}


// Native gfx12 BM=128 FP8 WMMA MoE MXFP8 kernel:
// - 256 threads = 8 warps (4x2 over M x N: 32 tokens/warp, 32 SwiGLU ch or 64 Down ch per warp)
// - BM=128 tokens (1 full plan_blocks block -> halves expert weight VRAM reads vs BM=64!), BN_W=128, BK=64
// - Single-buffered LDS (19,968 B <= 32 KiB -> 2 WGs/CU) with register prefetch overlapped with WMMA
// - Processes 2 N-tiles at a time (d00/d01/d10/d11 = 32 VGPRs) to keep VGPR pressure low
template <bool Swiglu>
__global__ __launch_bounds__(256, 2) void moe_mxfp8_run_wmma_gfx12_128_kernel(Product p) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int64_t blk_id = (int64_t) blockIdx.y;
    const int64_t total_blks = p.blk_off[p.n];
    if (blk_id >= total_blks) return;

    int lo = 0, hi = p.n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (p.blk_off[mid] <= blk_id) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t local_blk = (int32_t)(blk_id - p.blk_off[e]);
    const int32_t row_base = r0 + local_blk * 128;
    const int32_t tile_rows = min(128, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const uintptr_t blob_u = p.blobs ? (uintptr_t) p.blobs[e] : (uintptr_t)(p.base + (size_t) e * p.stride);
    MXGBytePtr w = reinterpret_cast<MXGBytePtr>(blob_u + p.w_off);
    const int64_t row_bytes = (p.w_cols / 128) * 132;
    const int64_t n_sub64 = p.w_cols / 64;
    const auto* a_codes = static_cast<const uint8_t*>(p.act);
    const auto* a_scales = a_codes + scale_off(p.act_rows, p.w_cols);
    const int64_t nb = p.w_cols / 32;

    alignas(16) __shared__ uint8_t sa[128][68];
    alignas(16) __shared__ uint8_t sw[128][68];
    alignas(16) __shared__ float   sa_sc[128][2];
    alignas(16) __shared__ float   sw_sc[128][2];
    alignas(16) __shared__ int32_t s_arow[128];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..3 (32 tokens/warp)
    const int wn   = warp & 1;   // 0..1 (32 SwiGLU ch or 64 Down ch per warp)
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;

    if (tid < 128) {
        s_arow[tid] = (tid < tile_rows)
                          ? (p.ids ? p.ids[row_base + tid] : (row_base + tid))
                          : -1;
    }
    __syncthreads();

    const int a_lr0 = tid >> 2;        // 0..63
    const int a_lr1 = 64 + a_lr0;      // 64..127
    const int q4    = tid & 3;         // 0..3
    const int sb_th = q4 >> 1;         // 0..1
    const int32_t arow0 = s_arow[a_lr0];
    const int32_t arow1 = s_arow[a_lr1];

    int64_t w_row0, w_row1;
    bool w_ok0, w_ok1;
    if constexpr (Swiglu) {
        const int64_t ch = n0 + a_lr0;
        w_ok0  = ch < out_cols;
        w_row0 = ch;
        w_ok1  = w_ok0;
        w_row1 = out_cols + ch;
    } else {
        w_row0 = n0 + a_lr0;
        w_ok0  = w_row0 < out_cols;
        w_row1 = n0 + 64 + a_lr0;
        w_ok1  = w_row1 < out_cols;
    }
    MXGBytePtr wp0 = w_ok0 ? (w + w_row0 * row_bytes) : nullptr;
    MXGBytePtr wp1 = w_ok1 ? (w + w_row1 * row_bytes) : nullptr;

    auto prefetch_step = [&](int64_t sb, uint4& pa0, float& pas0, uint4& pa1, float& pas1,
                             uint4& pw0, float& pws0, uint4& pw1, float& pws1) {
        if (arow0 >= 0) {
            pa0 = *reinterpret_cast<const uint4*>(a_codes + (int64_t) arow0 * p.w_cols + sb * 64 + q4 * 16);
            if ((q4 & 1) == 0) pas0 = ue8m0_to_f32(a_scales[(int64_t) arow0 * nb + sb * 2 + sb_th]);
        } else {
            pa0 = make_uint4(0u, 0u, 0u, 0u);
            pas0 = 0.0f;
        }
        if (arow1 >= 0) {
            pa1 = *reinterpret_cast<const uint4*>(a_codes + (int64_t) arow1 * p.w_cols + sb * 64 + q4 * 16);
            if ((q4 & 1) == 0) pas1 = ue8m0_to_f32(a_scales[(int64_t) arow1 * nb + sb * 2 + sb_th]);
        } else {
            pa1 = make_uint4(0u, 0u, 0u, 0u);
            pas1 = 0.0f;
        }
        const int64_t blk_off = (sb >> 1) * 132;
        const int64_t half_k  = sb & 1;
        const int64_t q_off   = blk_off + 4 + half_k * 64 + q4 * 16;
        const int64_t s_off   = blk_off + half_k * 2 + sb_th;
        if (wp0) {
            MXGU32Ptr qp = reinterpret_cast<MXGU32Ptr>(wp0 + q_off);
            pw0 = make_uint4(qp[0], qp[1], qp[2], qp[3]);
            if ((q4 & 1) == 0) pws0 = ue8m0_to_f32(wp0[s_off]);
        } else {
            pw0 = make_uint4(0u, 0u, 0u, 0u);
            pws0 = 0.0f;
        }
        if (wp1) {
            MXGU32Ptr qp = reinterpret_cast<MXGU32Ptr>(wp1 + q_off);
            pw1 = make_uint4(qp[0], qp[1], qp[2], qp[3]);
            if ((q4 & 1) == 0) pws1 = ue8m0_to_f32(wp1[s_off]);
        } else {
            pw1 = make_uint4(0u, 0u, 0u, 0u);
            pws1 = 0.0f;
        }
    };

    auto store_tile = [&](const uint4& pa0, float pas0, const uint4& pa1, float pas1,
                          const uint4& pw0, float pws0, const uint4& pw1, float pws1) {
        *reinterpret_cast<uint4*>(&sa[a_lr0][q4 * 16]) = pa0;
        *reinterpret_cast<uint4*>(&sa[a_lr1][q4 * 16]) = pa1;
        *reinterpret_cast<uint4*>(&sw[a_lr0][q4 * 16]) = pw0;
        *reinterpret_cast<uint4*>(&sw[a_lr1][q4 * 16]) = pw1;
        if ((q4 & 1) == 0) {
            sa_sc[a_lr0][sb_th] = pas0;
            sa_sc[a_lr1][sb_th] = pas1;
            sw_sc[a_lr0][sb_th] = pws0;
            sw_sc[a_lr1][sb_th] = pws1;
        }
    };

    float acc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mi][ni][i] = 0.0f;

    uint4 pa0, pa1, pw0, pw1;
    float pas0 = 0.0f, pas1 = 0.0f, pws0 = 0.0f, pws1 = 0.0f;
    if (n_sub64 > 0) prefetch_step(0, pa0, pas0, pa1, pas1, pw0, pws0, pw1, pws1);

    for (int64_t sb = 0; sb < n_sub64; ++sb) {
        store_tile(pa0, pas0, pa1, pas1, pw0, pws0, pw1, pws1);
        __syncthreads();
        if (sb + 1 < n_sub64) {
            prefetch_step(sb + 1, pa0, pas0, pa1, pas1, pw0, pws0, pw1, pws1);
        }

#pragma unroll 1
        for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                v8f32 d00 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8f32 d01 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8f32 d10 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8f32 d11 = {0, 0, 0, 0, 0, 0, 0, 0};
                const int wr0 = Swiglu ? (     wn * 32 + np * 16) : (wn * 64 + np * 32 + 0);
                const int wr1 = Swiglu ? (64 + wn * 32 + np * 16) : (wn * 64 + np * 32 + 16);
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ks = kb * 32 + kh * 16;
                    const v2i32_mx a0 = *reinterpret_cast<const v2i32_mx*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                    const v2i32_mx a1 = *reinterpret_cast<const v2i32_mx*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
                    const v2i32_mx b0 = *reinterpret_cast<const v2i32_mx*>(&sw[wr0 + l_row][ks + l_hk]);
                    const v2i32_mx b1 = *reinterpret_cast<const v2i32_mx*>(&sw[wr1 + l_row][ks + l_hk]);
                    d00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, d00);
                    d01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, d01);
                    d10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, d10);
                    d11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, d11);
                }
                const float ws0 = sw_sc[wr0 + d_col][kb];
                const float ws1 = sw_sc[wr1 + d_col][kb];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float as0 = sa_sc[wm * 32 + 0  + d_r0 + i][kb];
                    const float as1 = sa_sc[wm * 32 + 16 + d_r0 + i][kb];
                    acc[0][np * 2 + 0][i] = fmaf(d00[i], as0 * ws0, acc[0][np * 2 + 0][i]);
                    acc[0][np * 2 + 1][i] = fmaf(d01[i], as0 * ws1, acc[0][np * 2 + 1][i]);
                    acc[1][np * 2 + 0][i] = fmaf(d10[i], as1 * ws0, acc[1][np * 2 + 0][i]);
                    acc[1][np * 2 + 1][i] = fmaf(d11[i], as1 * ws1, acc[1][np * 2 + 1][i]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (sb + 1 < n_sub64) __syncthreads();
    }

    if constexpr (Swiglu) {
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int64_t oc = n0 + wn * 32 + np * 16 + d_col;
            if (oc >= out_cols) continue;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lr = wm * 32 + mi * 16 + d_r0 + i;
                    if (lr >= tile_rows) continue;
                    const int32_t row = row_base + lr;
                    const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
                    const float v = eval_mxfp8_swiglu(acc[mi][np * 2 + 0][i], acc[mi][np * 2 + 1][i], p.gelu, p.gate_softcap, p.up_softcap);
                    if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc] = basalt::kernels::f16_from_f32(v);
                    else p.dst[dr * p.ld_dst + oc] = v;
                }
            }
        }
    } else {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int64_t oc = n0 + wn * 64 + nj * 16 + d_col;
            if (oc >= out_cols) continue;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lr = wm * 32 + mi * 16 + d_r0 + i;
                    if (lr >= tile_rows) continue;
                    const int32_t row = row_base + lr;
                    const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
                    const float v = acc[mi][nj][i];
                    if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc] = basalt::kernels::f16_from_f32(v);
                    else p.dst[dr * p.ld_dst + oc] = v;
                }
            }
        }
    }
#else
    (void) p;
#endif
}

bool is_gfx12_device() {
    static const bool v = []() {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        return std::strstr(prop.gcnArchName, "gfx12") != nullptr;
    }();
    return v;
}

#if defined(BASALT_MXFP4_WMMA_GFX1101)
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
// Two wave32 fragments cover 16 rows by one 32-column MX output scaling group.
__device__ __forceinline__ void w4_wmma_gfx1101(const Product& p,
                                                float (&sq)[detail::kW4WmmaRows][detail::kW4WmmaCols]) {
    constexpr int M = detail::kW4WmmaRows, N = detail::kW4WmmaCols, kTiles = detail::kW4WmmaTiles;
    const int blk = (int)blockIdx.y / kTiles;
    if (blk >= p.blk_off[p.n]) return;
    int lo = 0, hi = p.n - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (p.blk_off[mid] <= blk) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int64_t row = (int64_t)p.bounds[e] + (blk - p.blk_off[e]) * (int64_t)kBlockTokensW4 +
                        ((int)blockIdx.y % kTiles) * M;
    if (row >= p.bounds[e + 1]) return;
    const int rows = (int)min((int64_t)M, p.bounds[e + 1] - row);
    const int tid = (int)threadIdx.x, lane = tid & 31, x = lane & 15;
    const int col0 = (int)blockIdx.x * N;
    const int col = col0 + (tid / 32) * M + x;
    const int64_t ar = x < rows ? (p.ids ? p.ids[row + x] : row + x) : 0;
    const auto* ac = static_cast<const uint8_t*>(p.act);
    const auto* as = ac + scale_off(p.act_rows, p.w_cols);
    const uint8_t* blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e]) : p.base + (size_t)e * p.stride;
    const int64_t groups = p.w_cols / 32;
    const auto* a = ac + ar * p.w_cols;
    const auto* a_scales = as + ar * groups;
    const auto* w = blob + col * groups * 17;

    v8f32 acc{};
    constexpr float fp4[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    for (int64_t g = 0; g < groups; ++g) {
        const auto* ag = a + g * 32;
        const auto* wg = w + g * 17;
        const float wa_scale = x < rows ? ue8m0_to_f32(a_scales[g]) : 0.0f;
        const float ww_scale = ue8m0_to_f32(wg[0]);
        v16bf16 a0, a1, b0, b1;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint8_t q = wg[1 + k];
            a0[k] = (__bf16)(x < rows ? e4m3_to_f32(ag[k]) : 0.0f);
            a1[k] = (__bf16)(x < rows ? e4m3_to_f32(ag[16 + k]) : 0.0f);
            b0[k] = (__bf16)fp4[q & 15];
            b1[k] = (__bf16)fp4[q >> 4];
        }
        // Unscaled FP4 and FP8 codes are exactly representable in BF16. Applying the two block scales
        // separately to the operands could overflow/underflow them even when their product is in range.
        v8f32 sub = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, v8f32{});
        sub = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, sub);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = (lane >> 4) + i * 2;
            const float scale = __shfl_sync(0xffffffffu, wa_scale, r) * ww_scale;
            acc[i] = fmaf(sub[i], scale, acc[i]);
        }
    }

    if (!p.relu2_act) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = (lane >> 4) + i * 2;
            if (r < rows) {
                const int64_t dr = p.dst_ids ? p.dst_ids[row + r] : row + r;
                p.dst[dr * p.ld_dst + col] = acc[i];
            }
        }
        return;
    }

    // Transpose the two 16-column fragments in LDS so each wave can reduce one complete MXFP8 group.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = (lane >> 4) + i * 2;
        const float v = fmaxf(p.relu2_cap * tanhf(acc[i] / p.relu2_cap), 0.0f);
        sq[r][col - col0] = v * v;
    }
    __syncthreads();
    auto* qc = static_cast<uint8_t*>(p.relu2_act);
    auto* qs = qc + scale_off(p.relu2_rows, p.w_rows);
    for (int r = tid / N; r < rows; r += 2) {
        const float h = sq[r][lane];
        float amax = h;
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, step));
        const uint8_t s = f32_to_ue8m0(amax);
        const float inv = amax > 0.0f ? 1.0f / ue8m0_to_f32(s) : 0.0f;
        const int64_t dr = p.dst_ids ? p.dst_ids[row + r] : row + r;
        qc[dr * p.w_rows + col0 + lane] = f32_to_e4m3(h * inv);
        if (lane == 0) qs[dr * (p.w_rows / N) + col0 / N] = s;
    }
}
#endif

__global__ __launch_bounds__(64) void w4_wmma_gfx1101_kernel(Product p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    __shared__ float sq[detail::kW4WmmaRows][detail::kW4WmmaCols];
    w4_wmma_gfx1101(p, sq);
#else
    (void)p;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();  // The host must never launch this code object on a different architecture.
#endif
#endif
}

bool current_device_has_w4_wmma() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    // The active device can change with peer work; cache only a successful query for this thread's last device.
    thread_local int last_device = -1;
    thread_local bool supported = false;
    if (device != last_device) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return false;
        supported = prop.warpSize == 32 && detail::is_gfx1101_arch(prop.gcnArchName);
        last_device = device;
    }
    return supported;
}
#endif

__global__ void moe_mxfp8_run_kernel(Product p) {
    const int64_t blk = blockIdx.y;
    const int64_t total_blks = p.blk_off[p.n];
    if (blk >= total_blks) return;
    // Binary search expert e with blk_off[e] <= blk < blk_off[e + 1].
    int lo = 0, hi = p.n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (p.blk_off[mid] <= blk) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int64_t bt = p.w_mxfp4 ? kBlockTokensW4 : kBlockTokens;
    const int64_t local_blk = blk - p.blk_off[e];
    const int64_t row_base = r0 + local_blk * bt;
    const int64_t out_cols = p.swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t o = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    if (!p.relu2_act && o >= out_cols) return;

    const uint8_t* blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e]) : (p.base + (size_t) e * p.stride);
    const uint8_t* w = blob + p.w_off;
    const int64_t row_bytes = p.w_mxfp4 ? ((p.w_cols / 32) * 17) : ((p.w_cols / 128) * 132);
    const auto* a_codes = static_cast<const uint8_t*>(p.act);
    const auto* a_scales = a_codes + scale_off(p.act_rows, p.w_cols);
    const int64_t nb = p.w_cols / 32;
    auto* mx_codes = static_cast<uint8_t*>(p.relu2_act);
    auto* mx_scales = mx_codes ? (mx_codes + scale_off(p.relu2_rows, p.w_rows)) : nullptr;
    const int64_t mx_nb = p.w_rows / 32;

    for (int64_t r = row_base; r < row_base + bt && r < r1; ++r) {
        const int64_t ar = p.ids ? (int64_t) p.ids[r] : r;
        const uint8_t* ac = a_codes + ar * p.w_cols;
        const uint8_t* as = a_scales + ar * nb;
        float out_val = 0.0f;
        if (o < out_cols) {
            if (p.w_mxfp4) {
                out_val = dot_mxfp4_row(w + o * row_bytes, ac, as, p.w_cols);
            } else if (p.swiglu) {
                const float g = dot_mxfp8_row(w + o * row_bytes, ac, as, p.w_cols);
                const float u = dot_mxfp8_row(w + (o + out_cols) * row_bytes, ac, as, p.w_cols);
                if (p.gelu) out_val = gelu_tanh(g) * u;
                else if (p.gate_softcap > 0.0f || p.up_softcap > 0.0f) {
                    const float gc = p.gate_softcap > 0.0f ? p.gate_softcap * tanhf(g / p.gate_softcap) : g;
                    const float uc = p.up_softcap > 0.0f ? p.up_softcap * tanhf(u / p.up_softcap) : u;
                    out_val = (gc / (1.0f + expf(-g))) * uc;
                } else {
                    out_val = (g / (1.0f + expf(-g))) * u;
                }
            } else {
                out_val = dot_mxfp8_row(w + o * row_bytes, ac, as, p.w_cols);
            }
        }
        const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[r] : r;
        if (p.relu2_act) {
            const float cap = p.relu2_cap;
            const float v = (o < out_cols) ? fmaxf(cap * tanhf(out_val / cap), 0.0f) : 0.0f;
            const float h = v * v;
            float amax = fabsf(h);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            if (o < out_cols) {
                const uint8_t sc = f32_to_ue8m0(amax);
                const float s = ue8m0_to_f32(sc);
                const float inv = (amax > 0.0f) ? (1.0f / s) : 0.0f;
                mx_codes[dr * p.w_rows + o] = f32_to_e4m3(h * inv);
                if (lane == 0) mx_scales[dr * mx_nb + (o >> 5)] = sc;
            }
        } else {
            if (p.dst_f16) p.dst_f16[dr * p.ld_dst + o] = basalt::kernels::f16_from_f32(out_val);
            else p.dst[dr * p.ld_dst + o] = out_val;
        }
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (((size_t) rows * (size_t)(cols / 32) + 15) & ~size_t(15));
}
void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_kernel<kBlockTokens><<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, blk_off);
}
void plan_blocks_w4(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_kernel<kBlockTokensW4><<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, blk_off);
}
void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    auto* c = static_cast<uint8_t*>(act);
    auto* s = c + scale_off(rows, cols);
    dim3 grid((unsigned)((cols / 32 + 7) / 8), (unsigned) rows);
    quantize_mxfp8_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, c, s);
}
void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    auto* c = static_cast<uint8_t*>(act);
    auto* s = c + scale_off(rows, cols);
    dim3 grid((unsigned)((cols / 32 + 7) / 8), (unsigned) rows);
    quantize_mxfp8_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, c, s);
}
void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    auto* c = static_cast<uint8_t*>(act);
    auto* s = c + scale_off(act_rows, cols);
    dim3 grid((unsigned)((cols / 32 + 7) / 8), (unsigned) max_rows);
    quantize_range_mxfp8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, cols, ld, c, s, first, end);
}
void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    write_table_kernel<<<1, (unsigned) t.n, 0, (cudaStream_t) stream>>>(t, dst);
}
#if defined(BASALT_MXFP4_WMMA_GFX1101)
bool detail::try_run_w4_wmma(const Product& p, void* stream) {
    if (!w4_wmma_eligible(p) || !current_device_has_w4_wmma()) return false;
    const dim3 grid((unsigned)(p.w_rows / kW4WmmaCols), (unsigned)(p.blocks * kW4WmmaTiles));
    w4_wmma_gfx1101_kernel<<<grid, 64, 0, (cudaStream_t)stream>>>(p);
    return true;
}
#endif
bool w4_wmma_available() {
#if defined(BASALT_MXFP4_WMMA_GFX1101)
    return current_device_has_w4_wmma();
#else
    return false;
#endif
}

bool try_run_w4_wmma(const Product& p, void* stream) {
#if defined(BASALT_MXFP4_WMMA_GFX1101)
    return detail::try_run_w4_wmma(p, stream);
#else
    (void) p;
    (void) stream;
    return false;
#endif
}

void run(const Product& p, void* stream) {
    if (p.n <= 0 || p.blocks <= 0) return;
#if defined(BASALT_MXFP4_WMMA_GFX1101)
    if (p.prefer_w4_wmma && detail::try_run_w4_wmma(p, stream)) return;
#endif
    const int64_t out_cols = p.swiglu ? (p.w_rows / 2) : p.w_rows;
    if (p.w_mxfp4 || p.relu2_act != nullptr) {
        dim3 grid((unsigned)((out_cols + 255) / 256), (unsigned) p.blocks);
        moe_mxfp8_run_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(p);
        return;
    }
    if (is_gfx12_device() && (p.w_cols & 127) == 0) {
        if (p.blocks > p.n) {
            if (p.swiglu) {
                dim3 grid((unsigned)((out_cols + 63) / 64), (unsigned) p.blocks);
                moe_mxfp8_run_wmma_gfx12_128_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
            } else {
                dim3 grid((unsigned)((out_cols + 127) / 128), (unsigned) p.blocks);
                moe_mxfp8_run_wmma_gfx12_128_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
            }
        } else {
            if (p.swiglu) {
                dim3 grid((unsigned)((out_cols + 63) / 64), (unsigned)(p.blocks * 2));
                moe_mxfp8_run_wmma_gfx12_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
            } else {
                dim3 grid((unsigned)((out_cols + 127) / 128), (unsigned)(p.blocks * 2));
                moe_mxfp8_run_wmma_gfx12_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
            }
        }
        return;
    }
    if (p.swiglu) {
        dim3 grid((unsigned)((out_cols + 31) / 32), (unsigned)(p.blocks * 2));
        moe_mxfp8_run_wmma_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(p);
    } else {
        dim3 grid((unsigned)((out_cols + 63) / 64), (unsigned)(p.blocks * 2));
        moe_mxfp8_run_wmma_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(p);
    }
}

}  // namespace basalt::prefill::mxfp8
#else
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::prefill::mxfp8 {
namespace {

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 128 tokens per CTA
constexpr int kBR = 128;                         // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kBK = 128;                         // 128 K per stage (= 1 block_mxfp8 = 4 x k32 MMA)
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
constexpr int kNS = 2;                           // double-buffered cp.async stages
constexpr int kBlockBytes = 132;                 // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kBRowStride = 144;                 // 16B-aligned staging per weight row (covers pad <= 12 + 132)
constexpr int kACodeBytes = kBT * kBK;           // 16384 B
constexpr int kAScaleBytes = kBT * 4;            // 512 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;
constexpr int kBStage = kBR * kBRowStride;       // 18432 B
constexpr int kSmemBytes = kNS * (kAStage + kBStage);   // 70656 B (< 99 KiB)

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }

template <int KS>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

// ---------------------------------------------------------------------------------------- planning & quantizer

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + kBT - 1) / kBT;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}

// GELU in its tanh form, as the decode path's grouped experts
__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

// One warp processes 128 contiguous elements (4 MXFP8 32-element blocks): 4 elements per thread via vectorized
// float4 / uint2 loads, packed uint32_t (4x E4M3) stores, and 1 coalesced uint32_t (4x UE8M0) scale store per warp.
// `first` / `end` (device): only rows [*first, *end), block x being row *first + x; null: rows [0, rows)
template <typename T>
__global__ void quantize_mxfp8_kernel(const T* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                      const int32_t* __restrict__ first, const int32_t* __restrict__ end) {
    const int gpr = (int) (cols >> 7);   // 128-element groups per row
    const int64_t r = (int64_t) blockIdx.x + (first ? (int64_t) *first : 0);
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= (end ? (int64_t) *end : rows) || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);

    float4 v;
    if constexpr (sizeof(T) == 4) {
        v = *reinterpret_cast<const float4*>(x + r * ld + col);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + r * ld + col);
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }

    const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// ---------------------------------------------------------------------------------------- GEMM

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half;
    float gate_softcap, up_softcap;
    bool gelu;
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

template <bool GATHER, bool SWIGLU>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                           int brow0, int cnt, int first, const uint8_t* a_codes,
                                           const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                           size_t row_bytes, int rb, int half) {
    uint8_t* as = smem + stage * kAStage;
    uint8_t* bs = smem + kNS * kAStage + stage * kBStage;
    const int n_rows = ntiles * kTileTokens;
    for (int i = threadIdx.x; i < n_rows * 8; i += kThreads) {
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa(r, q << 4), a_codes + (size_t) src_row * (size_t) w_cols + (size_t) kt * kBK + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async4(as + kACodeBytes + r * 4, a_scales + (size_t) src_row * (size_t) (w_cols >> 5) + (size_t) kt * 4);
    }
    for (int i = threadIdx.x; i < kBR * 9; i += kThreads) {
        const int row = i / 9, part = i - row * 9;
        const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBlockBytes;
        const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
        cp_async16(bs + row * kBRowStride + part * 16, src_al + part * 16);
    }
}

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBT];

    const int y = blockIdx.y;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int tp = y - a.blk_off[lo];
    const int rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;
    const int ntiles = min(kBlockTiles, (cnt - first + kTileTokens - 1) / kTileTokens);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * kBlockBytes;
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token tiles x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;

    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    float acc[4][4][4] = {};

    if (0 < nkt)
        load_stage<GATHER, SWIGLU>(0, 0, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes, a.a_scales, a.w_cols,
                                   w_src, row_bytes, rb, a.half);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt)
            load_stage<GATHER, SWIGLU>((kt + 1) & 1, kt + 1, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes,
                                       a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        if (live) {
            const int st = kt & 1;
            const uint8_t* as = smem + st * kAStage;
            const uint8_t* bs = smem + kNS * kAStage + st * kBStage;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kACodeBytes);

            unsigned sfa[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) sfa[mt] = asc[warp_m * 64 + mt * 16 + sfa_row];

            unsigned sfb[4];
            const uint8_t* bp[4];
            const unsigned kt_pad = (unsigned) (kt * kBlockBytes);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int pad = (int) ((b_base_mod16[r] + kt_pad) & 15u);
                const uint8_t* p = bs + sr * kBRowStride + pad;
                bp[r] = p + 4;
                unsigned v = *reinterpret_cast<const uint32_t*>(p);
                sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
            }

            auto step = [&]<int KS>() {
                unsigned af[4][4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          smem_addr(as + swa(warp_m * 64 + mt * 16 + a_row, KS * 32 + a_col)));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* q = bp[r] + KS * 32;
                    const unsigned b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                    const unsigned b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) mma_mxfp8<KS>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            step.template operator()<2>();
            step.template operator()<3>();
        }
        __syncthreads();
    }
    cp_wait<0>();

    if (!live) return;

    const int base_m = warp_m * 64 + group;
    if constexpr (SWIGLU) {
        const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
        const float cg = a.gate_softcap, cu = a.up_softcap;
        const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                    const float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(gelu_tanh(g0), u0);
                        v1 = __fmul_rn(gelu_tanh(g1), u1);
                    } else {
                        const float gc0 = scg ? cg * fast_tanh(g0 * inv_cg) : g0;
                        const float gc1 = scg ? cg * fast_tanh(g1 * inv_cg) : g1;
                        const float uc0 = scu ? cu * fast_tanh(u0 * inv_cu) : u0;
                        const float uc1 = scu ? cu * fast_tanh(u1 * inv_cu) : u1;
                        v0 = __fmul_rn(__fmul_rn(gc0, fast_sigmoid(g0)), uc0);
                        v1 = __fmul_rn(__fmul_rn(gc1, fast_sigmoid(g1)), uc1);
                    }
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * (size_t) (cols >> 5); }

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: plan_blocks n=%d", n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, blk_off);
    ck("plan_blocks");
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr);
    ck("quantize_tokens");
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_f16 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<uint16_t><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr);
    ck("quantize_f16");
}

void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_range cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) max_rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, act_rows, cols, ld, codes, codes + scale_off(act_rows, cols), first, end);
    ck("quantize_range");
}

namespace {
__global__ void write_table_kernel(const BlobTable t, unsigned long long* __restrict__ dst) {
    if ((int) threadIdx.x < t.n) dst[threadIdx.x] = (unsigned long long) (uintptr_t) t.blob[threadIdx.x];
}
}  // namespace

void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    if (t.n > kTableMax) {
        basalt::log::error("basalt", "prefill mxfp8: write_table n=%d", t.n);
        std::exit(1);
    }
    write_table_kernel<<<1, kTableMax, 0, (cudaStream_t) stream>>>(t, dst);
    ck("write_table");
}

bool w4_wmma_available() { return false; }
bool try_run_w4_wmma(const Product&, void*) { return false; }

void run(const Product& p, void* stream) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (p.w_rows % kBR != 0 || p.w_cols % kBK != 0 || p.n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: bad shape [%lld x %lld] n=%d",
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) != cudaSuccess) {
                basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(gemm_kernel<true, true>);
        opt(gemm_kernel<false, true>);
        opt(gemm_kernel<true, false>);
        opt(gemm_kernel<false, false>);
        raised[dev].store(true, std::memory_order_release);
    }
    GemmArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + scale_off(p.act_rows, p.w_cols);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    cudaStream_t s = (cudaStream_t) stream;
    if (p.ids && p.swiglu)       gemm_kernel<true, true><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_kernel<false, true><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_kernel<true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else                         gemm_kernel<false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    ck("run");
}

}  // namespace basalt::prefill::mxfp8
#endif  // BASALT_BACKEND_HIP
