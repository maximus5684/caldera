// src/models/qwen4exp/kernels/hc_fp8_mix.cu - the hyper-connection read of a verify window at the 2048-wide shape (hc_lr 256)
// as NInfer's FP8 gated-residual mix chain (Apache-2.0, see THIRD_PARTY_LICENSES), ported verbatim from ninfer
// src/ops/gated_residual/mix/fp8/rtx5090/{fused_prefill.cuh (combine_stream_encode), small.cuh (down_small,
// finish_small_down, grouped_up_kernel), shapes/fused_h2048.cu} and
// mix/fp8/kernel/output.cuh.  The stream route of a few tokens is Basalt's: NInfer's (small_mix.cuh) computes in BF16 on
// CUDA cores, so a token's bits would depend on its window's size.
//
// The matrices are the pack's hc_fp8 copies (E4M3 codes, one BF16 scale a row, rounded once from the checkpoint's BF16).
// The chain at m tokens:
//   m <= 2:   combine_stream_down (the encoded route's combine, codes, down product and SiLU in one kernel) +
//             grouped_up_kernel quantizing the rank vector itself: the same bits as the route below
//   m > 2:    combine_stream_encode (R', the norms, E4M3 codes per K segment, injection dots) + down_small (TMA) +
//             finish_small_down (silu, E4M3 rank vector) + the up product with the fused gate/mix epilogue:
//             grouped_up_kernel in tiles of 16 columns
// Every width takes the same K segments (16 a stream row) and the same up kernel: a token's bits do not depend on its
// window.
//
// Where Basalt's state differs from NInfer's, only the loads and stores at the boundary change: the residual R and
// the block output are FP32 rows (the block output may be the routed experts' combine, formed here), the injection
// coefficients are carried raw (gate 2 sigmoid(inj / 4) applied where read), the norm gain is the FP32 (1 + w), the
// normalized rows the epilogues read are a BF16 copy the combine writes, and the mixed rows are FP32.
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace basalt::kernels {
namespace {

constexpr int kHipWidth = 2048;
constexpr int kHipStreams = 4;
constexpr int kHipTotal = kHipWidth * kHipStreams;   // 8192
constexpr int kHipRank = 256;
constexpr int kHipMaxCols = 512;
constexpr int kHipMaxParts = 16;
constexpr int kHipTileT = 8;
constexpr int kHipDownKSplit = 4;
constexpr int kHipDownKSplitGfx11 = 4;

struct HipQ81Block {
    half2 ds;
    std::int8_t qs[32];
};
static_assert(sizeof(HipQ81Block) == 36 && alignof(HipQ81Block) == 4);

struct HipFp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};

struct HipScratch {
    std::uint16_t* xn;   // [kHipMaxCols][kHipTotal] BF16
    float* lo;           // [kHipMaxCols][kHipRank] FP32
    float* lo_part;      // [kHipDownKSplit][kHipMaxCols][kHipRank] FP32 (split-K WMMA)
    bool is_gfx12;
    bool is_gfx11;
};

std::mutex g_hip_mu;
std::unordered_map<const void*, HipFp8Copy> g_hip_copies;
HipScratch g_hip_scratch[64]{};

HipScratch ensure_hip_scratch() {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    std::lock_guard<std::mutex> lock(g_hip_mu);
    if (g_hip_scratch[dev].xn == nullptr) {
        const size_t xn_bytes = (size_t) kHipMaxCols * kHipTotal * sizeof(std::uint16_t);
        const size_t lo_bytes = (size_t) kHipMaxCols * kHipRank * sizeof(float);
        constexpr int kMaxKSplit = kHipDownKSplitGfx11 > kHipDownKSplit ? kHipDownKSplitGfx11 : kHipDownKSplit;
        const size_t part_bytes = (size_t) kMaxKSplit * kHipMaxCols * kHipRank * sizeof(float);
        std::uint8_t* base = nullptr;
        if (cudaMalloc((void**) &base, xn_bytes + lo_bytes + part_bytes) != cudaSuccess || base == nullptr) {
            basalt::log::error("basalt", "hc_fp8_mix (HIP): failed to allocate %zu bytes scratch",
                               xn_bytes + lo_bytes + part_bytes);
            std::abort();
        }
        g_hip_scratch[dev].xn = reinterpret_cast<std::uint16_t*>(base);
        g_hip_scratch[dev].lo = reinterpret_cast<float*>(base + xn_bytes);
        g_hip_scratch[dev].lo_part = reinterpret_cast<float*>(base + xn_bytes + lo_bytes);
        hipDeviceProp_t prop{};
        const bool ok_prop = (hipGetDeviceProperties(&prop, dev) == hipSuccess);
        g_hip_scratch[dev].is_gfx12 = ok_prop && std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
        g_hip_scratch[dev].is_gfx11 = ok_prop && std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
    }
    return g_hip_scratch[dev];
}

__device__ __forceinline__ float hip_bf16_to_f32(std::uint16_t b) {
    return __uint_as_float((std::uint32_t) b << 16);
}

__device__ __forceinline__ std::uint16_t hip_f32_to_bf16_rn(float f) {
    std::uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (std::uint16_t) (u >> 16);
}

__device__ __forceinline__ float hip_e4m3_to_f32(std::uint8_t c) {
    const std::uint32_t e = (c >> 3) & 0xfu;
    const std::uint32_t m = c & 0x7u;
    if (e == 0u) {
        const float v = (float) m * (1.0f / 512.0f);
        return (c & 0x80u) ? -v : v;
    }
    const std::uint32_t bits = ((std::uint32_t) (c & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

#if defined(__gfx1200__) || defined(__gfx1201__)
#define BASALT_HIP_HW_FP8 1
__device__ __forceinline__ void hip_e4m3x4_to_f32(std::uint32_t p, float& f0, float& f1, float& f2, float& f3) {
    const auto lo2 = __builtin_amdgcn_cvt_pk_f32_fp8(p, false);
    const auto hi2 = __builtin_amdgcn_cvt_pk_f32_fp8(p, true);
    f0 = lo2[0]; f1 = lo2[1]; f2 = hi2[0]; f3 = hi2[1];
}
#else
#define BASALT_HIP_HW_FP8 0
__device__ __forceinline__ float hip_e4m3_to_f32_alu(std::uint8_t c) {
    const std::uint32_t s = (std::uint32_t) (c & 0x80u) << 24;
    const std::uint32_t u = (std::uint32_t) (c & 0x7fu) << 20;
    const std::uint32_t norm = s | (0x3c000000u + u);
    const float sub = __uint_as_float(s | __float_as_uint(__uint_as_float(0x3c800000u | u) - 0.015625f));
    return (c & 0x78u) ? __uint_as_float(norm) : sub;
}
__device__ __forceinline__ std::uint16_t hip_e4m3_to_f16_bits(std::uint8_t c) {
    const std::uint32_t sign = (std::uint32_t) (c & 0x80u) << 8;
    const std::uint32_t e = (c >> 3) & 0xfu;
    const std::uint32_t m = c & 0x7u;
    if (e != 0u) return (std::uint16_t) (sign | ((e + 8u) << 10) | (m << 7));
    if (m == 0u) return (std::uint16_t) sign;
    const int lz = __clz(m) - 29;
    return (std::uint16_t) (sign | ((8u - (std::uint32_t) lz) << 10) | (((m << (lz + 1)) & 7u) << 7));
}
#endif

__device__ __forceinline__ float hip_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float hip_warp32_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

struct HipInputs {
    const float* R;
    float* R_out;
    const float* bo;
    const float* c_parts;
    const float* c_w;
    const float* c_shared;
    int c_k;
    const float* inj_prev;
    const float* w_norm;
    float eps;
    int T;
    int mode;   // 0 = None, 1 = Block, 2 = Parts
};

__global__ void __launch_bounds__(256)
hip_hc_combine_norm_kernel(HipInputs in, std::uint16_t* __restrict__ xn_out) {
    const int s = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const std::int64_t row = (std::int64_t) t * kHipStreams + s;
    const float gate = in.mode != 0 ? 2.0f * hip_sigmoid(in.inj_prev[row] * 0.25f) : 0.0f;

    float4 v0, v1;
    const float4* Rp = reinterpret_cast<const float4*>(in.R + row * kHipWidth);
    const int i0 = tid;
    const int i1 = tid + 256;
    v0 = Rp[i0];
    v1 = Rp[i1];
    if (in.mode == 1) {
        const float4* Bp = reinterpret_cast<const float4*>(in.bo + (std::int64_t) t * kHipWidth);
        const float4 b0 = Bp[i0], b1 = Bp[i1];
        v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
        v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
        v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
        v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
    } else if (in.mode == 2) {
        const float* pbase = in.c_parts + (std::int64_t) t * in.c_k * kHipWidth;
        const float* w = in.c_w + (std::int64_t) t * in.c_k;
        const float4* p0 = reinterpret_cast<const float4*>(pbase);
        float4 b0 = p0[i0], b1 = p0[i1];
        const float w0 = w[0];
        b0.x *= w0; b0.y *= w0; b0.z *= w0; b0.w *= w0;
        b1.x *= w0; b1.y *= w0; b1.z *= w0; b1.w *= w0;
        for (int j = 1; j < in.c_k; ++j) {
            const float wj = w[j];
            const float4* pj = reinterpret_cast<const float4*>(pbase + (std::int64_t) j * kHipWidth);
            const float4 c0 = pj[i0], c1 = pj[i1];
            b0.x = fmaf(c0.x, wj, b0.x); b0.y = fmaf(c0.y, wj, b0.y);
            b0.z = fmaf(c0.z, wj, b0.z); b0.w = fmaf(c0.w, wj, b0.w);
            b1.x = fmaf(c1.x, wj, b1.x); b1.y = fmaf(c1.y, wj, b1.y);
            b1.z = fmaf(c1.z, wj, b1.z); b1.w = fmaf(c1.w, wj, b1.w);
        }
        if (in.c_shared != nullptr) {
            const float4* sp = reinterpret_cast<const float4*>(in.c_shared + (std::int64_t) t * kHipWidth);
            const float4 s0 = sp[i0], s1 = sp[i1];
            b0.x += s0.x; b0.y += s0.y; b0.z += s0.z; b0.w += s0.w;
            b1.x += s1.x; b1.y += s1.y; b1.z += s1.z; b1.w += s1.w;
        }
        v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
        v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
        v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
        v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
    }
    if (in.mode != 0 && in.R_out != nullptr) {
        float4* Rop = reinterpret_cast<float4*>(in.R_out + row * kHipWidth);
        Rop[i0] = v0;
        Rop[i1] = v1;
    }

    float sum = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
              + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    sum = hip_warp32_sum(sum);
    __shared__ float s_wsum[8];
    if (lane == 0) s_wsum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? s_wsum[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) s_wsum[0] = rsqrtf(tot / (float) kHipWidth + in.eps);
    }
    __syncthreads();
    const float inv = s_wsum[0];

    const float4* Wp = reinterpret_cast<const float4*>(in.w_norm + (std::int64_t) s * kHipWidth);
    const float4 g0 = Wp[i0], g1 = Wp[i1];
    uint2* Xp = reinterpret_cast<uint2*>(xn_out + row * kHipWidth);
    uint2 o0, o1;
    o0.x = (std::uint32_t) hip_f32_to_bf16_rn(v0.x * inv * g0.x) | ((std::uint32_t) hip_f32_to_bf16_rn(v0.y * inv * g0.y) << 16);
    o0.y = (std::uint32_t) hip_f32_to_bf16_rn(v0.z * inv * g0.z) | ((std::uint32_t) hip_f32_to_bf16_rn(v0.w * inv * g0.w) << 16);
    o1.x = (std::uint32_t) hip_f32_to_bf16_rn(v1.x * inv * g1.x) | ((std::uint32_t) hip_f32_to_bf16_rn(v1.y * inv * g1.y) << 16);
    o1.y = (std::uint32_t) hip_f32_to_bf16_rn(v1.z * inv * g1.z) | ((std::uint32_t) hip_f32_to_bf16_rn(v1.w * inv * g1.w) << 16);
    Xp[i0] = o0;
    Xp[i1] = o1;
}

template <int NT>
#if defined(BASALT_HIP_GFX103)
__global__ void __launch_bounds__(256, 4)
#else
__global__ void __launch_bounds__(256)
#endif
hip_hc_down_inject_fast_kernel(const std::uint16_t* __restrict__ xn,
                               const std::uint8_t* __restrict__ down_codes,
                               const std::uint16_t* __restrict__ down_scales,
                               const std::uint16_t* __restrict__ w_inject,
                               float* __restrict__ lo_out,
                               float* __restrict__ inject_out,
                               int T) {
    constexpr int kArr = (NT > 0) ? NT : kHipTileT;
    __shared__ float s_wsum[kArr][8];
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int t0 = (int) blockIdx.y * kHipTileT;
    const int nt = (NT == 0) ? ((T - t0) < kHipTileT ? (T - t0) : kHipTileT) : NT;
    const int b = (int) blockIdx.x;

    float acc[kArr];
#pragma unroll
    for (int ti = 0; ti < kArr; ++ti) acc[ti] = 0.0f;

    if (b < kHipRank) {
#if !BASALT_HIP_HW_FP8
        __shared__ float s_e4m3[256];
        s_e4m3[tid] = hip_e4m3_to_f32_alu((std::uint8_t) tid);
        __syncthreads();
#endif
        const int row = b;
        const uint4* w16 = reinterpret_cast<const uint4*>(down_codes + (std::size_t) row * kHipTotal);
        // 256 threads * 16 bytes = 4096 bytes/iter -> 2 iterations cover all 8192 bytes!
#if defined(BASALT_HIP_GFX103) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int it = 0; it < 2; ++it) {
            const int j = tid + it * 256;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 pv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(w16 + j));
            const uint4 pk = make_uint4(pv[0], pv[1], pv[2], pv[3]);
#else
            const uint4 pk = w16[j];
#endif
            const std::uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
            float wf[16];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const std::uint32_t p = ws[q];
#if BASALT_HIP_HW_FP8
                hip_e4m3x4_to_f32(p, wf[q * 4 + 0], wf[q * 4 + 1], wf[q * 4 + 2], wf[q * 4 + 3]);
#else
                wf[q * 4 + 0] = s_e4m3[p & 0xffu];
                wf[q * 4 + 1] = s_e4m3[(p >> 8) & 0xffu];
                wf[q * 4 + 2] = s_e4m3[(p >> 16) & 0xffu];
                wf[q * 4 + 3] = s_e4m3[p >> 24];
#endif
            }
            const int k = j * 16;
#if defined(BASALT_HIP_GFX103)
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int ti = 0; ti < kArr; ++ti) {
                if (NT == 0 && ti >= nt) break;
                const uint4* xp = reinterpret_cast<const uint4*>(xn + (std::size_t) (t0 + ti) * kHipTotal + k);
                const uint4 x0 = xp[0];
                const uint4 x1 = xp[1];
                float a = acc[ti];
                a = fmaf(wf[0], hip_bf16_to_f32((std::uint16_t) (x0.x & 0xffffu)), a);
                a = fmaf(wf[1], hip_bf16_to_f32((std::uint16_t) (x0.x >> 16)), a);
                a = fmaf(wf[2], hip_bf16_to_f32((std::uint16_t) (x0.y & 0xffffu)), a);
                a = fmaf(wf[3], hip_bf16_to_f32((std::uint16_t) (x0.y >> 16)), a);
                a = fmaf(wf[4], hip_bf16_to_f32((std::uint16_t) (x0.z & 0xffffu)), a);
                a = fmaf(wf[5], hip_bf16_to_f32((std::uint16_t) (x0.z >> 16)), a);
                a = fmaf(wf[6], hip_bf16_to_f32((std::uint16_t) (x0.w & 0xffffu)), a);
                a = fmaf(wf[7], hip_bf16_to_f32((std::uint16_t) (x0.w >> 16)), a);
                a = fmaf(wf[8], hip_bf16_to_f32((std::uint16_t) (x1.x & 0xffffu)), a);
                a = fmaf(wf[9], hip_bf16_to_f32((std::uint16_t) (x1.x >> 16)), a);
                a = fmaf(wf[10], hip_bf16_to_f32((std::uint16_t) (x1.y & 0xffffu)), a);
                a = fmaf(wf[11], hip_bf16_to_f32((std::uint16_t) (x1.y >> 16)), a);
                a = fmaf(wf[12], hip_bf16_to_f32((std::uint16_t) (x1.z & 0xffffu)), a);
                a = fmaf(wf[13], hip_bf16_to_f32((std::uint16_t) (x1.z >> 16)), a);
                a = fmaf(wf[14], hip_bf16_to_f32((std::uint16_t) (x1.w & 0xffffu)), a);
                a = fmaf(wf[15], hip_bf16_to_f32((std::uint16_t) (x1.w >> 16)), a);
                acc[ti] = a;
            }
        }
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) {
            if (NT == 0 && ti >= nt) break;
            const float ws = hip_warp32_sum(acc[ti]);
            if (lane == 0) s_wsum[ti][warp] = ws;
        }
        __syncthreads();
        if (tid < nt) {
            const float s = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3]
                          + s_wsum[tid][4] + s_wsum[tid][5] + s_wsum[tid][6] + s_wsum[tid][7];
            const float z = s * (hip_bf16_to_f32(down_scales[row]) * 0.25f);
            lo_out[(std::size_t) (t0 + tid) * kHipRank + row] = z * hip_sigmoid(z);
        }
    } else {
        const int row = b - kHipRank;
        if (w_inject == nullptr || row >= kHipStreams) return;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_inject + (std::size_t) row * kHipTotal);
#if defined(BASALT_HIP_GFX103)
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int it = 0; it < 4; ++it) {
            const int j = tid + it * 256;
            const uint4 wp = w8[j];
            const float wf0 = hip_bf16_to_f32((std::uint16_t) (wp.x & 0xffffu));
            const float wf1 = hip_bf16_to_f32((std::uint16_t) (wp.x >> 16));
            const float wf2 = hip_bf16_to_f32((std::uint16_t) (wp.y & 0xffffu));
            const float wf3 = hip_bf16_to_f32((std::uint16_t) (wp.y >> 16));
            const float wf4 = hip_bf16_to_f32((std::uint16_t) (wp.z & 0xffffu));
            const float wf5 = hip_bf16_to_f32((std::uint16_t) (wp.z >> 16));
            const float wf6 = hip_bf16_to_f32((std::uint16_t) (wp.w & 0xffffu));
            const float wf7 = hip_bf16_to_f32((std::uint16_t) (wp.w >> 16));
            const int k = j * 8;
#if defined(BASALT_HIP_GFX103)
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int ti = 0; ti < kArr; ++ti) {
                if (NT == 0 && ti >= nt) break;
                const uint4 xp = *reinterpret_cast<const uint4*>(xn + (std::size_t) (t0 + ti) * kHipTotal + k);
                float a = acc[ti];
                a = fmaf(wf0, hip_bf16_to_f32((std::uint16_t) (xp.x & 0xffffu)), a);
                a = fmaf(wf1, hip_bf16_to_f32((std::uint16_t) (xp.x >> 16)), a);
                a = fmaf(wf2, hip_bf16_to_f32((std::uint16_t) (xp.y & 0xffffu)), a);
                a = fmaf(wf3, hip_bf16_to_f32((std::uint16_t) (xp.y >> 16)), a);
                a = fmaf(wf4, hip_bf16_to_f32((std::uint16_t) (xp.z & 0xffffu)), a);
                a = fmaf(wf5, hip_bf16_to_f32((std::uint16_t) (xp.z >> 16)), a);
                a = fmaf(wf6, hip_bf16_to_f32((std::uint16_t) (xp.w & 0xffffu)), a);
                a = fmaf(wf7, hip_bf16_to_f32((std::uint16_t) (xp.w >> 16)), a);
                acc[ti] = a;
            }
        }
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) {
            if (NT == 0 && ti >= nt) break;
            const float ws = hip_warp32_sum(acc[ti]);
            if (lane == 0) s_wsum[ti][warp] = ws;
        }
        __syncthreads();
        if (tid < nt) {
            const float s = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3]
                          + s_wsum[tid][4] + s_wsum[tid][5] + s_wsum[tid][6] + s_wsum[tid][7];
            inject_out[(std::size_t) (t0 + tid) * kHipStreams + row] = s;
        }
    }
}

__device__ unsigned g_hip_q8_cnt[kHipWidth / 32];
__device__ unsigned g_hip_cn_done = 0u;
__device__ unsigned g_hip_dn_done = 0u;
__device__ unsigned g_hip_cn_exit = 0u;

// Fused T == 1 combine_norm + down_inject + up_mix (+ optional q8_1) persistent kernel for gfx11.
// Requires gridDim.x <= max_resident_blocks (checked on host before launch).
// Eliminates 2 kernel launches per HC transition (162 launches/token) and all q8_1 atomic fences.
__global__ void __launch_bounds__(256)
hip_hc_combine_down_inject_t1_kernel(HipInputs in,
                                     std::uint16_t* __restrict__ xn,
                                     const std::uint8_t* __restrict__ down_codes,
                                     const std::uint16_t* __restrict__ down_scales,
                                     const std::uint16_t* __restrict__ w_inject,
                                     const std::uint8_t* __restrict__ up_codes,
                                     const std::uint16_t* __restrict__ up_scales,
                                     float* __restrict__ lo_out,
                                     float* __restrict__ inject_out,
                                     float* __restrict__ mixed_out,
                                     HipQ81Block* __restrict__ xq_out,
                                     int down_blocks) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_wsum[8];

    // Phase 0: blocks 0..3 run combine_norm for streams s = 0..3 (T == 1, t == 0).
    if ((int) blockIdx.x < kHipStreams) {
        const int s = (int) blockIdx.x;
        const std::int64_t row = s;
        const float gate = in.mode != 0 ? 2.0f * hip_sigmoid(in.inj_prev[row] * 0.25f) : 0.0f;

        const float4* Rp = reinterpret_cast<const float4*>(in.R + row * kHipWidth);
        const int i0 = tid;
        const int i1 = tid + 256;
        float4 v0 = Rp[i0];
        float4 v1 = Rp[i1];
        if (in.mode == 1) {
            const float4* Bp = reinterpret_cast<const float4*>(in.bo);
            const float4 b0 = Bp[i0], b1 = Bp[i1];
            v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
            v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
            v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
            v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
        } else if (in.mode == 2) {
            const float* pbase = in.c_parts;
            const float* w = in.c_w;
            const float4* p0 = reinterpret_cast<const float4*>(pbase);
            float4 b0 = p0[i0], b1 = p0[i1];
            const float w0 = w[0];
            b0.x *= w0; b0.y *= w0; b0.z *= w0; b0.w *= w0;
            b1.x *= w0; b1.y *= w0; b1.z *= w0; b1.w *= w0;
            for (int j = 1; j < in.c_k; ++j) {
                const float wj = w[j];
                const float4* pj = reinterpret_cast<const float4*>(pbase + (std::int64_t) j * kHipWidth);
                const float4 c0 = pj[i0], c1 = pj[i1];
                b0.x = fmaf(c0.x, wj, b0.x); b0.y = fmaf(c0.y, wj, b0.y);
                b0.z = fmaf(c0.z, wj, b0.z); b0.w = fmaf(c0.w, wj, b0.w);
                b1.x = fmaf(c1.x, wj, b1.x); b1.y = fmaf(c1.y, wj, b1.y);
                b1.z = fmaf(c1.z, wj, b1.z); b1.w = fmaf(c1.w, wj, b1.w);
            }
            if (in.c_shared != nullptr) {
                const float4* sp = reinterpret_cast<const float4*>(in.c_shared);
                const float4 s0 = sp[i0], s1 = sp[i1];
                b0.x += s0.x; b0.y += s0.y; b0.z += s0.z; b0.w += s0.w;
                b1.x += s1.x; b1.y += s1.y; b1.z += s1.z; b1.w += s1.w;
            }
            v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
            v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
            v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
            v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
        }
        if (in.mode != 0 && in.R_out != nullptr) {
            float4* Rop = reinterpret_cast<float4*>(in.R_out + row * kHipWidth);
            Rop[i0] = v0;
            Rop[i1] = v1;
        }

        float sum = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                  + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
        sum = hip_warp32_sum(sum);
        if (lane == 0) s_wsum[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float tot = lane < 8 ? s_wsum[lane] : 0.0f;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
            if (lane == 0) s_wsum[0] = rsqrtf(tot / (float) kHipWidth + in.eps);
        }
        __syncthreads();
        const float inv = s_wsum[0];

        const float4* Wp = reinterpret_cast<const float4*>(in.w_norm + (std::int64_t) s * kHipWidth);
        const float4 g0 = Wp[i0], g1 = Wp[i1];
        uint2* Xp = reinterpret_cast<uint2*>(xn + row * kHipWidth);
        uint2 o0, o1;
        o0.x = (std::uint32_t) hip_f32_to_bf16_rn(v0.x * inv * g0.x) | ((std::uint32_t) hip_f32_to_bf16_rn(v0.y * inv * g0.y) << 16);
        o0.y = (std::uint32_t) hip_f32_to_bf16_rn(v0.z * inv * g0.z) | ((std::uint32_t) hip_f32_to_bf16_rn(v0.w * inv * g0.w) << 16);
        o1.x = (std::uint32_t) hip_f32_to_bf16_rn(v1.x * inv * g1.x) | ((std::uint32_t) hip_f32_to_bf16_rn(v1.y * inv * g1.y) << 16);
        o1.y = (std::uint32_t) hip_f32_to_bf16_rn(v1.z * inv * g1.z) | ((std::uint32_t) hip_f32_to_bf16_rn(v1.w * inv * g1.w) << 16);
        Xp[i0] = o0;
        Xp[i1] = o1;

        __threadfence();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(&g_hip_cn_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    // Wait until all 4 streams have published xn (and LUT init is visible in this block).
    if (tid == 0) {
        while (__hip_atomic_load(&g_hip_cn_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned) kHipStreams) {
        }
    }
    __syncthreads();

    // Hoist all 32 BF16 elements of xn owned by this thread once into registers.
    const uint4* xp0 = reinterpret_cast<const uint4*>(xn + tid * 16);
    const uint4* xp1 = reinterpret_cast<const uint4*>(xn + (tid + 256) * 16);
    const uint4 x0_0 = xp0[0], x1_0 = xp0[1];
    const uint4 x0_1 = xp1[0], x1_1 = xp1[1];

    // Phase 1: persistent loop over down_codes rows (0..255) and inject rows (256..259).
    for (int b = (int) blockIdx.x; b < down_blocks; b += (int) gridDim.x) {
        float acc = 0.0f;
        if (b < kHipRank) {
            const int row = b;
            const uint4* w16 = reinterpret_cast<const uint4*>(down_codes + (std::size_t) row * kHipTotal);
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 pv0 = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(w16 + tid));
            const v4u32 pv1 = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(w16 + tid + 256));
            const uint4 pks[2] = {make_uint4(pv0[0], pv0[1], pv0[2], pv0[3]),
                                  make_uint4(pv1[0], pv1[1], pv1[2], pv1[3])};
#else
            const uint4 pks[2] = {w16[tid], w16[tid + 256]};
#endif
            const uint4 xs0[2] = {x0_0, x0_1};
            const uint4 xs1[2] = {x1_0, x1_1};
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const std::uint32_t ws[4] = {pks[it].x, pks[it].y, pks[it].z, pks[it].w};
                float wf[16];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const std::uint32_t p = ws[q];
#if BASALT_HIP_HW_FP8
                    hip_e4m3x4_to_f32(p, wf[q * 4 + 0], wf[q * 4 + 1], wf[q * 4 + 2], wf[q * 4 + 3]);
#else
                    wf[q * 4 + 0] = hip_e4m3_to_f32_alu((std::uint8_t) (p & 0xffu));
                    wf[q * 4 + 1] = hip_e4m3_to_f32_alu((std::uint8_t) ((p >> 8) & 0xffu));
                    wf[q * 4 + 2] = hip_e4m3_to_f32_alu((std::uint8_t) ((p >> 16) & 0xffu));
                    wf[q * 4 + 3] = hip_e4m3_to_f32_alu((std::uint8_t) (p >> 24));
#endif
                }
                const uint4 x0 = xs0[it];
                const uint4 x1 = xs1[it];
                acc = fmaf(wf[0], hip_bf16_to_f32((std::uint16_t) (x0.x & 0xffffu)), acc);
                acc = fmaf(wf[1], hip_bf16_to_f32((std::uint16_t) (x0.x >> 16)), acc);
                acc = fmaf(wf[2], hip_bf16_to_f32((std::uint16_t) (x0.y & 0xffffu)), acc);
                acc = fmaf(wf[3], hip_bf16_to_f32((std::uint16_t) (x0.y >> 16)), acc);
                acc = fmaf(wf[4], hip_bf16_to_f32((std::uint16_t) (x0.z & 0xffffu)), acc);
                acc = fmaf(wf[5], hip_bf16_to_f32((std::uint16_t) (x0.z >> 16)), acc);
                acc = fmaf(wf[6], hip_bf16_to_f32((std::uint16_t) (x0.w & 0xffffu)), acc);
                acc = fmaf(wf[7], hip_bf16_to_f32((std::uint16_t) (x0.w >> 16)), acc);
                acc = fmaf(wf[8], hip_bf16_to_f32((std::uint16_t) (x1.x & 0xffffu)), acc);
                acc = fmaf(wf[9], hip_bf16_to_f32((std::uint16_t) (x1.x >> 16)), acc);
                acc = fmaf(wf[10], hip_bf16_to_f32((std::uint16_t) (x1.y & 0xffffu)), acc);
                acc = fmaf(wf[11], hip_bf16_to_f32((std::uint16_t) (x1.y >> 16)), acc);
                acc = fmaf(wf[12], hip_bf16_to_f32((std::uint16_t) (x1.z & 0xffffu)), acc);
                acc = fmaf(wf[13], hip_bf16_to_f32((std::uint16_t) (x1.z >> 16)), acc);
                acc = fmaf(wf[14], hip_bf16_to_f32((std::uint16_t) (x1.w & 0xffffu)), acc);
                acc = fmaf(wf[15], hip_bf16_to_f32((std::uint16_t) (x1.w >> 16)), acc);
            }
            const float ws = hip_warp32_sum(acc);
            if (lane == 0) s_wsum[warp] = ws;
            __syncthreads();
            if (tid == 0) {
                const float s = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]
                              + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
                const float z = s * (hip_bf16_to_f32(down_scales[row]) * 0.25f);
                lo_out[row] = z * hip_sigmoid(z);
            }
            __syncthreads();
        } else {
            const int row = b - kHipRank;
            if (w_inject != nullptr && row < kHipStreams) {
                const uint4* w8 = reinterpret_cast<const uint4*>(w_inject + (std::size_t) row * kHipTotal);
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int j = tid + it * 256;
                    const uint4 wp = w8[j];
                    const uint4 xp = *reinterpret_cast<const uint4*>(xn + j * 8);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.x & 0xffffu)), hip_bf16_to_f32((std::uint16_t) (xp.x & 0xffffu)), acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.x >> 16)),     hip_bf16_to_f32((std::uint16_t) (xp.x >> 16)),     acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.y & 0xffffu)), hip_bf16_to_f32((std::uint16_t) (xp.y & 0xffffu)), acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.y >> 16)),     hip_bf16_to_f32((std::uint16_t) (xp.y >> 16)),     acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.z & 0xffffu)), hip_bf16_to_f32((std::uint16_t) (xp.z & 0xffffu)), acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.z >> 16)),     hip_bf16_to_f32((std::uint16_t) (xp.z >> 16)),     acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.w & 0xffffu)), hip_bf16_to_f32((std::uint16_t) (xp.w & 0xffffu)), acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.w >> 16)),     hip_bf16_to_f32((std::uint16_t) (xp.w >> 16)),     acc);
                }
                const float ws = hip_warp32_sum(acc);
                if (lane == 0) s_wsum[warp] = ws;
                __syncthreads();
                if (tid == 0) {
                    const float s = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]
                                  + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
                    inject_out[row] = s;
                }
                __syncthreads();
            }
        }
    }

    // Wait until all blocks finish Phase 1 (lo_out is complete in global memory).
    if (tid == 0) {
        __threadfence();
        __hip_atomic_fetch_add(&g_hip_dn_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(&g_hip_dn_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < gridDim.x) {
        }
    }
    __syncthreads();

    // Phase 2: up_mix (+ optional q8_1) reusing s_e4m3_lut already in LDS.
    // 128 blocks x 16 columns keeps all 96 CUs active in parallel; pairs of 16-col blocks
    // coordinate once per 32-col q8_1 block when xq_out != nullptr.
    if ((int) blockIdx.x < (kHipWidth / 16)) {
        const int hw = tid >> 4;   // 0..15 = column within 16-col tile
        const int hl = tid & 15;   // 0..15 = 16-byte chunk along kHipRank (256)
        const int k = hl * 16;
        const float4* lp = reinterpret_cast<const float4*>(lo_out + k);
        const float4 ls[4] = {lp[0], lp[1], lp[2], lp[3]};
        __shared__ int s_do_q8;

        auto hw16_sum = [](float v) -> float {
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };

        for (int ib = (int) blockIdx.x; ib < (kHipWidth / 16); ib += (int) gridDim.x) {
            const int col = ib * 16 + hw;
            uint4 pks[kHipStreams];
#pragma unroll
            for (int s = 0; s < kHipStreams; ++s) {
                const int n = s * kHipWidth + col;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
                using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
                const v4u32 pv = __builtin_nontemporal_load(
                    reinterpret_cast<const v4u32*>(up_codes + (std::size_t) n * kHipRank) + hl);
                pks[s] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
#else
                pks[s] = reinterpret_cast<const uint4*>(up_codes + (std::size_t) n * kHipRank)[hl];
#endif
            }
            float g[kHipStreams];
#pragma unroll
            for (int s = 0; s < kHipStreams; ++s) {
                const int n = s * kHipWidth + col;
                const std::uint32_t ws[4] = {pks[s].x, pks[s].y, pks[s].z, pks[s].w};
                float a = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const std::uint32_t p = ws[q];
                    float wf0, wf1, wf2, wf3;
#if BASALT_HIP_HW_FP8
                    hip_e4m3x4_to_f32(p, wf0, wf1, wf2, wf3);
#else
                    wf0 = hip_e4m3_to_f32_alu((std::uint8_t) (p & 0xffu));
                    wf1 = hip_e4m3_to_f32_alu((std::uint8_t) ((p >> 8) & 0xffu));
                    wf2 = hip_e4m3_to_f32_alu((std::uint8_t) ((p >> 16) & 0xffu));
                    wf3 = hip_e4m3_to_f32_alu((std::uint8_t) (p >> 24));
#endif
                    a = (q == 0) ? (wf0 * ls[0].x) : fmaf(wf0, ls[q].x, a);
                    a = fmaf(wf1, ls[q].y, a);
                    a = fmaf(wf2, ls[q].z, a);
                    a = fmaf(wf3, ls[q].w, a);
                }
                const float sum = hw16_sum(a);
                if (hl == 0) {
                    const float scale = hip_bf16_to_f32(up_scales[n]);
                    const float x = hip_bf16_to_f32(xn[n]);
                    g[s] = __fmul_rn(x, hip_sigmoid(sum * scale));
                }
            }
            if (hl == 0) {
                mixed_out[col] = 0.25f * (((g[0] + g[1]) + g[2]) + g[3]);
            }
            if (xq_out != nullptr) {
                __threadfence();
                __syncthreads();
                const int qb = ib >> 1;
                if (tid == 0) {
                    const unsigned prev =
                        __hip_atomic_fetch_add(&g_hip_q8_cnt[qb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    s_do_q8 = (prev == 1u) ? 1 : 0;
                    if (prev == 1u) {
                        __hip_atomic_store(&g_hip_q8_cnt[qb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
                __syncthreads();
                if (s_do_q8 && tid < 32) {
                    const volatile float* vm = mixed_out;
                    const float xi = vm[qb * 32 + tid];
                    float amax = fabsf(xi);
                    float sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float d = q8_1_finite(amax / 127.0f);
                    const std::int8_t q = q8_1_quant(xi, d, amax);
                    xq_out[qb].qs[tid] = q;
                    if (tid == 0) xq_out[qb].ds = q8_1_ds(d, sum);
                }
            }
        }
    }

    // Last block to exit resets all counters before the next launch begins.
    if (tid == 0) {
        if (__hip_atomic_fetch_add(&g_hip_cn_exit, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1u) {
            __hip_atomic_store(&g_hip_cn_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_hip_dn_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_hip_cn_exit, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

__global__ void __launch_bounds__(128)
hip_hc_up_mix_t1_q8_kernel(const std::uint16_t* __restrict__ xn,
                           const float* __restrict__ lo,
                           const std::uint8_t* __restrict__ up_codes,
                           const std::uint16_t* __restrict__ up_scales,
                           float* __restrict__ mixed_out,
                           HipQ81Block* __restrict__ xq_out) {
    // 256 blocks (COLS=8) x 128 threads (8 half-warps of 16 lanes) keeps all CUs busy;
    // the 4th block to finish each 32-column q8_1 block quantizes it in warp 0.
    constexpr int COLS = 8;
    const int tid = (int) threadIdx.x;
    const int hw = tid >> 4;   // 0..7 = column within block
    const int hl = tid & 15;   // 0..15 = 16-byte chunk along kHipRank (256)
    const int d0 = (int) blockIdx.x * COLS;
    const int k = hl * 16;

    auto hw16_sum = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    };

    const float4* lp = reinterpret_cast<const float4*>(lo + k);
    const float4 ls[4] = {lp[0], lp[1], lp[2], lp[3]};

    uint4 pks[kHipStreams];
#pragma unroll
    for (int s = 0; s < kHipStreams; ++s) {
        const int n = s * kHipWidth + d0 + hw;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
        const v4u32 pv = __builtin_nontemporal_load(
            reinterpret_cast<const v4u32*>(up_codes + (std::size_t) n * kHipRank) + hl);
        pks[s] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
#else
        pks[s] = reinterpret_cast<const uint4*>(up_codes + (std::size_t) n * kHipRank)[hl];
#endif
    }

    float g[kHipStreams];
#pragma unroll
    for (int s = 0; s < kHipStreams; ++s) {
        const int n = s * kHipWidth + d0 + hw;
        const std::uint32_t ws[4] = {pks[s].x, pks[s].y, pks[s].z, pks[s].w};
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const std::uint32_t p = ws[q];
            float wf0, wf1, wf2, wf3;
#if BASALT_HIP_HW_FP8
            hip_e4m3x4_to_f32(p, wf0, wf1, wf2, wf3);
#else
            wf0 = hip_e4m3_to_f32_alu((std::uint8_t) (p & 0xffu));
            wf1 = hip_e4m3_to_f32_alu((std::uint8_t) ((p >> 8) & 0xffu));
            wf2 = hip_e4m3_to_f32_alu((std::uint8_t) ((p >> 16) & 0xffu));
            wf3 = hip_e4m3_to_f32_alu((std::uint8_t) (p >> 24));
#endif
            a = (q == 0) ? (wf0 * ls[0].x) : fmaf(wf0, ls[q].x, a);
            a = fmaf(wf1, ls[q].y, a);
            a = fmaf(wf2, ls[q].z, a);
            a = fmaf(wf3, ls[q].w, a);
        }
        const float sum = hw16_sum(a);
        if (hl == 0) {
            const float scale = hip_bf16_to_f32(up_scales[n]);
            const float x = hip_bf16_to_f32(xn[n]);
            g[s] = __fmul_rn(x, hip_sigmoid(sum * scale));
        }
    }

    if (hl == 0) {
        mixed_out[d0 + hw] = 0.25f * (((g[0] + g[1]) + g[2]) + g[3]);
    }
    if (xq_out != nullptr) {
        __shared__ int s_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int ib = d0 >> 5;
            s_last = (atomicInc(&g_hip_q8_cnt[ib], 3u) == 3u) ? 1 : 0;
        }
        __syncthreads();
        if (s_last && tid < 32) {
            const int ib = d0 >> 5;
            const float xi = *reinterpret_cast<const volatile float*>(mixed_out + ib * 32 + tid);
            float amax = fabsf(xi);
            float sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const std::int8_t q = q8_1_quant(xi, d, amax);
            xq_out[ib].qs[tid] = q;
            if (tid == 0) xq_out[ib].ds = q8_1_ds(d, sum);
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(128)
hip_hc_up_mix_fast_kernel(const std::uint16_t* __restrict__ xn,
                          const float* __restrict__ lo,
                          const std::uint8_t* __restrict__ up_codes,
                          const std::uint16_t* __restrict__ up_scales,
                          float* __restrict__ mixed_out,
                          HipQ81Block* __restrict__ xq_out,
                          int T) {
    // 256 blocks (COLS=8) x 128 threads (8 half-warps of 16 lanes):
    // Each half-warp reads 16 lanes x 16 bytes (v4u32) = 256 bytes = 1 full row per load,
    // and owns 4 rows (one per stream s=0..3) for a single column dd = hw.
    constexpr int COLS = 8;
    constexpr int kArr = (NT > 0) ? NT : kHipTileT;
    __shared__ float s_g[kArr][kHipStreams][COLS];

    const int tid = (int) threadIdx.x;
    const int hw = tid >> 4;   // 0..7 = column dd
    const int hl = tid & 15;   // 0..15 = 16-byte chunk along kHipRank (256)
    const int d0 = (int) blockIdx.x * COLS;
    const int t0 = (int) blockIdx.y * kHipTileT;
    const int nt = (NT == 0) ? ((T - t0) < kHipTileT ? (T - t0) : kHipTileT) : NT;
    const int k = hl * 16;

    auto hw16_sum = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    };


    if constexpr (NT == 1) {
        // Single-token decode: keep all 16 lo values in registers and issue all 4 stream rows'
        // v4u32 nontemporal loads concurrently (overlapping HBM latency with LUT init on gfx11).
        const float4* lp = reinterpret_cast<const float4*>(lo + (std::size_t) t0 * kHipRank + k);
        const float4 l0 = lp[0], l1 = lp[1], l2 = lp[2], l3 = lp[3];
        uint4 pks[kHipStreams];
#pragma unroll
        for (int s = 0; s < kHipStreams; ++s) {
            const int n = s * kHipWidth + d0 + hw;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 pv = __builtin_nontemporal_load(
                reinterpret_cast<const v4u32*>(up_codes + (std::size_t) n * kHipRank) + hl);
            pks[s] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
#else
            pks[s] = reinterpret_cast<const uint4*>(up_codes + (std::size_t) n * kHipRank)[hl];
#endif
        }

        float g[kHipStreams];
#pragma unroll
        for (int s = 0; s < kHipStreams; ++s) {
            const int n = s * kHipWidth + d0 + hw;
            const std::uint32_t ws[4] = {pks[s].x, pks[s].y, pks[s].z, pks[s].w};
            const float4 ls[4] = {l0, l1, l2, l3};
            float a = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const std::uint32_t p = ws[q];
                float wf0, wf1, wf2, wf3;
#if BASALT_HIP_HW_FP8
                hip_e4m3x4_to_f32(p, wf0, wf1, wf2, wf3);
#else
                wf0 = hip_e4m3_to_f32_alu((std::uint8_t) (p & 0xffu));
                wf1 = hip_e4m3_to_f32_alu((std::uint8_t) ((p >> 8) & 0xffu));
                wf2 = hip_e4m3_to_f32_alu((std::uint8_t) ((p >> 16) & 0xffu));
                wf3 = hip_e4m3_to_f32_alu((std::uint8_t) (p >> 24));
#endif
                a = (q == 0) ? (wf0 * ls[0].x) : fmaf(wf0, ls[q].x, a);
                a = fmaf(wf1, ls[q].y, a);
                a = fmaf(wf2, ls[q].z, a);
                a = fmaf(wf3, ls[q].w, a);
            }
            const float sum = hw16_sum(a);
            if (hl == 0) {
                const float scale = hip_bf16_to_f32(up_scales[n]);
                const float x = hip_bf16_to_f32(xn[(std::size_t) t0 * kHipTotal + n]);
                g[s] = __fmul_rn(x, hip_sigmoid(sum * scale));
            }
        }
        // Zero __syncthreads(), zero s_g LDS! Half-warp hw owns all 4 streams of column d0 + hw!
        if (hl == 0) {
            const float out_sum = ((g[0] + g[1]) + g[2]) + g[3];
            mixed_out[(std::size_t) t0 * kHipWidth + d0 + hw] = 0.25f * out_sum;
        }
        return;
    }

    if constexpr (NT == 2) {
        const float4* lp0 = reinterpret_cast<const float4*>(lo + (std::size_t) t0 * kHipRank + k);
        const float4* lp1 = reinterpret_cast<const float4*>(lo + (std::size_t) (t0 + 1) * kHipRank + k);
        const float4 l0_0 = lp0[0], l0_1 = lp0[1], l0_2 = lp0[2], l0_3 = lp0[3];
        const float4 l1_0 = lp1[0], l1_1 = lp1[1], l1_2 = lp1[2], l1_3 = lp1[3];
#if !BASALT_HIP_HW_FP8
        __shared__ float s_e4m3[256];
        s_e4m3[tid] = hip_e4m3_to_f32_alu((std::uint8_t) tid);
        s_e4m3[tid + 128] = hip_e4m3_to_f32_alu((std::uint8_t) (tid + 128));
        __syncthreads();
#endif
        float g0[kHipStreams], g1[kHipStreams];
#pragma unroll
        for (int s = 0; s < kHipStreams; ++s) {
            const int n = s * kHipWidth + d0 + hw;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 pv = __builtin_nontemporal_load(
                reinterpret_cast<const v4u32*>(up_codes + (std::size_t) n * kHipRank) + hl);
            const std::uint32_t ws[4] = {pv[0], pv[1], pv[2], pv[3]};
#else
            const uint4 pk = reinterpret_cast<const uint4*>(up_codes + (std::size_t) n * kHipRank)[hl];
            const std::uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
#endif
            float wf[16];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const std::uint32_t p = ws[q];
#if BASALT_HIP_HW_FP8
                hip_e4m3x4_to_f32(p, wf[q * 4 + 0], wf[q * 4 + 1], wf[q * 4 + 2], wf[q * 4 + 3]);
#else
                wf[q * 4 + 0] = s_e4m3[p & 0xffu];
                wf[q * 4 + 1] = s_e4m3[(p >> 8) & 0xffu];
                wf[q * 4 + 2] = s_e4m3[(p >> 16) & 0xffu];
                wf[q * 4 + 3] = s_e4m3[p >> 24];
#endif
            }
            const float scale = hip_bf16_to_f32(up_scales[n]);
            float a0 = wf[0] * l0_0.x;
            a0 = fmaf(wf[1], l0_0.y, a0);  a0 = fmaf(wf[2], l0_0.z, a0);  a0 = fmaf(wf[3], l0_0.w, a0);
            a0 = fmaf(wf[4], l0_1.x, a0);  a0 = fmaf(wf[5], l0_1.y, a0);  a0 = fmaf(wf[6], l0_1.z, a0);  a0 = fmaf(wf[7], l0_1.w, a0);
            a0 = fmaf(wf[8], l0_2.x, a0);  a0 = fmaf(wf[9], l0_2.y, a0);  a0 = fmaf(wf[10], l0_2.z, a0); a0 = fmaf(wf[11], l0_2.w, a0);
            a0 = fmaf(wf[12], l0_3.x, a0); a0 = fmaf(wf[13], l0_3.y, a0); a0 = fmaf(wf[14], l0_3.z, a0); a0 = fmaf(wf[15], l0_3.w, a0);
            const float sum0 = hw16_sum(a0);

            float a1 = wf[0] * l1_0.x;
            a1 = fmaf(wf[1], l1_0.y, a1);  a1 = fmaf(wf[2], l1_0.z, a1);  a1 = fmaf(wf[3], l1_0.w, a1);
            a1 = fmaf(wf[4], l1_1.x, a1);  a1 = fmaf(wf[5], l1_1.y, a1);  a1 = fmaf(wf[6], l1_1.z, a1);  a1 = fmaf(wf[7], l1_1.w, a1);
            a1 = fmaf(wf[8], l1_2.x, a1);  a1 = fmaf(wf[9], l1_2.y, a1);  a1 = fmaf(wf[10], l1_2.z, a1); a1 = fmaf(wf[11], l1_2.w, a1);
            a1 = fmaf(wf[12], l1_3.x, a1); a1 = fmaf(wf[13], l1_3.y, a1); a1 = fmaf(wf[14], l1_3.z, a1); a1 = fmaf(wf[15], l1_3.w, a1);
            const float sum1 = hw16_sum(a1);

            if (hl == 0) {
                const float x0 = hip_bf16_to_f32(xn[(std::size_t) t0 * kHipTotal + n]);
                const float x1 = hip_bf16_to_f32(xn[(std::size_t) (t0 + 1) * kHipTotal + n]);
                g0[s] = x0 * hip_sigmoid(sum0 * scale);
                g1[s] = x1 * hip_sigmoid(sum1 * scale);
            }
        }
        if (hl == 0) {
            mixed_out[(std::size_t) t0 * kHipWidth + d0 + hw] = 0.25f * (g0[0] + g0[1] + g0[2] + g0[3]);
            mixed_out[(std::size_t) (t0 + 1) * kHipWidth + d0 + hw] = 0.25f * (g1[0] + g1[1] + g1[2] + g1[3]);
        }
        if (xq_out != nullptr) {
            __shared__ int s_q8_last;
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const unsigned qb = (unsigned) ((int) blockIdx.x >> 2);
                const unsigned prev =
                    __hip_atomic_fetch_add(&g_hip_q8_cnt[qb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                s_q8_last = (prev == 3u) ? 1 : 0;
                if (prev == 3u) {
                    __hip_atomic_store(&g_hip_q8_cnt[qb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __syncthreads();
            if (s_q8_last && tid < 2 * 32) {
                const int ti = tid >> 5;
                const int lane = tid & 31;
                const int q_col = (((int) blockIdx.x >> 2) << 5) + lane;
                const volatile float* vm = mixed_out + (std::size_t) (t0 + ti) * kHipWidth;
                const float xi = vm[q_col];
                float amax = fabsf(xi);
                float sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                const float d = q8_1_finite(amax / 127.0f);
                const std::int8_t q = q8_1_quant(xi, d, amax);
                HipQ81Block* dst = xq_out + (std::size_t) (t0 + ti) * (kHipWidth / 32) + ((int) blockIdx.x >> 2);
                dst->qs[lane] = q;
                if (lane == 0) dst->ds = q8_1_ds(d, sum);
            }
        }
        return;
    }

#if !BASALT_HIP_HW_FP8
    __shared__ float s_e4m3[256];
    s_e4m3[tid] = hip_e4m3_to_f32_alu((std::uint8_t) tid);
    s_e4m3[tid + 128] = hip_e4m3_to_f32_alu((std::uint8_t) (tid + 128));
#endif
    __shared__ float s_lo[kArr][16][20];
    __shared__ std::uint16_t s_xn[kArr][kHipStreams][COLS];
    const int hl_st = tid >> 3;
    const int off_st = (tid & 7) << 1;
#pragma unroll
    for (int ti = 0; ti < kArr; ++ti) {
        if (NT == 0 && ti >= nt) break;
        const float2 v = reinterpret_cast<const float2*>(lo + (std::size_t) (t0 + ti) * kHipRank)[tid];
        s_lo[ti][hl_st][off_st + 0] = v.x;
        s_lo[ti][hl_st][off_st + 1] = v.y;
    }
    if constexpr (NT > 0) {
        for (int idx = tid; idx < nt * kHipStreams * COLS; idx += 128) {
            const int ti = idx >> 5;
            const int rem = idx & 31;
            s_xn[ti][rem >> 3][rem & 7] = xn[(std::size_t) (t0 + ti) * kHipTotal + (rem >> 3) * kHipWidth + d0 + (rem & 7)];
        }
    }
    __syncthreads();

#pragma unroll
    for (int s = 0; s < kHipStreams; ++s) {
        const int n = s * kHipWidth + d0 + hw;
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
        const v4u32 pv = __builtin_nontemporal_load(
            reinterpret_cast<const v4u32*>(up_codes + (std::size_t) n * kHipRank) + hl);
        const std::uint32_t ws[4] = {pv[0], pv[1], pv[2], pv[3]};
#else
        const uint4 pk = reinterpret_cast<const uint4*>(up_codes + (std::size_t) n * kHipRank)[hl];
        const std::uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
#endif
        float wf[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const std::uint32_t p = ws[q];
#if BASALT_HIP_HW_FP8
            hip_e4m3x4_to_f32(p, wf[q * 4 + 0], wf[q * 4 + 1], wf[q * 4 + 2], wf[q * 4 + 3]);
#else
            wf[q * 4 + 0] = s_e4m3[p & 0xffu];
            wf[q * 4 + 1] = s_e4m3[(p >> 8) & 0xffu];
            wf[q * 4 + 2] = s_e4m3[(p >> 16) & 0xffu];
            wf[q * 4 + 3] = s_e4m3[p >> 24];
#endif
        }
        const float scale = hip_bf16_to_f32(up_scales[n]);
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) {
            if (NT == 0 && ti >= nt) break;
            const float4* lp = reinterpret_cast<const float4*>(&s_lo[ti][hl][0]);
            const float4 l0 = lp[0], l1 = lp[1], l2 = lp[2], l3 = lp[3];
            float a = wf[0] * l0.x;
            a = fmaf(wf[1], l0.y, a);  a = fmaf(wf[2], l0.z, a);  a = fmaf(wf[3], l0.w, a);
            a = fmaf(wf[4], l1.x, a);  a = fmaf(wf[5], l1.y, a);  a = fmaf(wf[6], l1.z, a);  a = fmaf(wf[7], l1.w, a);
            a = fmaf(wf[8], l2.x, a);  a = fmaf(wf[9], l2.y, a);  a = fmaf(wf[10], l2.z, a); a = fmaf(wf[11], l2.w, a);
            a = fmaf(wf[12], l3.x, a); a = fmaf(wf[13], l3.y, a); a = fmaf(wf[14], l3.z, a); a = fmaf(wf[15], l3.w, a);
            const float sum = hw16_sum(a);
            if (hl == 0) {
                const float x = hip_bf16_to_f32(NT > 0 ? s_xn[ti][s][hw] : xn[(std::size_t) (t0 + ti) * kHipTotal + n]);
                s_g[ti][s][hw] = x * hip_sigmoid(sum * scale);
            }
        }
    }
    __syncthreads();

    if (tid < nt * COLS) {
        const int ti = tid >> 3;
        const int dd = tid & 7;
        const float sum = s_g[ti][0][dd] + s_g[ti][1][dd] + s_g[ti][2][dd] + s_g[ti][3][dd];
        mixed_out[(std::size_t) (t0 + ti) * kHipWidth + d0 + dd] = 0.25f * sum;
    }
    if constexpr (NT >= 2 && NT <= 8) {
        if (xq_out != nullptr) {
            __shared__ int s_q8_last;
            __threadfence();
            __syncthreads();
            const int qb = (int) blockIdx.x >> 2;
            if (tid == 0) {
                const unsigned prev =
                    __hip_atomic_fetch_add(&g_hip_q8_cnt[qb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                s_q8_last = (prev == 3u) ? 1 : 0;
                if (prev == 3u) {
                    __hip_atomic_store(&g_hip_q8_cnt[qb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __syncthreads();
            if (s_q8_last) {
                const int warp = tid >> 5;
                const int lane = tid & 31;
                for (int ti = warp; ti < nt; ti += 4) {
                    const volatile float* vm = mixed_out + (std::size_t) (t0 + ti) * kHipWidth;
                    const float xi = vm[qb * 32 + lane];
                    float amax = fabsf(xi);
                    float sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float d = q8_1_finite(amax / 127.0f);
                    const std::int8_t q = q8_1_quant(xi, d, amax);
                    HipQ81Block* dst = xq_out + (std::size_t) (t0 + ti) * (kHipWidth / 32) + qb;
                    dst->qs[lane] = q;
                    if (lane == 0) dst->ds = q8_1_ds(d, sum);
                }
            }
        }
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ std::uint32_t hip_f32x2_to_bf16x2_exact(float f0, float f1) {
    return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000u);
}
#endif

template <int NT>
__global__ void __launch_bounds__(256)
hip_hc_down_inject_wmma_gfx12_kernel(const std::uint16_t* __restrict__ xn,
                                     const std::uint8_t* __restrict__ down_codes,
                                     const std::uint16_t* __restrict__ w_inject,
                                     float* __restrict__ lo_part,
                                     float* __restrict__ inject_out,
                                     int T) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v8bf16 = short __attribute__((ext_vector_type(8)));
    using v8f32  = float __attribute__((ext_vector_type(8)));
    constexpr int kArr = (NT > 0) ? NT : kHipTileT;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int t0 = (int) blockIdx.y * kHipTileT;
    const int nt = (NT == 0) ? ((T - t0) < kHipTileT ? (T - t0) : kHipTileT) : NT;
    const int b = (int) blockIdx.x;
    constexpr int kDownBlocks = (kHipRank / 16) * kHipDownKSplit;

    if (b < kDownBlocks) {
        __shared__ float s_part[8][kArr][16];
        const int row0 = (b / kHipDownKSplit) * 16;
        const int ks = b % kHipDownKSplit;
        constexpr int kWarpK = kHipTotal / (kHipDownKSplit * 8);
        const int l_row = lane & 15;
        const int l_hk = (lane >> 4) * 8;
        const int k_base = (ks * 8 + warp) * kWarpK;
        const std::uint8_t* wptr = down_codes + (std::size_t) (row0 + l_row) * kHipTotal + k_base + l_hk;
        const std::uint16_t* xptr =
            (l_row < nt) ? (xn + (std::size_t) (t0 + l_row) * kHipTotal + k_base + l_hk) : nullptr;
        v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int kk = 0; kk < kWarpK; kk += 16) {
            const std::uint64_t pk64 = __builtin_nontemporal_load(reinterpret_cast<const std::uint64_t*>(wptr + kk));
            const std::uint32_t pk_x = (std::uint32_t) pk64;
            const std::uint32_t pk_y = (std::uint32_t) (pk64 >> 32);
            const auto f01 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_x, false);
            const auto f23 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_x, true);
            const auto f45 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_y, false);
            const auto f67 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_y, true);
            std::uint32_t ab[4];
            ab[0] = hip_f32x2_to_bf16x2_exact(f01[0], f01[1]);
            ab[1] = hip_f32x2_to_bf16x2_exact(f23[0], f23[1]);
            ab[2] = hip_f32x2_to_bf16x2_exact(f45[0], f45[1]);
            ab[3] = hip_f32x2_to_bf16x2_exact(f67[0], f67[1]);
            v8bf16 va, vb;
            __builtin_memcpy(&va, ab, 16);
            uint4 xp = xptr ? *reinterpret_cast<const uint4*>(xptr + kk) : make_uint4(0u, 0u, 0u, 0u);
            __builtin_memcpy(&vb, &xp, 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
        }
        if (l_row < nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s_part[warp][l_row][l_hk + i] = acc[i];
        }
        __syncthreads();
        if (tid < nt * 16) {
            const int ti = tid >> 4;
            const int dd = tid & 15;
            const float s = s_part[0][ti][dd] + s_part[1][ti][dd] + s_part[2][ti][dd] + s_part[3][ti][dd]
                          + s_part[4][ti][dd] + s_part[5][ti][dd] + s_part[6][ti][dd] + s_part[7][ti][dd];
            lo_part[((std::size_t) ks * kHipMaxCols + (std::size_t) (t0 + ti)) * kHipRank + (row0 + dd)] = s;
        }
    } else {
        __shared__ float s_wsum[kArr][8];
        const int row = b - kDownBlocks;
        if (w_inject == nullptr || row >= kHipStreams) return;
        float acc[kArr];
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) acc[ti] = 0.0f;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_inject + (std::size_t) row * kHipTotal);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = tid + it * 256;
            const uint4 wp = w8[j];
            const float wf0 = hip_bf16_to_f32((std::uint16_t) (wp.x & 0xffffu));
            const float wf1 = hip_bf16_to_f32((std::uint16_t) (wp.x >> 16));
            const float wf2 = hip_bf16_to_f32((std::uint16_t) (wp.y & 0xffffu));
            const float wf3 = hip_bf16_to_f32((std::uint16_t) (wp.y >> 16));
            const float wf4 = hip_bf16_to_f32((std::uint16_t) (wp.z & 0xffffu));
            const float wf5 = hip_bf16_to_f32((std::uint16_t) (wp.z >> 16));
            const float wf6 = hip_bf16_to_f32((std::uint16_t) (wp.w & 0xffffu));
            const float wf7 = hip_bf16_to_f32((std::uint16_t) (wp.w >> 16));
            const int k = j * 8;
#pragma unroll
            for (int ti = 0; ti < kArr; ++ti) {
                if (NT == 0 && ti >= nt) break;
                const uint4 xp = *reinterpret_cast<const uint4*>(xn + (std::size_t) (t0 + ti) * kHipTotal + k);
                float a = acc[ti];
                a = fmaf(wf0, hip_bf16_to_f32((std::uint16_t) (xp.x & 0xffffu)), a);
                a = fmaf(wf1, hip_bf16_to_f32((std::uint16_t) (xp.x >> 16)), a);
                a = fmaf(wf2, hip_bf16_to_f32((std::uint16_t) (xp.y & 0xffffu)), a);
                a = fmaf(wf3, hip_bf16_to_f32((std::uint16_t) (xp.y >> 16)), a);
                a = fmaf(wf4, hip_bf16_to_f32((std::uint16_t) (xp.z & 0xffffu)), a);
                a = fmaf(wf5, hip_bf16_to_f32((std::uint16_t) (xp.z >> 16)), a);
                a = fmaf(wf6, hip_bf16_to_f32((std::uint16_t) (xp.w & 0xffffu)), a);
                a = fmaf(wf7, hip_bf16_to_f32((std::uint16_t) (xp.w >> 16)), a);
                acc[ti] = a;
            }
        }
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) {
            if (NT == 0 && ti >= nt) break;
            const float ws = hip_warp32_sum(acc[ti]);
            if (lane == 0) s_wsum[ti][warp] = ws;
        }
        __syncthreads();
        if (tid < nt) {
            const float s = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3]
                          + s_wsum[tid][4] + s_wsum[tid][5] + s_wsum[tid][6] + s_wsum[tid][7];
            inject_out[(std::size_t) (t0 + tid) * kHipStreams + row] = s;
        }
    }
#else
    (void) xn; (void) down_codes; (void) w_inject; (void) lo_part; (void) inject_out; (void) T;
#endif
}

template <int NT>
__global__ void __launch_bounds__(256)
hip_hc_up_mix_wmma_gfx12_kernel(const std::uint16_t* __restrict__ xn,
                                const float* __restrict__ lo_part,
                                const std::uint16_t* __restrict__ down_scales,
                                const std::uint8_t* __restrict__ up_codes,
                                const std::uint16_t* __restrict__ up_scales,
                                float* __restrict__ mixed_out,
                                int T) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v8f16 = _Float16 __attribute__((ext_vector_type(8)));
    using v8f32 = float __attribute__((ext_vector_type(8)));
    constexpr int COLS = 16;
    constexpr int kArr = (NT > 0) ? NT : kHipTileT;
    const int d0 = (int) blockIdx.x * COLS;
    const int t0 = (int) blockIdx.y * kHipTileT;
    const int nt = (NT > 0) ? NT : min(kHipTileT, T - t0);
    if (nt <= 0) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_hk = (lane >> 4) * 8;
    __shared__ __align__(16) std::uint16_t s_lo_f16[kArr][kHipRank];
    __shared__ float s_part[kHipStreams][kArr][COLS];
    __shared__ float s_g[kArr][kHipStreams][COLS];

    const float dscale = hip_bf16_to_f32(down_scales[tid]) * 0.25f;
#pragma unroll
    for (int ti = 0; ti < kArr; ++ti) {
        if (NT == 0 && ti >= nt) break;
        float s = 0.0f;
#pragma unroll
        for (int ks = 0; ks < kHipDownKSplit; ++ks) {
            s += lo_part[((std::size_t) ks * kHipMaxCols + (std::size_t) (t0 + ti)) * kHipRank + tid];
        }
        const float z = s * dscale;
        const __half h = __float2half_rn(z * hip_sigmoid(z));
        s_lo_f16[ti][tid] = __half_as_ushort(h);
    }
    __syncthreads();

    const int s = warp & 3;
    const int kh = warp >> 2;
    const std::uint8_t* wptr = up_codes + (std::size_t) (s * kHipWidth + d0 + l_row) * kHipRank + kh * 128 + l_hk;
    v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
        const std::uint64_t pk64 = __builtin_nontemporal_load(reinterpret_cast<const std::uint64_t*>(wptr + kk));
        const std::uint32_t pk_x = (std::uint32_t) pk64;
        const std::uint32_t pk_y = (std::uint32_t) (pk64 >> 32);
        const auto f01 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_x, false);
        const auto f23 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_x, true);
        const auto f45 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_y, false);
        const auto f67 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_y, true);
        __half2 h2[4];
        h2[0] = __floats2half2_rn(f01[0], f01[1]);
        h2[1] = __floats2half2_rn(f23[0], f23[1]);
        h2[2] = __floats2half2_rn(f45[0], f45[1]);
        h2[3] = __floats2half2_rn(f67[0], f67[1]);
        v8f16 va, vb;
        __builtin_memcpy(&va, h2, 16);
        uint4 lp = (l_row < nt)
                       ? *reinterpret_cast<const uint4*>(&s_lo_f16[l_row][kh * 128 + kk + l_hk])
                       : make_uint4(0u, 0u, 0u, 0u);
        __builtin_memcpy(&vb, &lp, 16);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
    }
    if (kh == 1 && l_row < nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) s_part[s][l_row][l_hk + i] = acc[i];
    }
    __syncthreads();
    if (kh == 0 && l_row < nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int dd = l_hk + i;
            const int n = s * kHipWidth + d0 + dd;
            const float sum = acc[i] + s_part[s][l_row][dd];
            const float scale = hip_bf16_to_f32(up_scales[n]);
            const float x = hip_bf16_to_f32(xn[(std::size_t) (t0 + l_row) * kHipTotal + n]);
            s_g[l_row][s][dd] = x * hip_sigmoid(sum * scale);
        }
    }
    __syncthreads();
    if (tid < nt * COLS) {
        const int ti = tid / COLS;
        const int dd = tid - ti * COLS;
        const float sum = s_g[ti][0][dd] + s_g[ti][1][dd] + s_g[ti][2][dd] + s_g[ti][3][dd];
        mixed_out[(std::size_t) (t0 + ti) * kHipWidth + d0 + dd] = 0.25f * sum;
    }
#else
    (void) xn; (void) lo_part; (void) down_scales; (void) up_codes; (void) up_scales; (void) mixed_out; (void) T;
#endif
}

template <int NT>
__global__ void __launch_bounds__(256)
hip_hc_down_inject_wmma_gfx11_kernel(const std::uint16_t* __restrict__ xn,
                                     const std::uint8_t* __restrict__ down_codes,
                                     const std::uint16_t* __restrict__ w_inject,
                                     float* __restrict__ lo_part,
                                     float* __restrict__ inject_out,
                                     int T) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    using v16bf16 = short __attribute__((ext_vector_type(16)));
    using v8f32   = float __attribute__((ext_vector_type(8)));
    constexpr int kArr = (NT > 0) ? NT : kHipTileT;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int t0 = (int) blockIdx.y * kHipTileT;
    const int nt = (NT == 0) ? ((T - t0) < kHipTileT ? (T - t0) : kHipTileT) : NT;
    const int b = (int) blockIdx.x;
    constexpr int kDownBlocks = (kHipRank / 16) * kHipDownKSplitGfx11;

    if (b < kDownBlocks) {
        __shared__ std::uint16_t s_e4m3_bf16[256];
        __shared__ float s_part[8][kArr][16];
        s_e4m3_bf16[tid] = (std::uint16_t) (__float_as_uint(hip_e4m3_to_f32_alu((std::uint8_t) tid)) >> 16);
        __syncthreads();

        const int row0 = (b / kHipDownKSplitGfx11) * 16;
        const int ks = b % kHipDownKSplitGfx11;
        constexpr int kWarpK = kHipTotal / (kHipDownKSplitGfx11 * 8);
        const int l_row = lane & 15;
        const int l_half = lane >> 4;
        const int k_base = (ks * 8 + warp) * kWarpK;
        const std::uint8_t* wptr = down_codes + (std::size_t) (row0 + l_row) * kHipTotal + k_base;
        const std::uint16_t* xptr =
            (l_row < nt) ? (xn + (std::size_t) (t0 + l_row) * kHipTotal + k_base) : nullptr;
        v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int kk = 0; kk < kWarpK; kk += 16) {
            const uint4 wp = *reinterpret_cast<const uint4*>(wptr + kk);
            std::uint16_t wf[16];
            wf[ 0] = s_e4m3_bf16[wp.x & 0xffu];
            wf[ 1] = s_e4m3_bf16[(wp.x >> 8) & 0xffu];
            wf[ 2] = s_e4m3_bf16[(wp.x >> 16) & 0xffu];
            wf[ 3] = s_e4m3_bf16[wp.x >> 24];
            wf[ 4] = s_e4m3_bf16[wp.y & 0xffu];
            wf[ 5] = s_e4m3_bf16[(wp.y >> 8) & 0xffu];
            wf[ 6] = s_e4m3_bf16[(wp.y >> 16) & 0xffu];
            wf[ 7] = s_e4m3_bf16[wp.y >> 24];
            wf[ 8] = s_e4m3_bf16[wp.z & 0xffu];
            wf[ 9] = s_e4m3_bf16[(wp.z >> 8) & 0xffu];
            wf[10] = s_e4m3_bf16[(wp.z >> 16) & 0xffu];
            wf[11] = s_e4m3_bf16[wp.z >> 24];
            wf[12] = s_e4m3_bf16[wp.w & 0xffu];
            wf[13] = s_e4m3_bf16[(wp.w >> 8) & 0xffu];
            wf[14] = s_e4m3_bf16[(wp.w >> 16) & 0xffu];
            wf[15] = s_e4m3_bf16[wp.w >> 24];
            v16bf16 va, vb;
            __builtin_memcpy(&va, wf, 32);
            uint4 xp[2];
            if (xptr) {
                const uint4* xp4 = reinterpret_cast<const uint4*>(xptr + kk);
                xp[0] = xp4[0];
                xp[1] = xp4[1];
            } else {
                xp[0] = make_uint4(0u, 0u, 0u, 0u);
                xp[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            __builtin_memcpy(&vb, xp, 32);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, acc);
        }
        if (l_row < nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s_part[warp][l_row][l_half + 2 * i] = acc[i];
        }
        __syncthreads();
        if (tid < nt * 16) {
            const int ti = tid >> 4;
            const int dd = tid & 15;
            const float s = s_part[0][ti][dd] + s_part[1][ti][dd] + s_part[2][ti][dd] + s_part[3][ti][dd]
                          + s_part[4][ti][dd] + s_part[5][ti][dd] + s_part[6][ti][dd] + s_part[7][ti][dd];
            lo_part[((std::size_t) ks * kHipMaxCols + (std::size_t) (t0 + ti)) * kHipRank + (row0 + dd)] = s;
        }
    } else {
        __shared__ float s_wsum[kArr][8];
        const int row = b - kDownBlocks;
        if (w_inject == nullptr || row >= kHipStreams) return;
        float acc[kArr];
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) acc[ti] = 0.0f;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_inject + (std::size_t) row * kHipTotal);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = tid + it * 256;
            const uint4 wp = w8[j];
            const float wf0 = hip_bf16_to_f32((std::uint16_t) (wp.x & 0xffffu));
            const float wf1 = hip_bf16_to_f32((std::uint16_t) (wp.x >> 16));
            const float wf2 = hip_bf16_to_f32((std::uint16_t) (wp.y & 0xffffu));
            const float wf3 = hip_bf16_to_f32((std::uint16_t) (wp.y >> 16));
            const float wf4 = hip_bf16_to_f32((std::uint16_t) (wp.z & 0xffffu));
            const float wf5 = hip_bf16_to_f32((std::uint16_t) (wp.z >> 16));
            const float wf6 = hip_bf16_to_f32((std::uint16_t) (wp.w & 0xffffu));
            const float wf7 = hip_bf16_to_f32((std::uint16_t) (wp.w >> 16));
            const int k = j * 8;
#pragma unroll
            for (int ti = 0; ti < kArr; ++ti) {
                if (NT == 0 && ti >= nt) break;
                const uint4 xp = *reinterpret_cast<const uint4*>(xn + (std::size_t) (t0 + ti) * kHipTotal + k);
                float a = acc[ti];
                a = fmaf(wf0, hip_bf16_to_f32((std::uint16_t) (xp.x & 0xffffu)), a);
                a = fmaf(wf1, hip_bf16_to_f32((std::uint16_t) (xp.x >> 16)), a);
                a = fmaf(wf2, hip_bf16_to_f32((std::uint16_t) (xp.y & 0xffffu)), a);
                a = fmaf(wf3, hip_bf16_to_f32((std::uint16_t) (xp.y >> 16)), a);
                a = fmaf(wf4, hip_bf16_to_f32((std::uint16_t) (xp.z & 0xffffu)), a);
                a = fmaf(wf5, hip_bf16_to_f32((std::uint16_t) (xp.z >> 16)), a);
                a = fmaf(wf6, hip_bf16_to_f32((std::uint16_t) (xp.w & 0xffffu)), a);
                a = fmaf(wf7, hip_bf16_to_f32((std::uint16_t) (xp.w >> 16)), a);
                acc[ti] = a;
            }
        }
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) {
            if (NT == 0 && ti >= nt) break;
            const float ws = hip_warp32_sum(acc[ti]);
            if (lane == 0) s_wsum[ti][warp] = ws;
        }
        __syncthreads();
        if (tid < nt) {
            const float s = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3]
                          + s_wsum[tid][4] + s_wsum[tid][5] + s_wsum[tid][6] + s_wsum[tid][7];
            inject_out[(std::size_t) (t0 + tid) * kHipStreams + row] = s;
        }
    }
#else
    (void) xn; (void) down_codes; (void) w_inject; (void) lo_part; (void) inject_out; (void) T;
#endif
}

template <int NT>
__global__ void __launch_bounds__(256)
hip_hc_up_mix_wmma_gfx11_kernel(const std::uint16_t* __restrict__ xn,
                                const float* __restrict__ lo_part,
                                const std::uint16_t* __restrict__ down_scales,
                                const std::uint8_t* __restrict__ up_codes,
                                const std::uint16_t* __restrict__ up_scales,
                                float* __restrict__ mixed_out,
                                int T) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
    using v8f32  = float __attribute__((ext_vector_type(8)));
    constexpr int COLS = 16;
    constexpr int kArr = (NT > 0) ? NT : kHipTileT;
    const int d0 = (int) blockIdx.x * COLS;
    const int t0 = (int) blockIdx.y * kHipTileT;
    const int nt = (NT > 0) ? NT : min(kHipTileT, T - t0);
    if (nt <= 0) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_half = lane >> 4;
    __shared__ std::uint16_t s_e4m3_f16[256];
    __shared__ __align__(16) std::uint16_t s_lo_f16[kArr][kHipRank];
    __shared__ float s_part[kHipStreams][kArr][COLS];
    __shared__ float s_g[kArr][kHipStreams][COLS];

    s_e4m3_f16[tid] = hip_e4m3_to_f16_bits((std::uint8_t) tid);
    const float dscale = hip_bf16_to_f32(down_scales[tid]) * 0.25f;
#pragma unroll
    for (int ti = 0; ti < kArr; ++ti) {
        if (NT == 0 && ti >= nt) break;
        float s = 0.0f;
#pragma unroll
        for (int ks = 0; ks < kHipDownKSplitGfx11; ++ks) {
            s += lo_part[((std::size_t) ks * kHipMaxCols + (std::size_t) (t0 + ti)) * kHipRank + tid];
        }
        const float z = s * dscale;
        const __half h = __float2half_rn(z * hip_sigmoid(z));
        s_lo_f16[ti][tid] = __half_as_ushort(h);
    }
    __syncthreads();

    const int s = warp & 3;
    const int kh = warp >> 2;
    const std::uint8_t* wrow = up_codes + (std::size_t) (s * kHipWidth + d0 + l_row) * kHipRank + kh * 128;
    v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
        const uint4 wp = *reinterpret_cast<const uint4*>(wrow + kk);
        std::uint16_t wf[16];
        wf[ 0] = s_e4m3_f16[wp.x & 0xffu];
        wf[ 1] = s_e4m3_f16[(wp.x >> 8) & 0xffu];
        wf[ 2] = s_e4m3_f16[(wp.x >> 16) & 0xffu];
        wf[ 3] = s_e4m3_f16[wp.x >> 24];
        wf[ 4] = s_e4m3_f16[wp.y & 0xffu];
        wf[ 5] = s_e4m3_f16[(wp.y >> 8) & 0xffu];
        wf[ 6] = s_e4m3_f16[(wp.y >> 16) & 0xffu];
        wf[ 7] = s_e4m3_f16[wp.y >> 24];
        wf[ 8] = s_e4m3_f16[wp.z & 0xffu];
        wf[ 9] = s_e4m3_f16[(wp.z >> 8) & 0xffu];
        wf[10] = s_e4m3_f16[(wp.z >> 16) & 0xffu];
        wf[11] = s_e4m3_f16[wp.z >> 24];
        wf[12] = s_e4m3_f16[wp.w & 0xffu];
        wf[13] = s_e4m3_f16[(wp.w >> 8) & 0xffu];
        wf[14] = s_e4m3_f16[(wp.w >> 16) & 0xffu];
        wf[15] = s_e4m3_f16[wp.w >> 24];
        v16f16 va, vb;
        __builtin_memcpy(&va, wf, 32);
        uint4 lp[2];
        if (l_row < nt) {
            const std::uint16_t* bp = &s_lo_f16[l_row][kh * 128 + kk];
            lp[0] = *reinterpret_cast<const uint4*>(bp);
            lp[1] = *reinterpret_cast<const uint4*>(bp + 8);
        } else {
            lp[0] = make_uint4(0u, 0u, 0u, 0u);
            lp[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        __builtin_memcpy(&vb, lp, 32);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb, acc);
    }
    if (kh == 1 && l_row < nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) s_part[s][l_row][l_half + 2 * i] = acc[i];
    }
    __syncthreads();
    if (kh == 0 && l_row < nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int dd = l_half + 2 * i;
            const int n = s * kHipWidth + d0 + dd;
            const float sum = acc[i] + s_part[s][l_row][dd];
            const float scale = hip_bf16_to_f32(up_scales[n]);
            const float x = hip_bf16_to_f32(xn[(std::size_t) (t0 + l_row) * kHipTotal + n]);
            s_g[l_row][s][dd] = x * hip_sigmoid(sum * scale);
        }
    }
    __syncthreads();
    if (tid < nt * COLS) {
        const int ti = tid / COLS;
        const int dd = tid - ti * COLS;
        const float sum = s_g[ti][0][dd] + s_g[ti][1][dd] + s_g[ti][2][dd] + s_g[ti][3][dd];
        mixed_out[(std::size_t) (t0 + ti) * kHipWidth + d0 + dd] = 0.25f * sum;
    }
#else
    (void) xn; (void) lo_part; (void) down_scales; (void) up_codes; (void) up_scales; (void) mixed_out; (void) T;
#endif
}

template <int NT>
void launch_hip_down_up(const HipScratch& sc, const HipFp8Copy& down, const HipFp8Copy& up,
                        const HcFusedArgs& a, int n_tiles, cudaStream_t stream) {
    if (sc.is_gfx12) {
        const unsigned down_blocks =
            (unsigned) ((kHipRank / 16) * kHipDownKSplit + (a.w_inject != nullptr ? kHipStreams : 0));
        hip_hc_down_inject_wmma_gfx12_kernel<NT><<<dim3(down_blocks, (unsigned) n_tiles, 1u), dim3(256u), 0, stream>>>(
            sc.xn, down.codes, a.w_inject, sc.lo_part, a.w_inject != nullptr ? a.inject_out : nullptr, a.T);
        hip_hc_up_mix_wmma_gfx12_kernel<NT><<<dim3((unsigned) (kHipWidth / 16), (unsigned) n_tiles, 1u), dim3(256u), 0, stream>>>(
            sc.xn, sc.lo_part, down.scales, up.codes, up.scales, a.mixed, a.T);
        return;
    }
    // On gfx11, the SIMT fast kernels avoid 16x16x16 WMMA zero-column waste and
    // bank-conflicted LDS LUTs, while preserving bit-exact invariance across all T.
    (void) sc.is_gfx11;
    const unsigned down_blocks = (unsigned) (kHipRank + (a.w_inject != nullptr ? kHipStreams : 0));
    hip_hc_down_inject_fast_kernel<NT><<<dim3(down_blocks, (unsigned) n_tiles, 1u), dim3(256u), 0, stream>>>(
        sc.xn, down.codes, down.scales, a.w_inject, sc.lo, a.w_inject != nullptr ? a.inject_out : nullptr, a.T);
    if constexpr (NT == 1) {
        hip_hc_up_mix_t1_q8_kernel<<<dim3((unsigned) (kHipWidth / 8), 1u, 1u), dim3(128u), 0, stream>>>(
            sc.xn, sc.lo, up.codes, up.scales, a.mixed, reinterpret_cast<HipQ81Block*>(a.xq));
    } else {
        HipQ81Block* xq_ptr = (NT >= 2 && NT <= 8 && n_tiles == 1) ? reinterpret_cast<HipQ81Block*>(a.xq) : nullptr;
        hip_hc_up_mix_fast_kernel<NT><<<dim3((unsigned) (kHipWidth / 8), (unsigned) n_tiles, 1u), dim3(128u), 0, stream>>>(
            sc.xn, sc.lo, up.codes, up.scales, a.mixed, xq_ptr, a.T);
    }
}

}  // namespace

void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    (void) ensure_hip_scratch();
    std::lock_guard<std::mutex> lock(g_hip_mu);
    g_hip_copies[w] = HipFp8Copy{codes, scales};
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_hip_mu);
    return g_hip_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    HipFp8Copy down{}, up{};
    {
        std::lock_guard<std::mutex> lock(g_hip_mu);
        const auto d = g_hip_copies.find(a.w_down);
        const auto u = g_hip_copies.find(a.w_up);
        if (d == g_hip_copies.end() || u == g_hip_copies.end()) return false;
        down = d->second;
        up = u->second;
    }
    if (a.T < 1 || a.T > kHipMaxCols || a.n_embd != kHipWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.c_parts != nullptr && (a.c_k < 1 || a.c_k > kHipMaxParts)) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc_fp8_mix (HIP): invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    const HipScratch sc = ensure_hip_scratch();
    const cudaStream_t stream = (cudaStream_t) stream_;
    HipInputs in{};
    in.R = a.R;
    in.R_out = a.R_out;
    in.bo = a.bo_prev;
    in.c_parts = a.c_parts;
    in.c_w = a.c_w;
    in.c_shared = a.c_shared;
    in.c_k = a.c_k;
    in.inj_prev = a.inj_prev;
    in.w_norm = a.w_norm;
    in.eps = a.eps;
    in.T = a.T;
    in.mode = !a.apply ? 0 : (a.c_parts != nullptr ? 2 : 1);

    (void) cudaGetLastError();
    const int n_tiles = (a.T + kHipTileT - 1) / kHipTileT;
    if (a.T == 1 && sc.is_gfx11) {
        static int fused_grid[64] = {};
        int dev = 0;
        (void) cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && fused_grid[dev] == 0) {
            cudaDeviceProp prop{};
            int max_active = 0;
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_active, hip_hc_combine_down_inject_t1_kernel, 256, 0) == cudaSuccess &&
                max_active >= 1 && prop.multiProcessorCount >= kHipStreams) {
                const int cap = prop.multiProcessorCount * (max_active > 4 ? 4 : max_active);
                fused_grid[dev] = cap < (kHipRank + kHipStreams) ? cap : (kHipRank + kHipStreams);
            } else {
                fused_grid[dev] = -1;
            }
        }
        if (dev >= 0 && dev < 64 && fused_grid[dev] >= kHipStreams) {
            const int down_blocks = kHipRank + (a.w_inject != nullptr ? kHipStreams : 0);
            const unsigned g = (unsigned) (fused_grid[dev] < down_blocks ? fused_grid[dev] : down_blocks);
            hip_hc_combine_down_inject_t1_kernel<<<dim3(g, 1u, 1u), dim3(256u), 0, stream>>>(
                in, sc.xn, down.codes, down.scales, a.w_inject, up.codes, up.scales, sc.lo,
                a.w_inject != nullptr ? a.inject_out : nullptr, a.mixed,
                reinterpret_cast<HipQ81Block*>(a.xq), down_blocks);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    hip_hc_combine_norm_kernel<<<dim3(kHipStreams, (unsigned) a.T, 1u), dim3(256u), 0, stream>>>(in, sc.xn);
    switch (a.T) {
        case 1: launch_hip_down_up<1>(sc, down, up, a, n_tiles, stream); break;
        case 2: launch_hip_down_up<2>(sc, down, up, a, n_tiles, stream); break;
        case 3: launch_hip_down_up<3>(sc, down, up, a, n_tiles, stream); break;
        case 4: launch_hip_down_up<4>(sc, down, up, a, n_tiles, stream); break;
        case 5: launch_hip_down_up<5>(sc, down, up, a, n_tiles, stream); break;
        case 6: launch_hip_down_up<6>(sc, down, up, a, n_tiles, stream); break;
        case 7: launch_hip_down_up<7>(sc, down, up, a, n_tiles, stream); break;
        case 8: launch_hip_down_up<8>(sc, down, up, a, n_tiles, stream); break;
        default: launch_hip_down_up<0>(sc, down, up, a, n_tiles, stream); break;
    }
    if (a.xq != nullptr && (sc.is_gfx12 || a.T < 1 || a.T > 8)) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace basalt::kernels
#else
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "hc_fp8_mix_internal.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace basalt::kernels {
namespace {
using namespace fp8_tma;
using Bf = __nv_bfloat16;
using Pair = __nv_bfloat162;

template <int Width, int Rank>
struct Geometry {
    static constexpr int kWidth = Width, kRank = Rank, kStreams = 4;
    static constexpr int kTotal = Width * kStreams;
};
namespace hi = hc_fp8_mix_internal;
using Hc2048 = Geometry<hi::kWidth, hi::kRank>;
using G = Hc2048;
static_assert(G::kStreams == hi::kStreams && G::kTotal == hi::kTotal);

constexpr int kMaxColumns = 512;   // NInfer's fused medium route (kMedium)

// ---- Basalt's inputs ------------------------------------------------------------------------------------------------

enum class Mode { None, Block, Parts };   // R' = R; R + bo * gate; R + (sum_j w_j parts_j + shared) * gate

struct Inputs {
    const float* R;
    float* R_out;
    const float* bo;        // [m][H]
    const float* c_parts;   // [m][c_k][H]
    const float* c_w;       // [m][c_k]
    const float* c_shared;  // [m][H] or null
    int c_k;
    const float* inj_prev;  // [m][4], raw
    const float* w_norm;    // [4H], (1 + w)
    float epsilon;
    int columns;
};

__device__ __forceinline__ float gate_of(const Inputs& o, int row) { return 2.F * sigmoid(o.inj_prev[row] * .25F); }

// Eight consecutive block-output values of token t at feature d.
template <Mode M>
__device__ __forceinline__ void block8(const Inputs& o, int t, int d, float (&b)[8]) {
    if constexpr (M == Mode::Block) {
        const float4 lo = load_vec<float4>(o.bo + (std::int64_t) t * G::kWidth + d);
        const float4 hi = load_vec<float4>(o.bo + (std::int64_t) t * G::kWidth + d + 4);
        b[0] = lo.x; b[1] = lo.y; b[2] = lo.z; b[3] = lo.w; b[4] = hi.x; b[5] = hi.y; b[6] = hi.z; b[7] = hi.w;
    } else if constexpr (M == Mode::Parts) {
        const float* p = o.c_parts + (std::int64_t) t * o.c_k * G::kWidth + d;
        const float* w = o.c_w + t * o.c_k;
        float4 lo = load_vec<float4>(p), hi = load_vec<float4>(p + 4);
        const float w0 = w[0];
        b[0] = lo.x * w0; b[1] = lo.y * w0; b[2] = lo.z * w0; b[3] = lo.w * w0;
        b[4] = hi.x * w0; b[5] = hi.y * w0; b[6] = hi.z * w0; b[7] = hi.w * w0;
        for (int j = 1; j < o.c_k; ++j) {
            lo = load_vec<float4>(p + (std::int64_t) j * G::kWidth);
            hi = load_vec<float4>(p + (std::int64_t) j * G::kWidth + 4);
            const float wj = w[j];
            b[0] = fmaf(lo.x, wj, b[0]); b[1] = fmaf(lo.y, wj, b[1]); b[2] = fmaf(lo.z, wj, b[2]); b[3] = fmaf(lo.w, wj, b[3]);
            b[4] = fmaf(hi.x, wj, b[4]); b[5] = fmaf(hi.y, wj, b[5]); b[6] = fmaf(hi.z, wj, b[6]); b[7] = fmaf(hi.w, wj, b[7]);
        }
        if (o.c_shared != nullptr) {
            lo = load_vec<float4>(o.c_shared + (std::int64_t) t * G::kWidth + d);
            hi = load_vec<float4>(o.c_shared + (std::int64_t) t * G::kWidth + d + 4);
            b[0] += lo.x; b[1] += lo.y; b[2] += lo.z; b[3] += lo.w; b[4] += hi.x; b[5] += hi.y; b[6] += hi.z; b[7] += hi.w;
        }
    }
}

// The block output of token t at features d, d + 1 when it is the routed experts' combine, as block8 forms it: every
// pick's loads issued together (at most kMaxParts picks).
constexpr int kMaxParts = 16;
__device__ __forceinline__ float2 parts2(const Inputs& o, int t, int d) {
    const float* p = o.c_parts + (std::int64_t) t * o.c_k * G::kWidth + d;
    const float* w = o.c_w + t * o.c_k;
    float2 x[kMaxParts];
    float wj[kMaxParts];
#pragma unroll
    for (int j = 0; j < kMaxParts; ++j)
        if (j < o.c_k) {
            x[j] = load_vec<float2>(p + (std::int64_t) j * G::kWidth);
            wj[j] = w[j];
        }
    float2 sh{};
    if (o.c_shared != nullptr) sh = load_vec<float2>(o.c_shared + (std::int64_t) t * G::kWidth + d);
    float2 b{x[0].x * wj[0], x[0].y * wj[0]};
#pragma unroll
    for (int j = 1; j < kMaxParts; ++j)
        if (j < o.c_k) {
            b.x = fmaf(x[j].x, wj[j], b.x);
            b.y = fmaf(x[j].y, wj[j], b.y);
        }
    if (o.c_shared != nullptr) {
        b.x += sh.x;
        b.y += sh.y;
    }
    return b;
}

// combine_pack: eight values of residual row `row` (token t, stream row % 4) at feature d, updated; `dest` takes them
// (null: none).  Adds their squares to sum.  `formed`: the token's block output row, formed already (Mode::Parts).
template <Mode M>
__device__ __forceinline__ void combine8(const Inputs& o, int t, std::int64_t row, int d, float (&v)[8], float& sum,
                                         float* dest, const float* formed = nullptr) {
    const float* in = o.R + row * G::kWidth + d;
    const float4 lo = load_vec<float4>(in), hi = load_vec<float4>(in + 4);
    v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w; v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    if constexpr (M != Mode::None) {
        float b[8];
        if (formed != nullptr) {
            const float4 blo = load_vec<float4>(formed + d), bhi = load_vec<float4>(formed + d + 4);
            b[0] = blo.x; b[1] = blo.y; b[2] = blo.z; b[3] = blo.w; b[4] = bhi.x; b[5] = bhi.y; b[6] = bhi.z; b[7] = bhi.w;
        } else {
            block8<M>(o, t, d, b);
        }
        const float gate = gate_of(o, (int) row);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = fmaf(b[i], gate, v[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += v[i] * v[i];
    if (dest != nullptr) {
        store_vec(dest + row * G::kWidth + d, make_float4(v[0], v[1], v[2], v[3]));
        store_vec(dest + row * G::kWidth + d + 4, make_float4(v[4], v[5], v[6], v[7]));
    }
}

// normalize_pair over FP32 values and the FP32 gain (1 + w): the normalized BF16 words
__device__ __forceinline__ Bf16x8Pack normalize8(const float (&v)[8], const float* gain, float inverse) {
    const float4 g0 = load_vec<float4>(gain), g1 = load_vec<float4>(gain + 4);
    const float w[8]{g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    Bf16x8Pack r;
#pragma unroll
    for (int p = 0; p < 4; ++p)
        r.pair[p] = __floats2bfloat162_rn(v[2 * p] * inverse * w[2 * p], v[2 * p + 1] * inverse * w[2 * p + 1]);
    return r;
}

// ---- outputs (mix/fp8/kernel/output.cuh) ----------------------------------------------------------------------------

struct UpOutput {
    const Bf* z;     // the normalized rows, BF16 [m][4H]
    float* x;        // the mixed rows, FP32 [m][H]
    int columns;
};

// Store adjacent FP32 sigmoid values in 8-feature groups. Rotate the shared-memory bank groups by feature block so MMA
// writers and output readers can use vectors.
struct PackedGateOutput {
    template <int Tokens>
    __device__ static int at(int row, int token) {
        static_assert(Tokens % 8 == 0);
        return ((row / 8) * (Tokens / 8) + token / 8) * 64 + ((token % 8) ^ ((row / 8) % 4)) * 8 + row % 8;
    }

    template <class S>
    __device__ static void store(UpOutput o, const float* shared, int first, int token0) {
        constexpr int Features = S::kBlockRows / G::kStreams;
        constexpr int Tokens = S::kBlockTokens, Vectors = Features / 8;
        static_assert(S::kBlockRows % (G::kStreams * 8) == 0);
        for (int i = threadIdx.x; i < Tokens * Vectors; i += S::kThreads) {
            const int t = i / Vectors, d = i % Vectors * 8;
            const auto token = std::int64_t(token0) + t;
            if (token < o.columns) {
                float2 acc[4]{};
#pragma unroll
                for (int stream = 0; stream < G::kStreams; ++stream) {
                    const auto* z = o.z + token * G::kTotal + stream * G::kWidth + first / G::kStreams + d;
                    const uint4 bits = load_vec<uint4>(z);
                    const auto residual = load_vec<Bf16x8Pack>(&bits);
                    const auto* source = shared + at<Tokens>(stream * Features + d, t);
                    const auto lo = load_vec<float4>(source);
                    const auto hi = load_vec<float4>(source + 4);
                    const float2 gates[4]{{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const auto x = __bfloat1622float2(residual.pair[pair]);
                        acc[pair].x += __fmul_rn(gates[pair].x, x.x);
                        acc[pair].y += __fmul_rn(gates[pair].y, x.y);
                    }
                }
                float* out = o.x + token * G::kWidth + first / G::kStreams + d;
                store_vec(out, make_float4(acc[0].x * .25F, acc[0].y * .25F, acc[1].x * .25F, acc[1].y * .25F));
                store_vec(out + 4, make_float4(acc[2].x * .25F, acc[2].y * .25F, acc[3].x * .25F, acc[3].y * .25F));
            }
        }
    }
};

// Pairwise, 8x8 microtiles match A8 MMA lanes.
template <bool Coalesced = false>
struct A8UpEpilogue {
    struct GateInput {
        float2 normalized;
        float2 weight_scale;
    };

    template <class S>
    static constexpr int kSharedBytes = S::kBlockRows * S::kBlockTokens * 4;

    template <int Tokens>
    __device__ static int at(int r, int t) {
        static_assert(Tokens % 8 == 0);
        return ((r / 8) * (Tokens / 8) + t / 8) * 64 + (t % 8) * 8 + r % 8;
    }

    template <class S, bool GuardGates, class A, class LoadGateInput>
    __device__ __forceinline__ static void finish(UpOutput o, unsigned char* storage, A& values, int first, int token0,
                                                  LoadGateInput load) {
        constexpr int Rows = S::kBlockRows, Tokens = S::kBlockTokens, F = Rows / 4;
        static_assert(Rows % (4 * 8) == 0);
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
        auto* c = reinterpret_cast<float*>(storage);
        const auto store = [&](int r, int t, int token, float x, float y) {
            if (!GuardGates || token < o.columns) {
                const auto gate = load(r, t, token);
                *reinterpret_cast<float2*>(c + at<Tokens>(r, t)) =
                    make_float2(sigmoid(x * gate.weight_scale.x) * gate.normalized.x,
                                sigmoid(y * gate.weight_scale.y) * gate.normalized.y);
            }
        };
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int t = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
            const int token = GuardGates ? token0 + t : min(token0 + t, o.columns - 1);
            const int next = GuardGates ? token0 + t + 8 : min(token0 + t + 8, o.columns - 1);
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                const int r = wr * S::kWarpRows + mr * 8 + 2 * (lane & 3);
                const auto& v = values[mt][mr];
                store(r, t, token, v[0], v[1]);
                store(r, t + 8, next, v[2], v[3]);
            }
        }
        __syncthreads();
        for (int tile = warp; tile < Tokens / 8 * (F / 8); tile += S::kThreads / 32) {
            const int t = tile / (F / 8) * 8 + (lane >> 2), d = tile % (F / 8) * 8 + 2 * (lane & 3);
            if (token0 + t < o.columns) {
                float2 sum{0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const auto x = *reinterpret_cast<const float2*>(c + at<Tokens>(s * F + d, t));
                    sum.x += x.x;
                    sum.y += x.y;
                }
                *reinterpret_cast<float2*>(o.x + std::int64_t(token0 + t) * G::kWidth + first / 4 + d) =
                    make_float2(sum.x * .25F, sum.y * .25F);
            }
        }
    }

    template <class S, bool Full, class A>
    __device__ void finish_tile(UpOutput o, unsigned char* storage, A& values, int first, int token0, int, int) const {
        if constexpr (Coalesced) {
            constexpr int Tokens = S::kBlockTokens;
            const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
            const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
            auto* c = reinterpret_cast<float*>(storage);
#pragma unroll
            for (int mt = 0; mt < S::kMmaTokens; ++mt) {
                const int t = wt * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
                for (int mr = 0; mr < S::kMmaRows; ++mr) {
                    const int r = wr * S::kWarpRows + mr * 8 + 2 * (lane % 4);
                    const auto& v = values[mt][mr];
                    store_vec(c + PackedGateOutput::template at<Tokens>(r, t), make_float2(sigmoid(v[0]), sigmoid(v[1])));
                    store_vec(c + PackedGateOutput::template at<Tokens>(r, t + 8), make_float2(sigmoid(v[2]), sigmoid(v[3])));
                }
            }
            __syncthreads();
            // Full describes the encoded tile and can include private padding.
            PackedGateOutput::template store<S>(o, c, first, token0);
        } else {
            const auto load = [&](int row, int, int token) {
                constexpr int Features = S::kBlockRows / 4;
                const int stream = row / Features, d = first / 4 + row % Features;
                const auto z = load_vec<Pair>(o.z + (std::int64_t(token) * 4 + stream) * G::kWidth + d);
                return GateInput{__bfloat1622float2(z), make_float2(1.F, 1.F)};
            };
            finish<S, false>(o, storage, values, first, token0, load);
        }
    }
};

// ---- m > 2: the combine and the encoded down (fused_prefill.cuh, small.cuh) ---------------------------------------

template <int Parts, int Rows>
struct Segment : G {
    static constexpr int kSegmentPartitions = Parts, kSegmentK = kTotal / Parts;
    static constexpr int kSmallRows = Rows, kUpGroup = kRank;
    static constexpr bool kTokenMajorPartials = true;
};

// One CTA owns a stream. Each K segment supplies its scale and BF16 injection partials to the down reduction.
template <class S, Mode M, bool Inject>
__global__ __launch_bounds__(256) void combine_stream_encode(Inputs o, const Bf* weight, std::uint8_t* codes,
                                                             float* controls, Bf* normalized) {
    constexpr int H = S::kWidth, Parts = S::kSegmentPartitions, LocalParts = Parts / 4;
    static_assert(Parts >= 4 && Parts <= 32);
    constexpr int WarpsPerPart = 8 / LocalParts;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, t = blockIdx.x / 4, s = blockIdx.x % 4;
    const int start = (t * 4 + s) * H + tid * 8;
    float sum = 0;
    const int row = t * 4 + s;
    float v[8];
    // a programmatic launch: the down kernel's blocks are scheduled at once and wait for this grid themselves
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    combine8<M>(o, t, row, tid * 8, v, sum, M != Mode::None || o.R_out != o.R ? o.R_out : nullptr);
    __shared__ float sums[8], inverse, warp_maxima[8], warp_dots[4][8], segment_scales[LocalParts];
    sum = block_reduce_sum<256>(sum, sums);
    if (tid == 0) inverse = rsqrtf(sum * (1.F / H) + o.epsilon);
    __syncthreads();
    const Bf16x8Pack xn = normalize8(v, o.w_norm + s * H + tid * 8, inverse);
    store_vec(normalized + start, load_vec<uint4>(&xn));
    float2 x[4];
    float maximum = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        x[p] = __bfloat1622float2(xn.pair[p]);
        maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
    }
    if constexpr (Inject) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto w = load_vec<Bf16x8Pack>(weight + (j * 4 + s) * H + tid * 8);
            float a = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(w.pair[p]);
                a = fmaf(x[p].x, y.x, a);
                a = fmaf(x[p].y, y.y, a);
            }
            a = warp_reduce_sum(a);
            if (lane == 0) warp_dots[j][warp] = a;
        }
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    const int part = warp / WarpsPerPart, idx = t * Parts + s * LocalParts + part;
    if (warp % WarpsPerPart == 0) {
        if (lane == 0) {
            maximum = warp_maxima[warp];
#pragma unroll
            for (int i = 1; i < WarpsPerPart; ++i) maximum = fmaxf(maximum, warp_maxima[warp + i]);
            controls[idx] = segment_scales[part] = maximum / 448.F;
        }
        if constexpr (Inject)
            if (lane < 4) {
                float a = warp_dots[lane][warp];
#pragma unroll
                for (int i = 1; i < WarpsPerPart; ++i) a += warp_dots[lane][warp + i];
                controls[o.columns * Parts + idx * 4 + lane] = a;
            }
    }
    __syncthreads();
    const float inv = segment_scales[part] > 0 ? 1.F / segment_scales[part] : 0;
    alignas(8) std::uint16_t bits[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x[p].x * inv, x[p].y * inv), __NV_SATFINITE, __NV_E4M3);
    store_vec(codes + start, load_vec<uint2>(bits));
}

// a stage for every K step of a partition: the CTA's weight tiles are all requested before the wait
template <class Sg, int Columns>
struct SmallDownSchedule : Fp8A8TmaMmaSchedule<Columns, Sg::kSmallRows, 128, Columns / 16, Sg::kSmallRows / 16,
                                               Sg::kSegmentK / 128, 1> {
    static constexpr std::size_t kPartialBytes = std::size_t(Sg::kRank) * Sg::kSegmentPartitions * Columns * sizeof(float);
};

// Every CTA owns one fixed row/K partition and publishes raw FP32 partials.  The first stages' weight tiles are requested
// before the wait (a programmatic launch loads them during the combine), the combine's codes after it.
template <class Sg, int Columns>
__global__ __launch_bounds__(SmallDownSchedule<Sg, Columns>::kThreads, 1) void down_small(
    const __grid_constant__ Fp8TmaDescriptors maps, float* partials) {
    if (threadIdx.x == 0) trigger_dependents();
    using S = SmallDownSchedule<Sg, Columns>;
    constexpr int Rows = S::kBlockRows, K = S::kBlockK, Stages = S::kStages;
    constexpr int Steps = Sg::kSegmentK / K;
    static_assert(Sg::kSegmentK % K == 0 && Sg::kRank % Rows == 0);
    extern __shared__ __align__(128) unsigned char storage[];
    auto* x = storage;
    auto* w = x + Stages * Columns * K;
    auto* full = reinterpret_cast<std::uint64_t*>(storage + S::kStorageBytes);
    auto* empty = full + Stages;
    const int row = blockIdx.x / Sg::kSegmentPartitions * Rows;
    const int first_k = blockIdx.x % Sg::kSegmentPartitions * Steps;
    const int token0 = Sg::kTokenMajorPartials ? blockIdx.y * Columns : 0;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            cta_mbarrier_init(full + stage, 1);
            cta_mbarrier_init(empty + stage, S::kConsumerWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();
    // The weights are loaded before the dependency wait: they are written once at load and never by a kernel this
    // one can overlap.
    constexpr int Ahead = Stages < Steps ? Stages : Steps;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int kt = 0; kt < Ahead; ++kt) {
            cta_mbarrier_arrive_expect_tx(full + kt, (Columns + Rows) * K);
            tma_load_2d(w + kt * Rows * K, maps.weight.get(), (first_k + kt) * K, row, full + kt);
        }
    }
    wait_for_dependencies();
    if (threadIdx.x < S::kProducerThreads) {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int kt = 0; kt < Steps; ++kt) {
                const int stage = kt % Stages;
                if (kt >= Ahead) {
                    cta_mbarrier_wait(empty + stage, 1U ^ ((kt / Stages) & 1U));
                    cta_mbarrier_arrive_expect_tx(full + stage, (Columns + Rows) * K);
                    tma_load_2d(w + stage * Rows * K, maps.weight.get(), (first_k + kt) * K, row, full + stage);
                }
                tma_load_2d(x + stage * Columns * K, maps.activation.get(), (first_k + kt) * K, token0, full + stage);
            }
        }
        return;
    }
    const int warp = (threadIdx.x - S::kProducerThreads) / 32, lane = threadIdx.x % 32;
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int kt = 0; kt < Steps; ++kt) {
        const int stage = kt % Stages;
        cta_mbarrier_wait(full + stage, (kt / Stages) & 1U);
        fp8_mma_compute_stage<S>(x + stage * Columns * K, w + stage * Rows * K, sum, warp, lane);
        cta_fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) cta_mbarrier_arrive(empty + stage);
    }
#pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp % S::kWarpsRows * S::kWarpRows + mr * 8 + 2 * (lane % 4);
            constexpr int TokenStride = Sg::kTokenMajorPartials ? Sg::kSegmentPartitions * Sg::kRank : Rows;
            const int part = blockIdx.x % Sg::kSegmentPartitions;
            auto* out = Sg::kTokenMajorPartials
                            ? partials + ((token0 + token) * Sg::kSegmentPartitions + part) * Sg::kRank + row + r
                            : partials + blockIdx.x * Columns * Rows + token * Rows + r;
            *reinterpret_cast<float2*>(out) = make_float2(sum[mt][mr][0], sum[mt][mr][1]);
            *reinterpret_cast<float2*>(out + 8 * TokenStride) = make_float2(sum[mt][mr][2], sum[mt][mr][3]);
        }
    }
}

template <class Sg>
inline int down_control_elements(int columns, bool injection) {
    return columns * Sg::kSegmentPartitions * (injection ? Sg::kStreams + 1 : 1);
}

// The compact TMA route puts every rank row of a token/partition together.  `injection` takes the raw dots.
template <class Sg, bool Injection, int PartialColumns>
__global__ __launch_bounds__(Sg::kUpGroup) void finish_small_down(const float* partial, const Bf* weights,
                                                                  const float* control, std::uint8_t* codes,
                                                                  float* scales, float* injection, int columns) {
    if (threadIdx.x == 0) trigger_dependents();
    wait_for_dependencies();
    const int tid = threadIdx.x, token = blockIdx.y, group = blockIdx.x;
    const int row = group * Sg::kUpGroup + tid;
    float sum = 0;
#pragma unroll
    for (int part = 0; part < Sg::kSegmentPartitions; ++part) {
        const int index = (token * Sg::kSegmentPartitions + part) * Sg::kRank + row;
        sum = fmaf(partial[index], control[token * Sg::kSegmentPartitions + part], sum);
    }
    const float value = silu(sum * __bfloat162float(weights[row]) * .25F);
    const float maximum = block_max_broadcast<Sg::kUpGroup>(fabsf(value));
    const float scale = maximum > 0 ? maximum / 448.F : 0.F;
    const float inverse = scale > 0 ? 1.F / scale : 0.F;
    codes[token * Sg::kRank + row] = __nv_cvt_float_to_fp8(value * inverse, __NV_SATFINITE, __NV_E4M3);
    if (tid == 0) scales[token * (Sg::kRank / Sg::kUpGroup) + group] = scale;
    if constexpr (Injection) {
        if (group == 0 && tid < Sg::kStreams) {
            float dot = 0;
#pragma unroll
            for (int part = 0; part < Sg::kSegmentPartitions; ++part)
                dot += control[columns * Sg::kSegmentPartitions + (token * Sg::kSegmentPartitions + part) * Sg::kStreams + tid];
            injection[token * Sg::kStreams + tid] = dot;
        }
    }
}

// ---- the up products --------------------------------------------------------------------------------------------

template <class Sg, int Tokens>
struct GroupedUpSchedule : Fp8A8MmaSchedule<Tokens, 32, Sg::kUpGroup, Tokens / 16, 64 / Tokens, 2, 2, Cache::cg,
                                            Cache::ca, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast> {
    static constexpr int kStages = Sg::kRank == Sg::kUpGroup ? 1 : 2;
    static constexpr int kScaleOffset = kStages * (Tokens + 32) * Sg::kUpGroup;
    static constexpr int kWeightScaleOffset = kScaleOffset + Tokens * (Sg::kRank / Sg::kUpGroup) * 4;
    static constexpr int kNormalizedOffset = kWeightScaleOffset + 32 * 2;
    static constexpr int kSharedBytes = kNormalizedOffset + Tokens * 32 * 2;
};

// Scales and normalized values enter shared memory with the first K group.
// Latent (the stream route): the rank vector arrives as FP32 values (finish_small_down's SiLU outputs) and is quantized
// here as finish_small_down quantizes it; the staged rows are copied to `updated`.
template <class Sg, int Tokens, bool Latent>
__global__ __launch_bounds__(128, 2) void grouped_up_kernel(const std::uint8_t* input, const float* input_scales,
                                                            const std::uint8_t* weights, const Bf* weight_scales,
                                                            UpOutput output, const float* latent, const float* staged,
                                                            float* updated) {
    using S = GroupedUpSchedule<Sg, Tokens>;
    constexpr int Rows = S::kBlockRows, Group = Sg::kUpGroup, Groups = Sg::kRank / Group;
    constexpr int Threads = S::kThreads;
    static_assert(Sg::kRank % Group == 0);
    static_assert(A8UpEpilogue<>::template kSharedBytes<S> <= S::kScaleOffset);
    auto* shared = shared_storage<S::kSharedBytes>();
    auto* x = shared;
    auto* w = x + S::kStages * Tokens * Group;
    auto* scales = reinterpret_cast<float*>(shared + S::kScaleOffset);
    auto* row_scales = reinterpret_cast<Bf*>(shared + S::kWeightScaleOffset);
    auto* normalized = reinterpret_cast<Bf*>(shared + S::kNormalizedOffset);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = blockIdx.x * Rows;
    if constexpr (!Latent) {   // blockIdx.y: the window's tile of Tokens columns (a column's products are its own)
        const int c0 = (int) blockIdx.y * Tokens;
        input += (std::size_t) c0 * Sg::kRank;
        input_scales += (std::size_t) c0 * Groups;
        output.z += (std::int64_t) c0 * Sg::kTotal;
        output.x += (std::int64_t) c0 * Sg::kWidth;
        output.columns = min(Tokens, output.columns - c0);
    }
    const auto stage_weight = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
            const int row = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k = tid % (Group / 16) * 16;
            const int parent = row / (Rows / 4) * Sg::kWidth + row_begin / 4 + row % (Rows / 4);
            cp_async<16, Cache::cg>(w + (slot * Rows + row) * Group + fp8_mma_shared_byte<S>(row, k),
                                    weights + parent * Sg::kRank + group * Group + k);
        }
    };
    const auto stage_input = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < (Latent ? 0 : Tokens * (Group / 16) / Threads); ++i) {
            const int row = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k = tid % (Group / 16) * 16;
            const bool valid = row < output.columns;
            cp_async_zfill<16, Cache::ca>(x + (slot * Tokens + row) * Group + fp8_mma_shared_byte<S>(row, k),
                                          input + (valid ? row : 0) * Sg::kRank + group * Group + k, valid ? 16 : 0);
        }
        if (group == 0) {
            if (!Latent && tid < Tokens * Groups / 4) {
                const int bytes = min(16, max(0, (output.columns * Groups - tid * 4) * 4));
                cp_async_zfill<16, Cache::ca>(scales + tid * 4, input_scales + (bytes ? tid * 4 : 0), bytes);
            }
            if (tid < Sg::kStreams)
                cp_async<16, Cache::ca>(row_scales + tid * (Rows / Sg::kStreams),
                                        weight_scales + tid * Sg::kWidth + row_begin / Sg::kStreams);
            if (tid < Tokens * Sg::kStreams) {
                const int token = tid / Sg::kStreams, stream = tid % Sg::kStreams;
                const bool valid = token < output.columns;
                cp_async_zfill<16, Cache::ca>(
                    normalized + A8UpEpilogue<>::template at<Tokens>(stream * (Rows / Sg::kStreams), token),
                    output.z + std::int64_t(valid ? token : 0) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams,
                    valid ? 16 : 0);
            }
        }
    };
    const auto stage = [&](int slot, int group) {
        stage_weight(slot, group);
        stage_input(slot, group);
        cp_commit();
    };
    // Weight reads are independent of the preceding down projection.
    stage_weight(0, 0);
    if constexpr (Groups > 1) stage_weight(1, 1);
    // the next kernel (the q8_1 rows, then the attention or the MoE) stages its weights while this one finishes
    if (threadIdx.x == 0) trigger_dependents();
    wait_for_dependencies();
    stage_input(0, 0);
    cp_commit();
    if constexpr (Latent) {
        static_assert(Groups == 1 && 2 * Threads == Sg::kRank);
        __shared__ float maxima[Threads / 32];
        for (int t = 0; t < output.columns; ++t) {
            const float v0 = latent[t * Sg::kRank + tid], v1 = latent[t * Sg::kRank + Threads + tid];
            const float m = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            if (lane == 0) maxima[warp] = m;
            __syncthreads();
            float maximum = maxima[0];
#pragma unroll
            for (int i = 1; i < Threads / 32; ++i) maximum = fmaxf(maximum, maxima[i]);
            const float scale = maximum > 0 ? maximum / 448.F : 0.F;
            const float inverse = scale > 0 ? 1.F / scale : 0.F;
            x[t * Group + fp8_mma_shared_byte<S>(t, tid)] = __nv_cvt_float_to_fp8(v0 * inverse, __NV_SATFINITE, __NV_E4M3);
            x[t * Group + fp8_mma_shared_byte<S>(t, Threads + tid)] =
                __nv_cvt_float_to_fp8(v1 * inverse, __NV_SATFINITE, __NV_E4M3);
            if (tid == 0) scales[t] = scale;
            __syncthreads();
        }
        if (staged != nullptr && tid < 32 * output.columns) {
            const int t = tid / 32, stream = tid % 32 / 8, f = tid % 8;
            const std::int64_t at = std::int64_t(t) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams + f;
            updated[at] = staged[at];
        }
    }
    if constexpr (Groups > 1) {
        stage_input(1, 1);
        cp_commit();
    }
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int group = 0; group < Groups; ++group) {
        const int slot = group % S::kStages;
        if (group + 2 <= Groups)
            cp_wait<1>();
        else
            cp_wait<0>();
        __syncthreads();
        float value[S::kMmaTokens][S::kMmaRows][4]{};
        fp8_mma_compute_stage<S>(x + slot * Tokens * Group, w + slot * Rows * Group, value, warp, lane);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
            const float s0 = scales[token * Groups + group];
            const float s1 = scales[(token + 8) * Groups + group];
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                sum[mt][mr][0] = fmaf(value[mt][mr][0], s0, sum[mt][mr][0]);
                sum[mt][mr][1] = fmaf(value[mt][mr][1], s0, sum[mt][mr][1]);
                sum[mt][mr][2] = fmaf(value[mt][mr][2], s1, sum[mt][mr][2]);
                sum[mt][mr][3] = fmaf(value[mt][mr][3], s1, sum[mt][mr][3]);
            }
        }
        __syncthreads();
        if (group + 2 < Groups) stage(slot, group + 2);
    }
    const auto load = [&](int row, int token, int) {
        const auto z = load_vec<Pair>(normalized + A8UpEpilogue<>::template at<Tokens>(row, token));
        return typename A8UpEpilogue<>::GateInput{__bfloat1622float2(z),
                                                  __bfloat1622float2(*reinterpret_cast<const Pair*>(row_scales + row))};
    };
    A8UpEpilogue<>::template finish<S, true>(output, shared, sum, row_begin, 0, load);
}

// ---- m <= 2: the stream route ---------------------------------------------------------------------------------------
//
// The encoded route's arithmetic at a few tokens in two kernels, so a token's bits do not depend on its window's size:
// its rows, E4M3 codes and segment scales are formed as combine_stream_encode forms them, its down partials are
// down_small's MMA chains (16 k32 steps a K segment; the window's other rows are zero), finish_small_down's reduction
// and SiLU follow in the same CTA, and grouped_up_kernel quantizes the rank vector and runs the up product.

// wider windows than kStreamColumns take the encoded route
using hi::kStreamColumns;
using hi::kDownParts;
constexpr int kDownSegmentK = G::kTotal / kDownParts, kDownSteps = kDownSegmentK / 32;
constexpr int kDownRowsPerCta = 8, kDownWeightBytes = kDownRowsPerCta * G::kTotal;
static_assert(kDownParts == Segment<16, 16>::kSegmentPartitions && G::kRank / kDownRowsPerCta == 32);

template <int Columns>
constexpr int stream_down_shared_bytes() { return kDownWeightBytes + Columns * G::kTotal; }

// One CTA owns eight rank rows and every K segment.  Its 1024 threads form four 256-thread groups, a stream each, that
// repeat combine_stream_encode's CTA for every token; warps 0..15 then run a K segment's MMA chain each.  The staged and
// normalized rows are written by lane `blockIdx.x` of every warp (the 32 CTAs share the writes); the injection dots by
// CTA j for the injection row j.
template <int Columns, Mode M, bool Inject>
__global__ __launch_bounds__(1024, 1) void combine_stream_down(Inputs o, const std::uint8_t* down_codes,
                                                                const Bf* down_scales, const Bf* inject_w, float* staged,
                                                                Bf* normalized, float* values, float* inject_out) {
    constexpr int H = G::kWidth, R = G::kRank, K = G::kTotal, Parts = kDownParts, Rows = kDownRowsPerCta;
    extern __shared__ __align__(16) unsigned char storage[];
    std::uint8_t* weights = storage;                     // [part][k32 step][row][32], then the partials
    std::uint8_t* codes = storage + kDownWeightBytes;    // [Columns][K]
    __shared__ float sums[Columns][4][8], inverse[Columns][4], maxima[Columns][32], dots[Columns][32], scales[Columns][Parts], inject_parts[Columns][Parts];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, s = tid / 256, i = tid % 256;
    const int row0 = blockIdx.x * Rows;
    // the CTA's down rows, before the wait
    for (int c = tid; c < Rows * K / 16; c += 1024) {
        const int g = c / (K / 16), kc = c % (K / 16);   // row, 16-byte chunk of the row
        const int part = kc / (kDownSegmentK / 16), step = kc / 2 % kDownSteps, half = kc % 2;
        cp_async<16, Cache::cg>(weights + ((part * kDownSteps + step) * Rows + g) * 32 + half * 16,
                                down_codes + (std::size_t) (row0 + g) * K + kc * 16);
    }
    cp_commit();
    const bool injects = Inject && blockIdx.x < 4;
    uint4 iw{};
    if (injects) iw = load_ldg<uint4>(inject_w + (blockIdx.x * 4 + s) * H + i * 8);
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    const bool writer = lane == (int) blockIdx.x;
    // The routed experts' combine once a feature (the four stream groups read the same block output), every pick's
    // loads in flight together; the stream groups read it from shared memory.
    __shared__ __align__(16) float formed[M == Mode::Parts ? Columns : 1][M == Mode::Parts ? G::kWidth : 4];
    if constexpr (M == Mode::Parts) {
        static_assert(G::kWidth == 2 * 1024);
#pragma unroll
        for (int t = 0; t < Columns; ++t) *reinterpret_cast<float2*>(&formed[t][2 * tid]) = parts2(o, t, 2 * tid);
        __syncthreads();
    }
    // The window's tokens run each phase together (every token's loads in flight at once, three barriers for the whole
    // window); a token's arithmetic is the same chain whatever the window's width.
    float v[Columns][8], sum[Columns];
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        sum[t] = 0;
        combine8<M>(o, t, t * 4 + s, i * 8, v[t], sum[t], staged != nullptr && writer ? staged : nullptr,
                    M == Mode::Parts ? formed[t] : nullptr);
        // block_reduce_sum<256> over the stream's group
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) sums[t][s][i / 32] = sum[t];
    }
    __syncthreads();
    if (i < 32) {
#pragma unroll
        for (int t = 0; t < Columns; ++t) {
            float x = i < 8 ? sums[t][s][i] : 0.0f;
            x = warp_reduce_sum<8>(x);
            if (i == 0) inverse[t][s] = rsqrtf(x * (1.F / H) + o.epsilon);
        }
    }
    __syncthreads();
    Bf16x8Pack xn[Columns];
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const int row = t * 4 + s;
        xn[t] = normalize8(v[t], o.w_norm + s * H + i * 8, inverse[t][s]);
        if (writer) store_vec(normalized + (std::int64_t) row * H + i * 8, load_vec<uint4>(&xn[t]));
        float2 x[4];
        float maximum = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            x[p] = __bfloat1622float2(xn[t].pair[p]);
            maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
        }
        if (injects) {
            const auto w = load_vec<Bf16x8Pack>(&iw);
            float a = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(w.pair[p]);
                a = fmaf(x[p].x, y.x, a);
                a = fmaf(x[p].y, y.y, a);
            }
            a = warp_reduce_sum(a);
            if (lane == 0) dots[t][warp] = a;
        }
        maximum = warp_max(maximum);
        if (lane == 0) maxima[t][warp] = maximum;
    }
    __syncthreads();
    const int part = warp / 2;   // the stream's segment (two warps a segment)
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float scale = fmaxf(maxima[t][2 * part], maxima[t][2 * part + 1]) / 448.F;
        if (tid == part * 64) {
            scales[t][part] = scale;
            if (injects) inject_parts[t][part] = dots[t][2 * part] + dots[t][2 * part + 1];
        }
        const float inv = scale > 0 ? 1.F / scale : 0;
        alignas(8) std::uint16_t bits[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 x = __bfloat1622float2(xn[t].pair[p]);
            bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x.x * inv, x.y * inv), __NV_SATFINITE, __NV_E4M3);
        }
        store_vec(codes + t * K + s * H + i * 8, load_vec<uint2>(bits));
    }
    if (injects) __syncthreads();   // inject_parts: written by each segment's first thread above, read by tid < Columns
    if (injects && tid < Columns) {
        float dot = 0;
#pragma unroll
        for (int part = 0; part < Parts; ++part) dot += inject_parts[tid][part];
        inject_out[tid * 4 + blockIdx.x] = dot;
    }
    cp_wait<0>();
    __syncthreads();
    const int g = lane / 4, q = lane % 4;
    float c[4]{};
    if (warp < Parts) {
#pragma unroll
        for (int j = 0; j < kDownSteps; ++j) {
            const std::uint8_t* wf = weights + ((warp * kDownSteps + j) * Rows + g) * 32;
            unsigned a0 = 0, a2 = 0;
            if (g < Columns) {
                const std::uint8_t* xr = codes + g * K + warp * kDownSegmentK + 32 * j;
                a0 = *reinterpret_cast<const unsigned*>(xr + 4 * q);
                a2 = *reinterpret_cast<const unsigned*>(xr + 16 + 4 * q);
            }
            mma_fp8_e4m3(c[0], c[1], c[2], c[3], a0, 0U, a2, 0U, *reinterpret_cast<const unsigned*>(wf + 4 * q),
                         *reinterpret_cast<const unsigned*>(wf + 16 + 4 * q));
        }
    }
    __syncthreads();   // the weights are read: their space takes the partials [part][Columns][Rows]
    float* partial = reinterpret_cast<float*>(storage);
    if (warp < Parts && g < Columns) {
        partial[(warp * Columns + g) * Rows + 2 * q] = c[0];
        partial[(warp * Columns + g) * Rows + 2 * q + 1] = c[1];
    }
    __syncthreads();
    if (tid < Columns * Rows) {
        const int t = tid / Rows, r = tid % Rows;
        float sum = 0;
#pragma unroll
        for (int part = 0; part < Parts; ++part) sum = fmaf(partial[(part * Columns + t) * Rows + r], scales[t][part], sum);
        values[t * R + row0 + r] = silu(sum * __bfloat162float(down_scales[row0 + r]) * .25F);
    }
}

// ---- scratch, registry, dispatch ----------------------------------------------------------------------------------

struct Scratch {
    std::uint8_t* codes;   // [m][4H] down activations, then (aliased) [m][R] up activations
    float* controls;       // segment scales, injection partials, then the up scales
    float* partials;
    Bf* normalized;        // [m][4H]
    float* staged;         // [m][4H] (stream route)
};
constexpr std::size_t kCodesBytes = (std::size_t) kMaxColumns * G::kTotal;
constexpr std::size_t kControlBytes = (std::size_t) kMaxColumns * (16 * 5 + 1) * 4;
constexpr std::size_t kPartialBytes = (std::size_t) G::kRank * 16 * kMaxColumns * sizeof(float);   // 16 K segments
constexpr std::size_t kNormalizedBytes = (std::size_t) kMaxColumns * G::kTotal * 2;
constexpr std::size_t kStagedBytes = (std::size_t) 4 * G::kTotal * 4;
constexpr std::size_t kSlotBytes = kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes + kStagedBytes;
constexpr int kSlots = 2;

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};
std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, char*> g_scratch;   // by device
int g_slot = 0;

// the current device's scratch, allocated with its first copy (the reads may run inside a graph capture)
char* scratch_base(bool allocate) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_mu);
    char*& base = g_scratch[dev];
    if (base == nullptr && allocate && cudaMalloc(&base, kSlots * kSlotBytes) != cudaSuccess) base = nullptr;
    if (base == nullptr) {
        basalt::log::error("basalt", "hc read: no VRAM for the reads' scratch on CUDA%d", dev);
        std::abort();
    }
    return base;
}

Scratch scratch_at(int slot) {
    char* p = scratch_base(false) + (std::size_t) slot * kSlotBytes;
    Scratch s;
    s.codes = reinterpret_cast<std::uint8_t*>(p);
    s.controls = reinterpret_cast<float*>(p + kCodesBytes);
    s.partials = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes);
    s.normalized = reinterpret_cast<Bf*>(p + kCodesBytes + kControlBytes + kPartialBytes);
    s.staged = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes);
    return s;
}

Scratch scratch() {
    const Scratch s = scratch_at(g_slot);
    g_slot = (g_slot + 1) % kSlots;
    return s;
}

// every window width takes the same K segments (an E4M3 scale per 512 values of a stream row): a token's rounding does
// not depend on the window it is in
template <class F>
decltype(auto) with_segments(int, F f) {
    return f.template operator()<Segment<16, 16>, 16>();
}

template <class F>
decltype(auto) with_mode(Mode m, F&& f) {
    switch (m) {
    case Mode::None: return f.template operator()<Mode::None>();
    case Mode::Block: return f.template operator()<Mode::Block>();
    default: return f.template operator()<Mode::Parts>();
    }
}

struct Read {
    Inputs in;
    Fp8Copy down, up;
    const Bf* inject;    // [4][4H] or null
    float* inject_out;   // [m][4] raw dots
    float* mixed;        // [m][H]
};

// whether the stream route stages R' for the up kernel to copy to R_out
bool stream_stages(const Read& r, Mode mode) { return mode != Mode::None || r.in.R_out != r.in.R; }

void launch_stream_down(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    float* values = s.partials;   // [m][R] the SiLU outputs
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<int Columns, bool Inject>() {
            constexpr auto kernel = combine_stream_down<Columns, M, Inject>;
            const int bytes = prepare_shared<stream_down_shared_bytes<Columns>(), kernel, true>();
            // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
            launch_pdl(kernel, dim3(G::kRank / kDownRowsPerCta), dim3(1024), (std::size_t) bytes, stream, r.in,
                       (const std::uint8_t*) r.down.codes, reinterpret_cast<const Bf*>(r.down.scales), r.inject,
                       stage ? s.staged : nullptr, s.normalized, values, r.inject_out);
            FP8_TMA_CUDA_CHECK(cudaGetLastError());
        };
        const auto columns = [&]<bool Inject>() {
            switch (m) {
            case 1: return submit.template operator()<1, Inject>();
            default: return submit.template operator()<2, Inject>();
            }
        };
        if (r.inject != nullptr)
            columns.template operator()<true>();
        else
            columns.template operator()<false>();
    });
}

// a programmatic dependent of the down kernel, or (`plain`) a plain launch
void launch_stream_up(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool plain) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    const float* values = s.partials;
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr auto kernel = grouped_up_kernel<Sg, 16, true>;
    const int bytes = prepare_shared<S::kSharedBytes, kernel>();
    const dim3 grid(G::kTotal / S::kBlockRows);
    const UpOutput output{s.normalized, r.mixed, m};
    const float* staged = stage ? s.staged : nullptr;
    if (plain)
        kernel<<<grid, S::kThreads, bytes, stream>>>((const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                                     reinterpret_cast<const Bf*>(r.up.scales), output, values, staged,
                                                     r.in.R_out);
    else
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(S::kThreads), std::size_t(bytes), stream}, kernel,
                                            (const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                            reinterpret_cast<const Bf*>(r.up.scales), output, values, staged, r.in.R_out));
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void launch_stream(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    launch_stream_down(r, mode, s, stream);
    launch_stream_up(r, mode, s, stream, false);
}

// `dependent`: down_small starts during the combine (its weight tiles load while the combine runs); otherwise it is a
// plain launch after it
template <class Sg, int T, bool Inject>
void launch_encoded_segments(const Read& r, Scratch s, cudaStream_t stream, bool dependent) {
    const int m = r.in.columns;
    using D = SmallDownSchedule<Sg, T>;
    const Fp8TmaDescriptors maps{fp8_tma_map(s.codes, m, G::kTotal, D::kBlockTokens, D::kBlockK),
                                 fp8_tma_map(r.down.codes, G::kRank, G::kTotal, D::kBlockRows, D::kBlockK)};
    constexpr auto kernel = down_small<Sg, T>;
    const int bytes = prepare_shared<D::kSharedBytes, kernel, true>();
    const dim3 grid(G::kRank / D::kBlockRows * Sg::kSegmentPartitions, div_up(m, T));
    if (dependent)
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(D::kThreads), std::size_t(bytes), stream}, kernel, maps, s.partials));
    else
        kernel<<<grid, D::kThreads, bytes, stream>>>(maps, s.partials);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    // The reduction consumes only partials and controls: its output replaces down's codes.
    const int controls = down_control_elements<Sg>(m, Inject);
    FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kRank / Sg::kUpGroup, m), dim3(Sg::kUpGroup), 0, stream},
                                   finish_small_down<Sg, Inject, T>, (const float*) s.partials,
                                   reinterpret_cast<const Bf*>(r.down.scales), (const float*) s.controls, s.codes,
                                   s.controls + controls, r.inject_out, m));
}

void launch_encoded(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool dependent_down) {
    const int m = r.in.columns;
    const bool inject = r.inject != nullptr;
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<bool Inject>() {
            with_segments(m, [&]<class Sg, int T>() {
                // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
                launch_pdl(combine_stream_encode<Sg, M, Inject>, dim3(m * G::kStreams), dim3(256), 0, stream, r.in,
                           r.inject, s.codes, s.controls, s.normalized);
                FP8_TMA_CUDA_CHECK(cudaGetLastError());
                launch_encoded_segments<Sg, T, Inject>(r, s, stream, dependent_down);
            });
        };
        if (inject)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    });
    const int controls = with_segments(m, [&]<class Sg, int>() { return down_control_elements<Sg>(m, inject); });
    const std::uint8_t* ucodes = s.codes;
    const float* uscales = s.controls + controls;
    const UpOutput output{s.normalized, r.mixed, m};
    // the up product in tiles of 16 columns (blockIdx.y), for every window width the same kernel and bits a column
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr auto kernel = grouped_up_kernel<Sg, 16, false>;
    const int bytes = prepare_shared<S::kSharedBytes, kernel>();
    FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16)), dim3(S::kThreads),
                                         std::size_t(bytes), stream},
                                        kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output,
                                        (const float*) nullptr, (const float*) nullptr, (float*) nullptr));
}

// The read's copies and inputs (false: w_down or w_up has no copy); an invalid read aborts.
bool prepare_read(const HcFusedArgs& a, Read& r, Mode& mode) {
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        r.down = d->second;
        r.up = u->second;
    }
    if (a.T < 1 || a.T > kMaxColumns || a.n_embd != G::kWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.c_parts != nullptr && (a.c_k < 1 || a.c_k > kMaxParts)) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    r.in = Inputs{a.R, a.R_out, a.bo_prev, a.c_parts, a.c_w, a.c_shared, a.c_k, a.inj_prev, a.w_norm, a.eps, a.T};
    r.inject = reinterpret_cast<const Bf*>(a.w_inject);
    r.inject_out = a.w_inject != nullptr ? a.inject_out : nullptr;
    r.mixed = a.mixed;
    mode = !a.apply ? Mode::None : a.c_parts != nullptr ? Mode::Parts : Mode::Block;
    return true;
}

}  // namespace

void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    scratch_base(true);
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (a.T <= kStreamColumns)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, true);
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

namespace hc_fp8_mix_internal {

bool read_on(const HcFusedArgs& a, Route route, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (route == Route::Stream)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, route == Route::Encoded);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

bool stream_kernel(const HcFusedArgs& a, bool up, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch_at(0);
    if (up)
        launch_stream_up(r, mode, s, stream, true);
    else
        launch_stream_down(r, mode, s, stream);
    return true;
}

}  // namespace hc_fp8_mix_internal

}  // namespace basalt::kernels
#endif  // !BASALT_BACKEND_HIP
