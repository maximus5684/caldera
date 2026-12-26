// src/models/qwen4exp/kernels/shared_expert.cu - the shared expert.
//
// the Python reference, transcribed:
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)      <- SILU GOES ON GATE, not on up
//     h = h @ down_shexp.T                                (nt, n_embd)
//     g = sigmoid(x @ gate_inp_shexp)                     (nt,) ONE SCALAR PER TOKEN
//     return h * g[:, None]
//
// TWO THINGS HERE WERE BELIEVED WRONG FOR MANY ROUNDS and the model definition records both.  SILU GOES ON THE
// GATE TENSOR: the opposite reading is plausible, produces the right shapes, and is wrong.  And
// `ffn_gate_inp_shexp` is `(n_embd,)` whose output is "one value per token" - a SCALAR gate obtained by dotting
// that vector with the hidden state, NOT a per-expert gate and NOT a per-dimension elementwise one.  Both were
// live readings of the same shapes until the source comment settled them.
//
// The result is ADDED to the routed output - not router-weighted, not renormalised against it.
//
// The canonical projections use their explicit Q8_0/Q8_K activation images. The scalar gate reads the original F32
// input and uses the BF16 MMVF plus an FP32 sigmoid. Native projection overrides independently select CUDA Q8_1
// MMVQ and FP32 SwiGLU.
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/s2_gemv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/s_gemv.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"

#include "basalt/gpu/runtime.hpp"
#if !defined(BASALT_BACKEND_HIP)
#include <cuda_fp16.h>
#endif

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "basalt/log.hpp"
#include "basalt/kernels/dp4a.hpp"
#include <cuda_fp16.h>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 128;

// The fp16 conversion lives in one place (`f16_bits.hpp`), with the regimes spelled out: a private copy that
// tests `exp >= 31` conflates an f32 inf/NaN with an out-of-range finite exponent and returns a NaN for every
// FINITE value that overflows fp16 (1e30, 65536, 1e45) instead of saturating to inf.

// silu(x) = x / (1 + exp(-x)), written as the Python reference writes it, in DOUBLE then cast - the reference works in
// float64 and a float32 exp differs in the last bits.  The multiplication by `up` is the reference's order.
__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double x = (double) gate[i];
    out[i] = (float) (x / (1.0 + exp(-x))) * up[i];
}

__global__ void native_swiglu_kernel(const float* gate, const float* up, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Pinned CUDA unary.cuh op_silu, then unary_gated_op_kernel's multiply.
    // Explicit intrinsics reproduce its --use_fast_math operations without
    // changing compilation of the canonical arithmetic in this file.
    out[i] = __fdividef(gate[i], 1.0f + __expf(-gate[i])) * up[i];
}

/// The MoE block's final combination.  See the header for the two readings it exists to pin.
__global__ void moe_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                   const float* __restrict__ shared, float* __restrict__ y, int n_embd,
                                   int k, int has_shared) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) return;
    // Accumulate in DOUBLE, in the reference's own order (`for i in range(k): out[t] += w[t,i] * g[0]`).
    // f32 would be defensible for ten terms, but the reference is float64 and this is one line.
    double acc = 0.0;
    for (int e = 0; e < k; ++e) acc += (double) weights[e] * (double) parts[(size_t) e * n_embd + j];
    // The SHARED output is added PLAIN - not router-weighted, not renormalised against the routed sum.
    if (has_shared) acc += (double) shared[j];
    y[j] = (float) acc;
}

}  // namespace

namespace {
__global__ void sigmoid_scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    pdl_launch_dependents();
    pdl_wait();
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-g[t]));
        out[(size_t) t * n + i] *= gt;
    }
}

#if defined(BASALT_BACKEND_HIP)
struct HipShQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(HipShQ81Block) == 36, "HipShQ81Block size");

template<int NC>
__global__ void __launch_bounds__(128) hip_i8row_swiglu_down_scale_kernel(
        const int8_t* __restrict__ w, const float* __restrict__ scales,
        const float* gate, const float* up, const float* g, float* __restrict__ out,
        int n_in, int n_out) {
    extern __shared__ HipShQ81Block sh_xs[];
    int8_t* const sh_qs = reinterpret_cast<int8_t*>(sh_xs);
    float* const sh_d = reinterpret_cast<float*>(sh_qs + (size_t) NC * (n_in / 32) * 32);
    const int lane = threadIdx.x & 31;
    const int warp = int(threadIdx.x >> 5);
    const int row = int(blockIdx.x) * 4 + warp;
    const int nb = n_in / 32;
    const int steps = (n_in + 511) / 512;
    const bool valid = row < n_out;
    const int r = valid ? row : n_out - 1;
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(w + (size_t) r * n_in) + 16 * lane;
    const int b = lane >> 1;
    const int h = lane & 1;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    if (steps == 1) {
        uint4 wq0;
        if (b < nb) {
#if defined(BASALT_HIP_GFX11)
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 pv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(wr));
            wq0 = make_uint4(pv[0], pv[1], pv[2], pv[3]);
#else
            wq0 = *reinterpret_cast<const uint4*>(wr);
#endif
        }
        pdl_launch_dependents();
        pdl_wait();
        constexpr int U = 4;
        for (int j0 = warp; j0 < NC * nb; j0 += 4 * U) {
            float gv[U], uv[U];
#pragma unroll
            for (int t = 0; t < U; ++t) {
                const int j = j0 + 4 * t;
                if (j < NC * nb) {
                    gv[t] = gate[j * 32 + lane];
                    uv[t] = up[j * 32 + lane];
                }
            }
#pragma unroll
            for (int t = 0; t < U; ++t) {
                const int j = j0 + 4 * t;
                if (j < NC * nb) {
                    const float gi = gv[t];
                    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), uv[t]);
                    float amax = fabsf(xi);
#pragma unroll
                    for (int mask = 16; mask; mask >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
                    }
                    const float d_raw = isfinite(amax / 127.0f) ? (amax / 127.0f) : 0.0f;
                    const float d = __half2float(__float2half(d_raw));
                    const float inv = d_raw > 0.0f ? (127.0f / amax) : 0.0f;
                    int q = __float2int_rn(xi * inv);
                    q = q < -127 ? -127 : (q > 127 ? 127 : q);
                    sh_qs[(size_t) j * 32 + lane] = (int8_t) (d_raw > 0.0f ? q : 0);
                    if (lane == 0) sh_d[j] = d;
                }
            }
        }
        __syncthreads();
        if (b < nb) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const size_t idx = (size_t) c * nb + b;
                const int4 u = *reinterpret_cast<const int4*>(sh_qs + idx * 32 + 16 * h);
                const int v = DP4A(int(wq0.x), u.x,
                              DP4A(int(wq0.y), u.y,
                              DP4A(int(wq0.z), u.z,
                              DP4A(int(wq0.w), u.w, 0))));
                acc[c] = fmaf(sh_d[idx], float(v), acc[c]);
            }
        }
    } else {
    constexpr int B = 8;
    for (int s0 = 0; s0 < steps; s0 += B) {
        uint4 wq[B];
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if (s0 + i < steps && (s0 + i) * 16 + b < nb) {
#if defined(BASALT_HIP_GFX11)
                using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
                const v4u32 pv = __builtin_nontemporal_load(
                    reinterpret_cast<const v4u32*>(wr + (size_t) (s0 + i) * 512));
                wq[i] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
#else
                wq[i] = *reinterpret_cast<const uint4*>(wr + (size_t) (s0 + i) * 512);
#endif
            }
        }
        if (s0 == 0) {
            pdl_launch_dependents();
            pdl_wait();
            constexpr int U = 4;
            for (int j0 = warp; j0 < NC * nb; j0 += 4 * U) {
                float gv[U], uv[U];
#pragma unroll
                for (int t = 0; t < U; ++t) {
                    const int j = j0 + 4 * t;
                    if (j < NC * nb) {
                        gv[t] = gate[j * 32 + lane];
                        uv[t] = up[j * 32 + lane];
                    }
                }
#pragma unroll
                for (int t = 0; t < U; ++t) {
                    const int j = j0 + 4 * t;
                    if (j < NC * nb) {
                        const float gi = gv[t];
                        const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), uv[t]);
                        float amax = fabsf(xi);
#pragma unroll
                        for (int mask = 16; mask; mask >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
                        }
                        const float d_raw = isfinite(amax / 127.0f) ? (amax / 127.0f) : 0.0f;
                        const float d = __half2float(__float2half(d_raw));
                        const float inv = d_raw > 0.0f ? (127.0f / amax) : 0.0f;
                        int q = __float2int_rn(xi * inv);
                        q = q < -127 ? -127 : (q > 127 ? 127 : q);
                        sh_qs[(size_t) j * 32 + lane] = (int8_t) (d_raw > 0.0f ? q : 0);
                        if (lane == 0) sh_d[j] = d;
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if (s0 + i >= steps) break;
            const int kb = (s0 + i) * 16 + b;
            const bool active = kb < nb;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (active) {
                    const size_t idx = (size_t) c * nb + kb;
                    const int4 u = *reinterpret_cast<const int4*>(sh_qs + idx * 32 + 16 * h);
                    const int v = DP4A(int(wq[i].x), u.x,
                                  DP4A(int(wq[i].y), u.y,
                                  DP4A(int(wq[i].z), u.z,
                                  DP4A(int(wq[i].w), u.w, 0))));
                    const float dx = sh_d[idx];
                    acc[c] = fmaf(dx, float(v), acc[c]);
                }
            }
        }
    }
    }

    const float sc = valid ? __ldg(scales + row) : 0.0f;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float a = acc[c];
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 1));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 2));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 4));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 16));
        if (lane == 0 && valid) {
            const float gt = __fdividef(1.0f, 1.0f + __expf(-g[c]));
            out[(size_t) c * n_out + row] = (a * sc) * gt;
        }
    }
}

bool hip_i8row_swiglu_down_scale_ok(const NativeSharedWeights& nw, int n_ff, int n_tok) {
    if (nw.down_type != kNativeI8Row || n_tok < 1 || n_tok > 8 || n_ff <= 0 || n_ff % 32 != 0 || n_ff > 8192)
        return false;
    if (((uintptr_t) nw.down_data & 15u) != 0) return false;
    return (size_t) n_tok * ((size_t) n_ff / 32) * sizeof(HipShQ81Block) <= 48 * 1024;
}

__device__ float g_hip_shexp_h[8192];

template<int NC>
__global__ void __launch_bounds__(128) hip_swiglu_q8_kernel(
        const float* __restrict__ gate, const float* __restrict__ up,
        int n_in) {
    const int lane = threadIdx.x & 31;
    const int warp = int(threadIdx.x >> 5);
    const int j = int(blockIdx.x) * 4 + warp;
    const int nb = n_in / 32;
    const int total = NC * nb;
    pdl_launch_dependents();
    pdl_wait();
    if (j >= total) return;
    int8_t* const g_qs = reinterpret_cast<int8_t*>(g_hip_shexp_h);
    float* const g_d = reinterpret_cast<float*>(g_qs + (size_t) total * 32);
    const float gi = gate[(size_t) j * 32 + lane];
    const float ui = up[(size_t) j * 32 + lane];
    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), ui);
    float amax = fabsf(xi);
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float d_raw = isfinite(amax / 127.0f) ? (amax / 127.0f) : 0.0f;
    const float d = __half2float(__float2half(d_raw));
    const float inv = d_raw > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(xi * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    g_qs[(size_t) j * 32 + lane] = (int8_t) (d_raw > 0.0f ? q : 0);
    if (lane == 0) g_d[j] = d;
}

template<int NC>
__global__ void __launch_bounds__(128) hip_i8row_down_q8_scale_kernel(
        const int8_t* __restrict__ w, const float* __restrict__ scales,
        const float* __restrict__ g, float* __restrict__ out,
        int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int warp = int(threadIdx.x >> 5);
    const int row = int(blockIdx.x) * 4 + warp;
    const int nb = n_in / 32;
    const int steps = (n_in + 511) / 512;
    const bool valid = row < n_out;
    const int r = valid ? row : n_out - 1;
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(w + (size_t) r * n_in) + 16 * lane;
    const int b = lane >> 1;
    const int h = lane & 1;

    const int8_t* const g_qs = reinterpret_cast<const int8_t*>(g_hip_shexp_h);
    const float* const g_d = reinterpret_cast<const float*>(g_qs + (size_t) NC * nb * 32);

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    if (steps == 1) {
        uint4 wq0;
        if (b < nb) {
#if defined(BASALT_HIP_GFX11)
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 pv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(wr));
            wq0 = make_uint4(pv[0], pv[1], pv[2], pv[3]);
#else
            wq0 = *reinterpret_cast<const uint4*>(wr);
#endif
        }
        pdl_wait();
        if (b < nb) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const size_t idx = (size_t) c * nb + b;
                const int4 u = *reinterpret_cast<const int4*>(g_qs + idx * 32 + 16 * h);
                const int v = DP4A(int(wq0.x), u.x,
                              DP4A(int(wq0.y), u.y,
                              DP4A(int(wq0.z), u.z,
                              DP4A(int(wq0.w), u.w, 0))));
                acc[c] = fmaf(g_d[idx], float(v), acc[c]);
            }
        }
    } else {
        constexpr int B = 8;
        for (int s0 = 0; s0 < steps; s0 += B) {
            uint4 wq[B];
#pragma unroll
            for (int i = 0; i < B; ++i) {
                if (s0 + i < steps && (s0 + i) * 16 + b < nb) {
#if defined(BASALT_HIP_GFX11)
                    using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
                    const v4u32 pv = __builtin_nontemporal_load(
                        reinterpret_cast<const v4u32*>(wr + (size_t) (s0 + i) * 512));
                    wq[i] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
#else
                    wq[i] = *reinterpret_cast<const uint4*>(wr + (size_t) (s0 + i) * 512);
#endif
                }
            }
            if (s0 == 0) pdl_wait();
#pragma unroll
            for (int i = 0; i < B; ++i) {
                if (s0 + i >= steps) break;
                const int kb = (s0 + i) * 16 + b;
                const bool active = kb < nb;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (active) {
                        const size_t idx = (size_t) c * nb + kb;
                        const int4 u = *reinterpret_cast<const int4*>(g_qs + idx * 32 + 16 * h);
                        const int v = DP4A(int(wq[i].x), u.x,
                                      DP4A(int(wq[i].y), u.y,
                                      DP4A(int(wq[i].z), u.z,
                                      DP4A(int(wq[i].w), u.w, 0))));
                        acc[c] = fmaf(g_d[idx], float(v), acc[c]);
                    }
                }
            }
        }
    }

    const float sc = valid ? __ldg(scales + row) : 0.0f;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float a = acc[c];
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 1));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 2));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 4));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 16));
        if (lane == 0 && valid) {
            const float gt = __fdividef(1.0f, 1.0f + __expf(-g[c]));
            out[(size_t) c * n_out + row] = (a * sc) * gt;
        }
    }
}

void launch_hip_i8row_swiglu_down_scale(const NativeSharedWeights& nw, const float* gate, const float* up,
                                        const float* g, float* out, int n_ff, int n_embd, int n_tok, cudaStream_t cs) {
    const auto* w = static_cast<const int8_t*>(nw.down_data);
    const auto* scales = reinterpret_cast<const float*>(w + (size_t) n_embd * n_ff);
    const dim3 grid(unsigned((n_embd + 3) / 4));
    const size_t smem = (size_t) n_tok * ((size_t) n_ff / 32) * sizeof(HipShQ81Block);
    if (n_tok >= 2 && n_tok <= 8 && smem <= sizeof(g_hip_shexp_h)) {
        const dim3 qgrid(unsigned((n_tok * (n_ff / 32) + 3) / 4));
        switch (n_tok) {
        case 2:
            launch_pdl(hip_swiglu_q8_kernel<2>, qgrid, dim3(128), 0, cs, gate, up, n_ff);
            launch_pdl(hip_i8row_down_q8_scale_kernel<2>, grid, dim3(128), 0, cs, w, scales, g, out, n_ff, n_embd);
            return;
        case 3:
            launch_pdl(hip_swiglu_q8_kernel<3>, qgrid, dim3(128), 0, cs, gate, up, n_ff);
            launch_pdl(hip_i8row_down_q8_scale_kernel<3>, grid, dim3(128), 0, cs, w, scales, g, out, n_ff, n_embd);
            return;
        case 4:
            launch_pdl(hip_swiglu_q8_kernel<4>, qgrid, dim3(128), 0, cs, gate, up, n_ff);
            launch_pdl(hip_i8row_down_q8_scale_kernel<4>, grid, dim3(128), 0, cs, w, scales, g, out, n_ff, n_embd);
            return;
        case 5:
            launch_pdl(hip_swiglu_q8_kernel<5>, qgrid, dim3(128), 0, cs, gate, up, n_ff);
            launch_pdl(hip_i8row_down_q8_scale_kernel<5>, grid, dim3(128), 0, cs, w, scales, g, out, n_ff, n_embd);
            return;
        case 6:
            launch_pdl(hip_swiglu_q8_kernel<6>, qgrid, dim3(128), 0, cs, gate, up, n_ff);
            launch_pdl(hip_i8row_down_q8_scale_kernel<6>, grid, dim3(128), 0, cs, w, scales, g, out, n_ff, n_embd);
            return;
        case 7:
            launch_pdl(hip_swiglu_q8_kernel<7>, qgrid, dim3(128), 0, cs, gate, up, n_ff);
            launch_pdl(hip_i8row_down_q8_scale_kernel<7>, grid, dim3(128), 0, cs, w, scales, g, out, n_ff, n_embd);
            return;
        case 8:
            launch_pdl(hip_swiglu_q8_kernel<8>, qgrid, dim3(128), 0, cs, gate, up, n_ff);
            launch_pdl(hip_i8row_down_q8_scale_kernel<8>, grid, dim3(128), 0, cs, w, scales, g, out, n_ff, n_embd);
            return;
        default: break;
        }
    }
    switch (n_tok) {
    case 1: launch_pdl(hip_i8row_swiglu_down_scale_kernel<1>, grid, dim3(128), smem, cs, w, scales, gate, up, g, out, n_ff, n_embd); break;
    case 2: launch_pdl(hip_i8row_swiglu_down_scale_kernel<2>, grid, dim3(128), smem, cs, w, scales, gate, up, g, out, n_ff, n_embd); break;
    case 3: launch_pdl(hip_i8row_swiglu_down_scale_kernel<3>, grid, dim3(128), smem, cs, w, scales, gate, up, g, out, n_ff, n_embd); break;
    case 4: launch_pdl(hip_i8row_swiglu_down_scale_kernel<4>, grid, dim3(128), smem, cs, w, scales, gate, up, g, out, n_ff, n_embd); break;
    case 5: launch_pdl(hip_i8row_swiglu_down_scale_kernel<5>, grid, dim3(128), smem, cs, w, scales, gate, up, g, out, n_ff, n_embd); break;
    case 6: launch_pdl(hip_i8row_swiglu_down_scale_kernel<6>, grid, dim3(128), smem, cs, w, scales, gate, up, g, out, n_ff, n_embd); break;
    case 7: launch_pdl(hip_i8row_swiglu_down_scale_kernel<7>, grid, dim3(128), smem, cs, w, scales, gate, up, g, out, n_ff, n_embd); break;
    default: launch_pdl(hip_i8row_swiglu_down_scale_kernel<8>, grid, dim3(128), smem, cs, w, scales, gate, up, g, out, n_ff, n_embd); break;
    }
}

__device__ unsigned g_hip_shexp_done = 0u;
__device__ unsigned g_hip_shexp_exit = 0u;

static bool hip_shexp_is_gfx11() {
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (cached[dev] == 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            cached[dev] = (prop.major == 11) ? 1 : -1;
        } else {
            cached[dev] = -1;
        }
    }
    return cached[dev] == 1;
}

__device__ __forceinline__ uint4 hip_shexp_load16(const uint8_t* p) {
#if defined(BASALT_HIP_GFX11)
    using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
    const v4u32 pv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(p));
    return make_uint4(pv[0], pv[1], pv[2], pv[3]);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

// Persistent single-launch T == 1 shared expert (gate + up + SwiGLU + q8_1 + down + sigmoid_scale) for gfx11.
// Requires gridDim.x <= max_resident_blocks (checked on host before launch).
__global__ void __launch_bounds__(128) hip_i8row_shexp_t1_kernel(
        const HipShQ81Block* __restrict__ x_q8,
        const int8_t* __restrict__ w_gate, const float* __restrict__ s_gate,
        const int8_t* __restrict__ w_up, const float* __restrict__ s_up,
        const int8_t* __restrict__ w_down, const float* __restrict__ s_down,
        float* __restrict__ gate_out, float* __restrict__ up_out,
        const float* __restrict__ g, float* __restrict__ out,
        int n_embd, int n_ff) {
    extern __shared__ HipShQ81Block sh_xs[];
    const int lane = threadIdx.x & 31;
    const int warp = int(threadIdx.x >> 5);
    const int b = lane >> 1;
    const int h = lane & 1;

    // Phase 0: gate + up projections + SwiGLU into g_hip_shexp_h[0..n_ff-1]
    {
        const int nb = n_embd / 32;
        const int steps = (n_embd + 511) / 512;
        const int tiles = (n_ff + 3) / 4;
        if (n_embd == 2048) {
            int4 ux[4];
            float dx[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const HipShQ81Block* xb = x_q8 + (s * 16 + b);
                ux[s] = *(reinterpret_cast<const int4*>(xb->qs) + h);
                dx[s] = __low2float(xb->ds);
            }
            for (int tile = (int) blockIdx.x; tile < tiles; tile += (int) gridDim.x) {
                const int row = tile * 4 + warp;
                const bool valid = row < n_ff;
                const int r = valid ? row : n_ff - 1;
                const uint8_t* wr_g = reinterpret_cast<const uint8_t*>(w_gate + (size_t) r * 2048) + 16 * lane;
                const uint8_t* wr_u = reinterpret_cast<const uint8_t*>(w_up + (size_t) r * 2048) + 16 * lane;
                uint4 wg[4], wu[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    wg[s] = hip_shexp_load16(wr_g + (size_t) s * 512);
                    wu[s] = hip_shexp_load16(wr_u + (size_t) s * 512);
                }
                float ag = 0.0f;
                float au = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int vg = DP4A(int(wg[s].x), ux[s].x, DP4A(int(wg[s].y), ux[s].y, DP4A(int(wg[s].z), ux[s].z, DP4A(int(wg[s].w), ux[s].w, 0))));
                    const int vu = DP4A(int(wu[s].x), ux[s].x, DP4A(int(wu[s].y), ux[s].y, DP4A(int(wu[s].z), ux[s].z, DP4A(int(wu[s].w), ux[s].w, 0))));
                    ag = fmaf(dx[s], float(vg), ag);
                    au = fmaf(dx[s], float(vu), au);
                }
                ag = __fadd_rn(ag, __shfl_down_sync(0xffffffffu, ag, 1));
                ag = __fadd_rn(ag, __shfl_down_sync(0xffffffffu, ag, 2));
                ag = __fadd_rn(ag, __shfl_down_sync(0xffffffffu, ag, 4));
                ag = __fadd_rn(ag, __shfl_down_sync(0xffffffffu, ag, 8));
                ag = __fadd_rn(ag, __shfl_down_sync(0xffffffffu, ag, 16));
                au = __fadd_rn(au, __shfl_down_sync(0xffffffffu, au, 1));
                au = __fadd_rn(au, __shfl_down_sync(0xffffffffu, au, 2));
                au = __fadd_rn(au, __shfl_down_sync(0xffffffffu, au, 4));
                au = __fadd_rn(au, __shfl_down_sync(0xffffffffu, au, 8));
                au = __fadd_rn(au, __shfl_down_sync(0xffffffffu, au, 16));
                if (lane == 0 && valid) {
                    const float gv = ag * __ldg(s_gate + row);
                    const float uv = au * __ldg(s_up + row);
                    gate_out[row] = gv;
                    up_out[row] = uv;
                    g_hip_shexp_h[row] = __fmul_rn(__fdividef(gv, __fadd_rn(1.0f, __expf(-gv))), uv);
                }
            }
        } else {
            for (int tile = (int) blockIdx.x; tile < tiles; tile += (int) gridDim.x) {
                const int row = tile * 4 + warp;
                const bool valid = row < n_ff;
                const int r = valid ? row : n_ff - 1;
                const uint8_t* wr_g = reinterpret_cast<const uint8_t*>(w_gate + (size_t) r * n_embd) + 16 * lane;
                const uint8_t* wr_u = reinterpret_cast<const uint8_t*>(w_up + (size_t) r * n_embd) + 16 * lane;
                float ag = 0.0f;
                float au = 0.0f;
                for (int s = 0; s < steps; ++s) {
                    const int kb = s * 16 + b;
                    if (kb < nb) {
                        const uint4 wg = hip_shexp_load16(wr_g + (size_t) s * 512);
                        const uint4 wu = hip_shexp_load16(wr_u + (size_t) s * 512);
                        const HipShQ81Block* xb = x_q8 + kb;
                        const int* u = reinterpret_cast<const int*>(xb->qs) + 4 * h;
                        const int vg = DP4A(int(wg.x), u[0], DP4A(int(wg.y), u[1], DP4A(int(wg.z), u[2], DP4A(int(wg.w), u[3], 0))));
                        const int vu = DP4A(int(wu.x), u[0], DP4A(int(wu.y), u[1], DP4A(int(wu.z), u[2], DP4A(int(wu.w), u[3], 0))));
                        const float dx = __low2float(xb->ds);
                        ag = fmaf(dx, float(vg), ag);
                        au = fmaf(dx, float(vu), au);
                    }
                }
                ag = __fadd_rn(ag, __shfl_down_sync(0xffffffffu, ag, 1));
                ag = __fadd_rn(ag, __shfl_down_sync(0xffffffffu, ag, 2));
                ag = __fadd_rn(ag, __shfl_down_sync(0xffffffffu, ag, 4));
                ag = __fadd_rn(ag, __shfl_down_sync(0xffffffffu, ag, 8));
                ag = __fadd_rn(ag, __shfl_down_sync(0xffffffffu, ag, 16));
                au = __fadd_rn(au, __shfl_down_sync(0xffffffffu, au, 1));
                au = __fadd_rn(au, __shfl_down_sync(0xffffffffu, au, 2));
                au = __fadd_rn(au, __shfl_down_sync(0xffffffffu, au, 4));
                au = __fadd_rn(au, __shfl_down_sync(0xffffffffu, au, 8));
                au = __fadd_rn(au, __shfl_down_sync(0xffffffffu, au, 16));
                if (lane == 0 && valid) {
                    const float gv = ag * __ldg(s_gate + row);
                    const float uv = au * __ldg(s_up + row);
                    gate_out[row] = gv;
                    up_out[row] = uv;
                    g_hip_shexp_h[row] = __fmul_rn(__fdividef(gv, __fadd_rn(1.0f, __expf(-gv))), uv);
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_add(&g_hip_shexp_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(&g_hip_shexp_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < gridDim.x) {
        }
    }
    __syncthreads();

    // Phase 1: quantize g_hip_shexp_h[0..n_ff-1] into LDS sh_xs[] and compute down + sigmoid_scale
    const int nb_ff = n_ff / 32;
    const volatile float* vh = g_hip_shexp_h;
    for (int j = warp; j < nb_ff; j += 4) {
        const float xi = vh[j * 32 + lane];
        float amax = fabsf(xi);
        float sum = xi;
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            sum += __shfl_xor_sync(0xffffffffu, sum, mask);
        }
        const float d = isfinite(amax / 127.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(xi * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        sh_xs[j].qs[lane] = (int8_t) (d > 0.0f ? q : 0);
        if (lane == 0) {
            const float sv = isfinite(sum) ? sum : 0.0f;
            sh_xs[j].ds = __halves2half2(__float2half(d), __float2half(sv));
        }
    }
    __syncthreads();

    const float gt = __fdividef(1.0f, 1.0f + __expf(-g[0]));
    const int steps_d = (n_ff + 511) / 512;
    const int tiles_d = (n_embd + 3) / 4;
    if (n_ff == 512) {
        const HipShQ81Block* xb = sh_xs + b;
        const int4 u_d = *(reinterpret_cast<const int4*>(xb->qs) + h);
        const float dx_d = __low2float(xb->ds);
        if ((int) blockIdx.x < tiles_d) {
            int tile = (int) blockIdx.x;
            int row = tile * 4 + warp;
            bool valid = row < n_embd;
            int r = valid ? row : n_embd - 1;
            uint4 wq = hip_shexp_load16(reinterpret_cast<const uint8_t*>(w_down + (size_t) r * 512) + 16 * lane);
            for (; tile < tiles_d; tile += (int) gridDim.x) {
                row = tile * 4 + warp;
                valid = row < n_embd;
                const int v = DP4A(int(wq.x), u_d.x, DP4A(int(wq.y), u_d.y, DP4A(int(wq.z), u_d.z, DP4A(int(wq.w), u_d.w, 0))));
                const int next_tile = tile + (int) gridDim.x;
                if (next_tile < tiles_d) {
                    const int nrow = next_tile * 4 + warp;
                    const int nr = nrow < n_embd ? nrow : n_embd - 1;
                    wq = hip_shexp_load16(reinterpret_cast<const uint8_t*>(w_down + (size_t) nr * 512) + 16 * lane);
                }
                float a = dx_d * float(v);
                a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 1));
                a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 2));
                a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 4));
                a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 8));
                a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 16));
                if (lane == 0 && valid) {
                    out[row] = (a * __ldg(s_down + row)) * gt;
                }
            }
        }
    } else {
        for (int tile = (int) blockIdx.x; tile < tiles_d; tile += (int) gridDim.x) {
            const int row = tile * 4 + warp;
            const bool valid = row < n_embd;
            const int r = valid ? row : n_embd - 1;
            const uint8_t* wr = reinterpret_cast<const uint8_t*>(w_down + (size_t) r * n_ff) + 16 * lane;
            float a = 0.0f;
            for (int s = 0; s < steps_d; ++s) {
                const int kb = s * 16 + b;
                if (kb < nb_ff) {
                    const uint4 wq = hip_shexp_load16(wr + (size_t) s * 512);
                    const HipShQ81Block* xb = sh_xs + kb;
                    const int* u = reinterpret_cast<const int*>(xb->qs) + 4 * h;
                    const int v = DP4A(int(wq.x), u[0], DP4A(int(wq.y), u[1], DP4A(int(wq.z), u[2], DP4A(int(wq.w), u[3], 0))));
                    const float dx = __low2float(xb->ds);
                    a = fmaf(dx, float(v), a);
                }
            }
            a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 1));
            a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 2));
            a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 4));
            a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 8));
            a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 16));
            if (lane == 0 && valid) {
                out[row] = (a * __ldg(s_down + row)) * gt;
            }
        }
    }

    if (threadIdx.x == 0) {
        if (__hip_atomic_fetch_add(&g_hip_shexp_exit, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1u) {
            __hip_atomic_store(&g_hip_shexp_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_hip_shexp_exit, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

bool try_launch_hip_i8row_shexp_t1(const NativeSharedWeights& nw, const void* x_q8_1, float* gate, float* up,
                                   const float* g, float* out, int n_embd, int n_ff, cudaStream_t cs) {
    if (nw.gate_type != kNativeI8Row || nw.up_type != kNativeI8Row || nw.down_type != kNativeI8Row) return false;
    if (n_embd <= 0 || n_embd % 32 != 0 || n_ff <= 0 || n_ff % 32 != 0 || n_ff > 8192) return false;
    if ((((uintptr_t) nw.gate_data | (uintptr_t) nw.up_data | (uintptr_t) nw.down_data) & 15u) != 0) return false;
    if (!hip_shexp_is_gfx11()) return false;
    const size_t smem = ((size_t) n_ff / 32) * sizeof(HipShQ81Block);
    if (smem > 48 * 1024) return false;
    static int fused_grid[64] = {};
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (fused_grid[dev] == 0) {
        cudaDeviceProp prop{};
        int max_active = 0;
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_active, hip_i8row_shexp_t1_kernel, 128, smem) == cudaSuccess &&
            max_active >= 1) {
            const int cap = max_active > 4 ? 4 : max_active;
            fused_grid[dev] = prop.multiProcessorCount * cap;
        } else {
            fused_grid[dev] = -1;
        }
    }
    if (fused_grid[dev] < 1) return false;
    const int max_tiles = (n_embd + 3) / 4;
    const unsigned grid_x = (unsigned) (fused_grid[dev] < max_tiles ? fused_grid[dev] : max_tiles);
    const auto* wg = static_cast<const int8_t*>(nw.gate_data);
    const auto* sg = reinterpret_cast<const float*>(wg + (size_t) n_ff * n_embd);
    const auto* wu = static_cast<const int8_t*>(nw.up_data);
    const auto* su = reinterpret_cast<const float*>(wu + (size_t) n_ff * n_embd);
    const auto* wd = static_cast<const int8_t*>(nw.down_data);
    const auto* sd = reinterpret_cast<const float*>(wd + (size_t) n_embd * n_ff);
    hip_i8row_shexp_t1_kernel<<<dim3(grid_x), dim3(128), smem, cs>>>(
        static_cast<const HipShQ81Block*>(x_q8_1), wg, sg, wu, su, wd, sd, gate, up, g, out, n_embd, n_ff);
    return true;
}
#endif

constexpr bool fused_swiglu_q81_enabled() { return true; }
// rows a shared_expert_multi call runs at once (the products' column cap); a chunk's down input takes its own rows of
// x's q8_1 (n_ff <= n_embd)
constexpr int kSharedMultiRows = 320;
// silu(gate) * up into the down projection: one launch where the down rows are int8 (each block quantizes the input
// itself, the same bits), else the q8_1 kernel and the projection
void swiglu_down(const NativeSharedWeights& nw, const float* gate, const float* up, float* out, int64_t n_ff,
                 int64_t n_embd, int n_tok, void* stream) {
    if (nw.down_type == kNativeI8Row && native_i8row_swiglu_down_supported((int) n_ff, n_tok, nw.down_data)) {
        native_i8row_swiglu_down(gate, up, nw.down_data, out, (int) n_ff, (int) n_embd, n_tok, stream);
        return;
    }
    native_swiglu_quantize_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
    native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
}
}  // namespace

void shared_expert_multi(int n_tok, const float* x, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, void* g_ready) {
    if (n_tok > kSharedMultiRows) {   // a wider window by calls of kSharedMultiRows rows: every row's arithmetic is its own
        for (int t0 = 0; t0 < n_tok; t0 += kSharedMultiRows) {
            NativeSharedWeights c = nw;
            c.q8_1 = static_cast<uint8_t*>(nw.q8_1) + (size_t) t0 * (size_t) (n_embd / 32) * 36;
            shared_expert_multi(std::min(kSharedMultiRows, n_tok - t0), x + (size_t) t0 * n_embd, c, gate_inp_bf16,
                                gate + (size_t) t0 * n_ff, up + (size_t) t0 * n_ff, g + t0, out + (size_t) t0 * n_embd, n_embd,
                                n_ff, stream, g_ready);
        }
        return;
    }
    if (n_tok < 1 || n_ff > n_embd || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream)
        throw std::invalid_argument("shared_expert_multi: needs tokens, native weights, scratch and a stream");
    cudaStream_t cs = (cudaStream_t) stream;
    if (n_tok == 1 && native_shexp_q6k_ok(nw.gate_type, nw.up_type, nw.down_type, (int) n_embd, (int) n_ff)) {
        if (gate_inp_bf16 == nullptr) throw std::invalid_argument("shared_expert_multi: the fused one-token path dots its gate");
        native_shexp_q6k(x, nw.q8_1, nw.gate_data, nw.up_data, nw.down_data, gate_inp_bf16, gate, up, g, out, (int) n_embd,
                         (int) n_ff, stream);
        return;
    }
    if (!nw.x_q8_ready) native_quantize_q8_1(x, nw.q8_1, (int) n_embd, n_tok, stream);
    const void* x_q8_1 = nw.q8_1;
#if defined(BASALT_BACKEND_HIP)
    if (n_tok == 1 && gate_inp_bf16 == nullptr && g_ready == nullptr &&
        try_launch_hip_i8row_shexp_t1(nw, x_q8_1, gate, up, g, out, (int) n_embd, (int) n_ff, cs)) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
        return;
    }
#endif
    if (nw.gate_type == kNativeI8Row && nw.up_type == kNativeI8Row) {   // gate and up in one launch
        const I8RowMat m[2] = {{nw.gate_data, gate, (int) n_ff}, {nw.up_data, up, (int) n_ff}};
        native_i8row_mmvq_multi(m, 2, x_q8_1, (int) n_embd, n_tok, stream);
    } else {
        native_mmvq(nw.gate_type, nw.gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, n_tok, stream);
        native_mmvq(nw.up_type, nw.up_data, x_q8_1, up, (int) n_embd, (int) n_ff, n_tok, stream);
    }
#if defined(BASALT_BACKEND_HIP)
    if (gate_inp_bf16 == nullptr && g_ready == nullptr && hip_i8row_swiglu_down_scale_ok(nw, (int) n_ff, n_tok)) {
        launch_hip_i8row_swiglu_down_scale(nw, gate, up, g, out, (int) n_ff, (int) n_embd, n_tok, cs);
    } else
#endif
    {
        swiglu_down(nw, gate, up, out, n_ff, n_embd, n_tok, stream);
        if (gate_inp_bf16 == nullptr && g_ready != nullptr) cudaStreamWaitEvent(cs, (cudaEvent_t) g_ready, 0);
        if (n_tok > 1) {   // one gemv for all rows (outputs identical), fused sigmoid+scale
            if (gate_inp_bf16 != nullptr) bf16_gemv_fp32_mmvf_multi(x, n_embd, gate_inp_bf16, g, 1, n_embd, 1, n_tok, stream);
            launch_pdl(sigmoid_scale_rows_kernel, dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok),
                       dim3(THREADS), 0, cs, out, g, (int) n_embd);
        } else {
            if (gate_inp_bf16 != nullptr) bf16_gemv_fp32_mmvf(x, gate_inp_bf16, g, n_embd, 1, stream);
            sigmoid_scale_rows_kernel<<<dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), 1u), THREADS, 0, cs>>>(
                out, g, (int) n_embd);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
}

void shared_expert_multi_rows(int n_tok, const NativeSharedWeights& nw, float* gate, float* up, float* out,
                              int64_t n_embd, int64_t n_ff, void* stream, void* stream2, void* join) {
    if (n_tok > kSharedMultiRows) {   // by calls of kSharedMultiRows rows, each chunk's rows of nw.q8_1 its own
        for (int t0 = 0; t0 < n_tok; t0 += kSharedMultiRows) {
            NativeSharedWeights c = nw;
            c.q8_1 = static_cast<uint8_t*>(nw.q8_1) + (size_t) t0 * (size_t) (n_embd / 32) * 36;
            shared_expert_multi_rows(std::min(kSharedMultiRows, n_tok - t0), c, gate + (size_t) t0 * n_ff,
                                     up + (size_t) t0 * n_ff, out + (size_t) t0 * n_embd, n_embd, n_ff, stream, stream2, join);
        }
        return;
    }
    if (n_tok < 1 || n_ff > n_embd || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream ||
        (stream2 != nullptr && join == nullptr))
        throw std::invalid_argument("shared_expert_multi_rows: needs tokens, native weights, rows and a stream");
    cudaStream_t cs = (cudaStream_t) stream;
    if (nw.gate_type == kNativeI8Row && nw.up_type == kNativeI8Row) {   // gate and up in one launch
        const I8RowMat m[2] = {{nw.gate_data, gate, (int) n_ff}, {nw.up_data, up, (int) n_ff}};
        native_i8row_mmvq_multi(m, 2, nw.q8_1, (int) n_embd, n_tok, stream);
    } else {
    native_mmvq(nw.gate_type, nw.gate_data, nw.q8_1, gate, (int) n_embd, (int) n_ff, n_tok, stream);
    if (stream2 != nullptr) {
        native_mmvq(nw.up_type, nw.up_data, nw.q8_1, up, (int) n_embd, (int) n_ff, n_tok, stream2);
        cudaEventRecord((cudaEvent_t) join, (cudaStream_t) stream2);
        cudaStreamWaitEvent(cs, (cudaEvent_t) join, 0);
    } else {
        native_mmvq(nw.up_type, nw.up_data, nw.q8_1, up, (int) n_embd, (int) n_ff, n_tok, stream);
    }
    }
    swiglu_down(nw, gate, up, out, n_ff, n_embd, n_tok, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi_rows: ") + cudaGetErrorString(e));
}

uint64_t shared_expert_scratch_bytes(int64_t n_ff) {
    // gate (n_ff f32) | up (n_ff f32) | q8_0 (n_ff/32*34) | q8k (n_ff/256*292) | g (1 f32), 16-byte aligned
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    return a * 2 + q0 + qk + 32;
}

void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32,
                   const NativeSharedWeights* native) {
    if (n_embd <= 0 || n_ff <= 0) return;
    const bool native_gate = native && native->gate_data && native_mmvq_supported(native->gate_type);
    const bool native_up = native && native->up_data && native_mmvq_supported(native->up_type);
    const bool native_down = native && native->down_data && native_mmvq_supported(native->down_type);
    const bool native_projection = native_gate || native_up || native_down;
    if (!x_f32) throw std::invalid_argument("shared_expert requires the unrounded x_f32");
    if (native_projection) {
        if (!native->q8_1 || !stream || n_embd > INT_MAX || n_ff > INT_MAX)
            throw std::invalid_argument("shared_expert native projections require scratch, stream and int32 dimensions");
        // Validate every active shape before any kernel is enqueued.
        if (native_gate) native_mmvq_weight_bytes(native->gate_type, (int) n_embd, (int) n_ff);
        if (native_up) native_mmvq_weight_bytes(native->up_type, (int) n_embd, (int) n_ff);
        if (native_down) native_mmvq_weight_bytes(native->down_type, (int) n_ff, (int) n_embd);
    }
    if (scratch == nullptr) {
        basalt::log::error("basalt", "shared_expert: scratch is null; the caller owns it "
                             "(see shared_expert_scratch_bytes)");
        std::exit(1);
    }
    // CARVED FROM THE CALLER'S SCRATCH: allocation is illegal during stream capture and the token path
    // makes none.
    uint8_t* p = (uint8_t*) scratch;
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    float* gate = (float*) p;
    float* up = (float*) (p + a);
    uint8_t* h_q8_0 = (uint8_t*) (p + a * 2);
    uint8_t* h_q8k = (uint8_t*) (p + a * 2 + q0);
    float* g = (float*) (p + a * 2 + q0 + qk);

    // WHICH ACTIVATION THIS PROJECTION WANTS, READ FROM ITS OWN FORM.  See `SForm::act_kind`: the three
    // families cannot be told apart by the other fields, so the kind is carried rather than derived.
    auto gemv = [&](const SForm& f, const uint8_t* codes, const float* scales, const float* off,
                    const uint8_t* act80, const uint8_t* actq8k, float* y, int64_t nin, int64_t nout) {
        if (f.code_bits == 2) {
            s2_gemv_q8(act80, codes, scales, y, nin, nout, tpr, stream);
        } else if (f.act_kind == 1) {
            s_gemv_q8k_split(actq8k, codes, scales, off, y, nin, nout, f, stream);
        } else {
            s_gemv_q8_0_split(act80, codes, scales, off, y, nin, nout, f, stream);
        }
    };

    const unsigned g_ff = (unsigned) ((n_ff + THREADS - 1) / THREADS);
    const unsigned g_embd = (unsigned) ((n_embd + THREADS - 1) / THREADS);

    // gate and up projections, then silu(gate) * up in place in `gate`
    if (native_gate || native_up)
        native_quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, stream);
    if (native_gate)
        native_mmvq(native->gate_type, native->gate_data, native->q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
    else
        gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
    if (native_up)
        native_mmvq(native->up_type, native->up_data, native->q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
    else
        gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
    if (native_projection && native_down && fused_swiglu_q81_enabled()) {
        swiglu_down(*native, gate, up, out, n_ff, n_embd, 1, stream);
    } else {
        if (native_projection)
            native_swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);
        else
            swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);

        // down: (n_ff) -> (n_embd), and THE INTERMEDIATE IS QUANTIZED TO THE DOWN WEIGHT'S OWN CONTRACT - which is
        // what `ggml_mul_mat` does for every matmul in the model.
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
            native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                basalt::log::error("basalt", "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else if (down_form.code_bits == 2) {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        }
    }

    // the per-token scalar gate, then the multiply.  Note the gate is computed from `x`, the ORIGINAL hidden
    // state, not from anything the expert produced.  The dot is the FP32-activation BF16 MMVF.
    bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, g, n_embd, 1, stream);
    sigmoid_scale_rows_kernel<<<dim3(g_embd, 1u), THREADS, 0, (cudaStream_t) stream>>>(out, g, (int) n_embd);

    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            basalt::log::error("basalt", "shared_expert: %s", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd,
                 int64_t k, void* stream) {
    if (n_embd <= 0 || k <= 0) return;
    // k > 64 is refused rather than truncated: silently summing the first 64 of a longer list would be a
    // wrong answer that looks like a right one, and no geometry in this artifact comes close to it.
    if (k > 64) {
        basalt::log::error("basalt", "moe_combine: k = %lld exceeds 64", (long long) k);
        std::exit(1);
    }
    const unsigned grid = (unsigned) ((n_embd + THREADS - 1) / THREADS);
    moe_combine_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(parts, weights, shared, y, (int) n_embd,
                                                                   (int) k, shared != nullptr);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            basalt::log::error("basalt", "moe_combine: %s", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

}  // namespace basalt::kernels
