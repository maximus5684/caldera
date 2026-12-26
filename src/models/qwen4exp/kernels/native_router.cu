// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/kernels/pdl.hpp"
#include "resident_plan.cuh"
#include "basalt/gpu/runtime.hpp"
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <stdexcept>

namespace basalt::kernels {
namespace {
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
// a float's bits as an unsigned key in the floats' order
__device__ __forceinline__ uint32_t ordered_bits(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}
// the float of ordered_bits' key
__device__ __forceinline__ float ordered_float(uint32_t k) { return __uint_as_float((k & 0x80000000u) != 0 ? k ^ 0x80000000u : ~k); }
// REG = experts / 32 (16: 512 experts, 8: 256), KT = experts picked
// one token's selection by one warp (`lane` its lane)
template <int REG, int KT, bool NORM, typename LogitPtr = const float* __restrict__>
__device__ __forceinline__ int route_row(LogitPtr logits, int32_t* __restrict__ ids,
                                         float* __restrict__ weights, int lane) {
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    // the warp's largest logit as one integer reduction over the ordered bits (a lane's maximum is never a NaN; +0 and -0
    // subtract alike below)
    maximum = ordered_float(__reduce_max_sync(0xffffffffu, ordered_bits(maximum)));
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
    // the lane's experts sorted once, largest probability first and the lower expert first on a tie: a key holds the
    // value's ordered bits over the expert's complement, so the picks below only pop the winning lane's head
    unsigned long long key[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
        key[i] = (unsigned long long) ordered_bits(values[i]) << 32 | (uint32_t) ~(lane + i * 32);
    }
#pragma unroll
    for (int k = 2; k <= REG; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int i = 0; i < REG; ++i) {
                const int l = i ^ j;
                if (l > i) {
                    const unsigned long long a = key[i], b = key[l];
                    const bool swap = (i & k) == 0 ? a < b : a > b;
                    key[i] = swap ? b : a;
                    key[l] = swap ? a : b;
                }
            }
        }
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;   // lane < KT: the expert of rank `lane`
    for (int rank = 0; rank < KT; ++rank) {
        // the warp's largest value, the lowest expert on a tie: two integer reductions on the heads' ordered bits (a value
        // here is a softmax probability or -FLT_MAX, never a NaN or a denormal, so the bits order as the floats)
        const uint32_t head = (uint32_t) (key[0] >> 32);
        const uint32_t top = __reduce_max_sync(0xffffffffu, head);
        const int expert = (int) __reduce_min_sync(0xffffffffu, head == top ? ~(uint32_t) key[0] : 0xffffffffu);
        const float best = ordered_float(top);
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i + 1 < REG; ++i) key[i] = key[i + 1];
            key[REG - 1] = 0ull;   // below every value: a drained lane never wins
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) { selected = best; mine = expert; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < KT) weights[lane] = NORM ? selected * inverse_selected_sum : selected;   // !NORM: the softmax probabilities as they are
    return mine;
}
template <int REG, int KT, bool NORM>
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    pdl_wait();
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    if (threadIdx.y != 0) return;
    route_row<REG, KT, NORM>(logits + (size_t) blockIdx.x * (REG * 32), ids + (size_t) blockIdx.x * KT,
                             weights + (size_t) blockIdx.x * KT, threadIdx.x);
}
struct RouterQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(RouterQ81Block) == 36, "Q8_1 block size");

__device__ __forceinline__ void quantize_q8_1_warps(const float* __restrict__ x, void* __restrict__ out,
                                                    int total_blocks, int warp_id, int n_warps, int lane) {
    auto* dst = static_cast<RouterQ81Block*>(out);
    for (int b = warp_id; b < total_blocks; b += n_warps) {
        const float xi = x[(size_t) b * 32 + lane];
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
        dst[b].qs[lane] = (int8_t) (d > 0.0f ? q : 0);
        if (lane == 0) {
            const float sv = isfinite(sum) ? sum : 0.0f;
            dst[b].ds = __halves2half2(__float2half(d), __float2half(sv));
        }
    }
}

// The window's rows routed by the warps of one block (warp w takes rows w, w + 32, ...), then the block plans them
// (resident_plan's kernel, the same plan): one launch where there were two
template <int REG, int KT, bool NORM>
__launch_bounds__(kResidentPlanMax, 1)
__global__ void route_plan(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    for (int t = (int) threadIdx.y; t < n_tok; t += (int) blockDim.y)
        route_row<REG, KT, NORM>(logits + (size_t) t * (REG * 32), ids + (size_t) t * KT, weights + (size_t) t * KT,
                                 threadIdx.x);
    __syncthreads();   // the ids the block wrote, read back by other threads of the block
    resident_plan_block((int) (threadIdx.y * blockDim.x + threadIdx.x), ids, n_tok * KT, KT, p.res, p.n_expert,
                        p.cache_base, p.slot_off, p.blob, p.plan, p.capx, nullptr, 0, p.plan_err, p.tally);
}
// One token: route_plan's output for n_tok == 1 from one warp. The picks are distinct experts, so every expert has one entry
// and one group: entry j is group j (pointer of its slot, start j), dst j, token 0; the same bits as resident_plan_block's
// plan, with no block barrier and no shared memory
template <int REG, int KT, bool NORM>
__launch_bounds__(32, 1)
__global__ void route_plan1(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                            ResidentPlanArgs p) {
    pdl_wait();
    // the dependent launch is released here, not at this kernel's exit: the expert gate/up's blocks are resident and wait
    // for this plan in their own pdl_wait (which also waits for this grid's memory), instead of launching a few us late
    pdl_launch_dependents();
    const int lane = (int) threadIdx.x;
    const int expert = route_row<REG, KT, NORM>(logits, ids, weights, lane);
    const int32_t slot = lane < KT && expert >= 0 && expert < p.n_expert ? p.res[expert] : -1;
    if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[expert], 1u);   // the expert map's routed counts
    if (__ballot_sync(0xffffffffu, lane < KT && slot < 0) != 0u) {   // an expert not in VRAM: the empty plan, and the host is told
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (lane < KT) {
        ptr[lane] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[KT] = KT;
        start2[0] = KT;
        counts[0] = KT;
        counts[1] = KT;
        counts[2] = 0;
    }
}
template <int REG, int KT, bool NORM>
__launch_bounds__(256, 1)
__global__ void route_plan1_q8(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                               ResidentPlanArgs p) {
    pdl_wait();
    pdl_launch_dependents();
    const int lane = (int) threadIdx.x;
    const int w = (int) threadIdx.y;
    if (w == 0) {
        const int expert = route_row<REG, KT, NORM>(logits, ids, weights, lane);
        const int32_t slot = lane < KT && expert >= 0 && expert < p.n_expert ? p.res[expert] : -1;
        if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[expert], 1u);
        if (__ballot_sync(0xffffffffu, lane < KT && slot < 0) != 0u) {
            if (lane == 0) {
                p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
                if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
            }
        } else {
            const long long capx = p.capx;
            int32_t* counts = p.plan;
            int32_t* start = p.plan + 4;
            int32_t* dst = start + capx + 1;
            int32_t* tok = dst + capx;
            const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
            int32_t* start2 = p.plan + ptr_off + 4 * capx;
            if (lane < KT) {
                ptr[lane] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
                start[lane] = lane;
                dst[lane] = lane;
                tok[lane] = 0;
            }
            if (lane == 0) {
                start[KT] = KT;
                start2[0] = KT;
                counts[0] = KT;
                counts[1] = KT;
                counts[2] = 0;
            }
        }
    }
    quantize_q8_1_warps(p.q8_x, p.q8_out, p.q8_n_embd / 32, w, 8, lane);
}
// A few tokens (every entry in one warp's lanes): route_plan's output with a warp a token routing, then warp 0 planning.
// Fewer entries than a group holds, so each expert has one group; groups follow their experts' first entries and an
// expert's entries keep their order: the same plan as resident_plan_block's, with one block barrier
template <int REG, int KT, bool NORM>
__launch_bounds__(128, 1)
__global__ void route_plan_few(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                               int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    pdl_launch_dependents();   // as route_plan1: the experts' blocks wait for this grid in their own pdl_wait
    const int lane = (int) threadIdx.x, w = (int) threadIdx.y;
    route_row<REG, KT, NORM>(logits + (size_t) w * (REG * 32), ids + (size_t) w * KT, weights + (size_t) w * KT, lane);
    __syncthreads();   // the ids the warps wrote, read back by warp 0
    if (w != 0) return;
    const int n = n_tok * KT;
    const int x = lane < n ? ids[lane] : -1;
    const int32_t slot = lane < n && x >= 0 && x < p.n_expert ? p.res[x] : -1;
    if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[x], 1u);   // the expert map's routed counts
    if (__ballot_sync(0xffffffffu, lane < n && slot < 0) != 0u) {   // an expert not in VRAM: the empty plan, and the host is told
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    unsigned same = __ballot_sync(0xffffffffu, lane < n);   // the lanes of x (resident_plan_block's ballots)
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (x >> bit) & 1);
        same &= (x >> bit) & 1 ? set : ~set;
    }
    const int first = lane < n ? __ffs(same) - 1 : 32;
    const bool is_first = lane < n && first == lane;
    const unsigned firsts = __ballot_sync(0xffffffffu, is_first);
    int ent = 0;   // the entries of the experts whose first entry comes earlier
    for (int i = 0; i < 32; ++i) {
        const int fi = __shfl_sync(0xffffffffu, first, i);
        ent += i < n && fi < first ? 1 : 0;
    }
    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (is_first) {
        const int grp = __popc(firsts & ((1u << lane) - 1u));
        ptr[grp] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
        start[grp] = ent;
    }
    if (lane < n) {
        const int at = ent + __popc(same & ((1u << lane) - 1u));
        dst[at] = lane;
        tok[at] = lane / KT;
    }
    if (lane == 0) {
        const int groups = __popc(firsts);
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}
// Medium window (33..64 entries, n_tok <= kGroupMaxEntries, n_expert <= 512): each token is routed by its own warp
// (dim3(32, n_tok), <= 256 threads) so every expert appears at most n_tok <= kGroupMaxEntries times (1 group per
// expert). Warp 0 plans both 32-entry chunks with 3 KB LDS and a single block barrier instead of 1024 threads / 29 KB LDS.
template <int REG, int KT, bool NORM>
__launch_bounds__(256, 1)
__global__ void route_plan_mid(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                               int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ int16_t s_cnt[512];
    __shared__ int16_t s_first[512];
    __shared__ int16_t s_ent[512];
    __shared__ int32_t s_ids[64];
    const int lane = (int) threadIdx.x, w = (int) threadIdx.y;
    const int tid = w * 32 + lane;
    const int nth = (int) blockDim.y * 32;
    for (int i = tid; i < p.n_expert; i += nth) s_cnt[i] = 0;
    const int mine = route_row<REG, KT, NORM>(logits + (size_t) w * (REG * 32), ids + (size_t) w * KT, weights + (size_t) w * KT, lane);
    if (lane < KT) s_ids[w * KT + lane] = mine;
    __syncthreads();
    if (w != 0) return;
    const int n = n_tok * KT;
    const int x0 = s_ids[lane];
    const bool v1 = (lane + 32 < n);
    const int x1 = v1 ? s_ids[lane + 32] : -1;
    const int32_t slot0 = (x0 >= 0 && x0 < p.n_expert) ? p.res[x0] : -1;
    const int32_t slot1 = (v1 && x1 >= 0 && x1 < p.n_expert) ? p.res[x1] : -1;
    if (p.tally != nullptr) {
        if (slot0 >= 0) atomicAdd(&p.tally[x0], 1u);
        if (slot1 >= 0) atomicAdd(&p.tally[x1], 1u);
    }
    if (__ballot_sync(0xffffffffu, slot0 < 0 || (v1 && slot1 < 0)) != 0u) {
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    // Chunk 0: entries 0..31
    unsigned same0 = 0xffffffffu;
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (x0 >> bit) & 1);
        same0 &= (x0 >> bit) & 1 ? set : ~set;
    }
    const int r0 = __popc(same0 & ((1u << lane) - 1u));
    if (r0 == 0) s_first[x0] = (int16_t) lane;
    if (lane == __ffs(same0) - 1) s_cnt[x0] = (int16_t) __popc(same0);
    __syncwarp();
    // Chunk 1: entries 32..n-1
    unsigned same1 = __ballot_sync(0xffffffffu, v1);
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (x1 >> bit) & 1);
        same1 &= (x1 >> bit) & 1 ? set : ~set;
    }
    int r1 = 0;
    if (v1) {
        const int base = (int) s_cnt[x1];
        r1 = base + __popc(same1 & ((1u << lane) - 1u));
        if (r1 == 0) s_first[x1] = (int16_t) (lane + 32);
        __syncwarp(same1);
        if (lane == __ffs(same1) - 1) s_cnt[x1] = (int16_t) (base + __popc(same1));
    }
    __syncwarp();
    // Exclusive scan over first-entry indicators across both chunks
    const bool f0 = ((int) s_first[x0] == lane);
    const bool f1 = (v1 && (int) s_first[x1] == lane + 32);
    const int g0 = f0 ? 1 : 0, e0 = f0 ? (int) s_cnt[x0] : 0;
    const int g1 = f1 ? 1 : 0, e1 = f1 ? (int) s_cnt[x1] : 0;
    int ig0 = g0, ie0 = e0, ig1 = g1, ie1 = e1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int vg0 = __shfl_up_sync(0xffffffffu, ig0, o);
        const int ve0 = __shfl_up_sync(0xffffffffu, ie0, o);
        const int vg1 = __shfl_up_sync(0xffffffffu, ig1, o);
        const int ve1 = __shfl_up_sync(0xffffffffu, ie1, o);
        if (lane >= o) { ig0 += vg0; ie0 += ve0; ig1 += vg1; ie1 += ve1; }
    }
    const int tot_g0 = __shfl_sync(0xffffffffu, ig0, 31);
    const int tot_e0 = __shfl_sync(0xffffffffu, ie0, 31);
    const int groups = tot_g0 + __shfl_sync(0xffffffffu, ig1, 31);
    const int grp0 = ig0 - g0, ent0 = ie0 - e0;
    const int grp1 = tot_g0 + ig1 - g1, ent1 = tot_e0 + ie1 - e1;

    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (f0) {
        ptr[grp0] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot0] : (size_t) slot0 * (size_t) p.blob));
        start[grp0] = ent0;
        s_ent[x0] = (int16_t) ent0;
    }
    if (f1) {
        ptr[grp1] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot1] : (size_t) slot1 * (size_t) p.blob));
        start[grp1] = ent1;
        s_ent[x1] = (int16_t) ent1;
    }
    __syncwarp();
    {
        const int at0 = (int) s_ent[x0] + r0;
        dst[at0] = lane;
        tok[at0] = lane / KT;
    }
    if (v1) {
        const int at1 = (int) s_ent[x1] + r1;
        dst[at1] = lane + 32;
        tok[at1] = (lane + 32) / KT;
    }
    if (lane == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}
// The residency-biased router: the weights are `route`'s, the selection ranks the resident experts' probabilities times
// `boost`. One warp a token.  `logits` (the router kernel's output) is not __restrict__: nvcc may hoist a restrict
// const pointer's loads (ld.global.nc) above pdl_wait.
__launch_bounds__(32, 1)
__global__ void route_prior(const float* logits, ResidentTabs held, float boost, int32_t* __restrict__ ids,
                            float* __restrict__ weights, unsigned long long* counts) {
    pdl_wait();
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
    float score[16];
    uint32_t resident = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
        const bool in = held.held(lane + i * 32);
        resident |= (uint32_t) in << i;
        score[i] = in ? values[i] * boost : values[i];
    }
    // the tenth largest probability of the unbiased router, to count the picks the bias changed
    float tenth = 0.0f;
    if (counts != nullptr) {
        float u[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) u[i] = values[i];
        for (int rank = 0; rank < 10; ++rank) {
            float best = u[0];
#pragma unroll
            for (int i = 1; i < 16; ++i) best = max(best, u[i]);
            best = warp_max(best);
            tenth = best;
            int hit = 16;
#pragma unroll
            for (int i = 15; i >= 0; --i) if (u[i] == best) hit = i;
            const unsigned lanes = __ballot_sync(0xffffffffu, hit < 16);
            if (lane == __ffs(lanes) - 1) {
#pragma unroll
                for (int i = 0; i < 16; ++i) if (i == hit) u[i] = -INFINITY;
            }
        }
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int selected_res = 0;
    for (int rank = 0; rank < 10; ++rank) {
        float best = score[0], prob = values[0];
        int expert = lane, in = (int) (resident & 1u);
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (score[i] > best) { best = score[i]; prob = values[i]; expert = lane + i * 32; in = (int) (resident >> i & 1u); }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const float other_prob = __shfl_xor_sync(0xffffffffu, prob, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            const int other_in = __shfl_xor_sync(0xffffffffu, in, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; prob = other_prob; expert = other_id; in = other_in; }
        }
        if ((expert & 31) == lane) {
            score[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += prob;
        }
        if (rank == lane) { selected = prob; selected_res = in; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
    if (counts != nullptr) {
        const unsigned changed = __ballot_sync(0xffffffffu, lane < 10 && selected < tenth);
        const unsigned outside = __ballot_sync(0xffffffffu, lane < 10 && selected_res == 0);
        if (lane == 0) {
            atomicAdd(&counts[3], 10ull);
            atomicAdd(&counts[4], (unsigned long long) __popc(changed));
            atomicAdd(&counts[5], (unsigned long long) __popc(outside));
        }
    }
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
// the kernel for (experts, picks, normalised); null when it is not built
using RouteFn = void (*)(const float*, int32_t*, float*);
RouteFn route_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route<16, 10, true> : route<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route<8, 8, true> : route<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route<16, 8, true> : route<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route<8, 10, true> : route<8, 10, false>;
    return nullptr;
}
using RoutePlanFn = void (*)(const float*, int32_t*, float*, int, ResidentPlanArgs);
RoutePlanFn route_plan_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan<16, 10, true> : route_plan<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan<8, 8, true> : route_plan<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan<16, 8, true> : route_plan<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan<8, 10, true> : route_plan<8, 10, false>;
    return nullptr;
}
RoutePlanFn route_plan_few_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan_few<16, 10, true> : route_plan_few<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan_few<8, 8, true> : route_plan_few<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan_few<16, 8, true> : route_plan_few<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan_few<8, 10, true> : route_plan_few<8, 10, false>;
    return nullptr;
}
RoutePlanFn route_plan_mid_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan_mid<16, 10, true> : route_plan_mid<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan_mid<8, 8, true> : route_plan_mid<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan_mid<16, 8, true> : route_plan_mid<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan_mid<8, 10, true> : route_plan_mid<8, 10, false>;
    return nullptr;
}
using RoutePlan1Fn = void (*)(const float*, int32_t*, float*, ResidentPlanArgs);
RoutePlan1Fn route_plan1_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan1<16, 10, true> : route_plan1<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan1<8, 8, true> : route_plan1<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan1<16, 8, true> : route_plan1<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan1<8, 10, true> : route_plan1<8, 10, false>;
    return nullptr;
}
RoutePlan1Fn route_plan1_q8_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan1_q8<16, 10, true> : route_plan1_q8<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan1_q8<8, 8, true> : route_plan1_q8<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan1_q8<16, 8, true> : route_plan1_q8<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan1_q8<8, 10, true> : route_plan1_q8<8, 10, false>;
    return nullptr;
}
}
bool native_router_supported(int64_t n_expert, int64_t k) { return route_fn((int) n_expert, (int) k, true) != nullptr; }
void native_router(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream) {
    const size_t lb = (size_t) n_expert * 4, kb = (size_t) k * 4;
    const RouteFn fn = route_fn(n_expert, k, true);
    if (fn == nullptr) throw std::invalid_argument("native router: not built for these experts and picks");
    if (!stream || !valid(logits, lb) || !valid(ids, kb) || !valid(weights, kb)
        || overlap(logits, lb, ids, kb) || overlap(logits, lb, weights, kb)
        || overlap(ids, kb, weights, kb))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    fn<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream, bool norm) {
    const RouteFn fn = route_fn(n_expert, k, norm);
    if (fn == nullptr) throw std::invalid_argument("native router (multi): not built for these experts and picks");
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,experts]/[n,k] buffers");
    launch_pdl(fn, dim3((unsigned) n_tok), dim3(32, 8), 0, static_cast<cudaStream_t>(stream), logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream) {
    const RoutePlanFn fn = route_plan_fn(n_expert, k, norm);
    if (fn == nullptr) throw std::invalid_argument("native router (plan): not built for these experts and picks");
    if (!stream || n_tok < 1 || n_tok * k > kResidentPlanMax || !valid(logits, (size_t) n_tok * n_expert * 4) ||
        !valid(ids, (size_t) n_tok * k * 4) || !valid(weights, (size_t) n_tok * k * 4) || plan.plan == nullptr ||
        plan.res == nullptr)
        throw std::invalid_argument("native router (plan) requires a stream, aligned buffers, a plan and at most 1024 entries");
    if (n_tok == 1) {   // one warp (or 8 warps when fusing Q8_1 quantization)
        const bool do_q8 = plan.q8_x != nullptr && plan.q8_out != nullptr && plan.q8_n_embd > 0 && (plan.q8_n_embd % 32 == 0);
        if (do_q8)
            launch_pdl(route_plan1_q8_fn(n_expert, k, norm), dim3(1), dim3(32, 8), 0, static_cast<cudaStream_t>(stream),
                       logits, ids, weights, plan);
        else
            launch_pdl(route_plan1_fn(n_expert, k, norm), dim3(1), dim3(32), 0, static_cast<cudaStream_t>(stream),
                       logits, ids, weights, plan);
    } else if (n_tok * k <= 32) {   // every entry in one warp: one block barrier, the same plan
        launch_pdl(route_plan_few_fn(n_expert, k, norm), dim3(1), dim3(32, (unsigned) n_tok), 0,
                   static_cast<cudaStream_t>(stream), logits, ids, weights, n_tok, plan);
    } else if (n_tok <= kGroupMaxEntries && n_tok * k <= 64 && n_expert <= 512) {
        launch_pdl(route_plan_mid_fn(n_expert, k, norm), dim3(1), dim3(32, (unsigned) n_tok), 0,
                   static_cast<cudaStream_t>(stream), logits, ids, weights, n_tok, plan);
    } else {
        launch_pdl(fn, dim3(1), dim3(32, kResidentPlanMax / 32), 0, static_cast<cudaStream_t>(stream), logits, ids, weights,
                   n_tok, plan);
    }
    static_assert(kRoutePlanMax == kResidentPlanMax, "the router's plan is resident_plan's block");
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#if defined(BASALT_BACKEND_HIP)
namespace {
__device__ unsigned int g_hip_route_pair_done = 0u;

__device__ __forceinline__ float router_f32_from_bf16(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float router_mmvf_warp_scatter4(float (&a)[4]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] += __shfl_xor_sync(0xffffffffu, a[i], off, 32);
    }
#pragma unroll
    for (int half = 2; half >= 1; half >>= 1) {
        const bool up = (lane & half) != 0;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float mine = up ? a[i + half] : a[i];
            const float other = up ? a[i] : a[i + half];
            a[i] = mine + __shfl_xor_sync(0xffffffffu, other, half, 32);
        }
    }
    return a[0];
}

template <int REG, int KT, bool NORM>
__launch_bounds__(256, 2)
__global__ void hip_router_bf16_pair_plan_t1_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w0,
                                                    float* __restrict__ y0, int n0, const uint16_t* __restrict__ w1,
                                                    float* __restrict__ y1, int n_in, int32_t* __restrict__ ids,
                                                    float* __restrict__ weights, ResidentPlanArgs p) {
    constexpr int R = 4;
    const int t = (int) threadIdx.x;
    const int r0 = (int) blockIdx.x * R;
    const int n_out = n0 + 1;
    const uint32_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int g = min(r0 + r, n_out - 1);
        wr[r] = reinterpret_cast<const uint32_t*>(g < n0 ? w0 + (size_t) g * n_in : w1);
    }
    __shared__ float partials[R][32];
    if (t < 32) {
#pragma unroll
        for (int r = 0; r < R; ++r) partials[r][t] = 0.0f;
    }
    __syncthreads();
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const int npairs = n_in / 2;
    if (npairs == 1024) {
        uint32_t wv[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r0 + r < n_out) {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
#if defined(BASALT_HIP_GFX11)
                    wv[r][s] = __builtin_nontemporal_load(&wr[r][t + s * 256]);
#else
                    wv[r][s] = wr[r][t + s * 256];
#endif
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; ++s) wv[r][s] = 0u;
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float2 in = reinterpret_cast<const float2*>(x)[t + s * 256];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r0 + r >= n_out) break;
                const uint32_t weight = wv[r][s];
                acc[r] = __fmaf_rn(router_f32_from_bf16((uint16_t) weight), in.x, acc[r]);
                acc[r] = __fmaf_rn(router_f32_from_bf16((uint16_t) (weight >> 16)), in.y, acc[r]);
            }
        }
    } else {
        for (int pair = t; pair < npairs; pair += 256) {
            const float2 in = reinterpret_cast<const float2*>(x)[pair];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r0 + r >= n_out) break;
#if defined(BASALT_HIP_GFX11)
                const uint32_t weight = __builtin_nontemporal_load(&wr[r][pair]);
#else
                const uint32_t weight = wr[r][pair];
#endif
                acc[r] = __fmaf_rn(router_f32_from_bf16((uint16_t) weight), in.x, acc[r]);
                acc[r] = __fmaf_rn(router_f32_from_bf16((uint16_t) (weight >> 16)), in.y, acc[r]);
            }
        }
    }
    float sum = router_mmvf_warp_scatter4(acc);
    if ((t & 31) < R) partials[t & 31][t >> 5] = sum;
    __syncthreads();
    if (t < 32) {
        float pv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) pv[r] = partials[r][t];
        sum = router_mmvf_warp_scatter4(pv);
    }
    if (t < R) {
        const int g = r0 + t;
        if (g < n_out) {
            if (g < n0) y0[g] = sum;
            else y1[0] = sum;
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (t == 0) {
        const unsigned int done =
            __hip_atomic_fetch_add(&g_hip_route_pair_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (done + 1u == gridDim.x) {
            __hip_atomic_store(&g_hip_route_pair_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            is_last = 1;
        } else {
            is_last = 0;
        }
    }
    __syncthreads();
    if (!is_last) return;

    const int warp_id = t >> 5;
    const int lane = t & 31;
    if (warp_id == 0) {
        const int expert = route_row<REG, KT, NORM>(static_cast<const volatile float*>(y0), ids, weights, lane);
        const int32_t slot = lane < KT && expert >= 0 && expert < p.n_expert ? p.res[expert] : -1;
        if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[expert], 1u);
        if (__ballot_sync(0xffffffffu, lane < KT && slot < 0) != 0u) {
            if (lane == 0) {
                p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
                if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
            }
        } else {
            const long long capx = p.capx;
            int32_t* counts = p.plan;
            int32_t* start = p.plan + 4;
            int32_t* dst = start + capx + 1;
            int32_t* tok = dst + capx;
            const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
            int32_t* start2 = p.plan + ptr_off + 4 * capx;
            if (lane < KT) {
                ptr[lane] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
                start[lane] = lane;
                dst[lane] = lane;
                tok[lane] = 0;
            }
            if (lane == 0) {
                start[KT] = KT;
                start2[0] = KT;
                counts[0] = KT;
                counts[1] = KT;
                counts[2] = 0;
            }
        }
    } else if (p.q8_x != nullptr && p.q8_out != nullptr && p.q8_n_embd > 0) {
        quantize_q8_1_warps(p.q8_x, p.q8_out, p.q8_n_embd / 32, warp_id - 1, 7, lane);
    }
}
}   // namespace

template <int REG, int KT, bool NORM, int NT>
__launch_bounds__(256, 2)
__global__ void hip_router_bf16_pair_plan_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w0,
                                                       float* __restrict__ y0, int n0, const uint16_t* __restrict__ w1,
                                                       float* __restrict__ y1, int n_in, int32_t* __restrict__ ids,
                                                       float* __restrict__ weights, ResidentPlanArgs p) {
    constexpr int R = 4;
    const int t = (int) threadIdx.x;
    const int r0 = (int) blockIdx.x * R;
    const int tok = (int) blockIdx.y;
    const int n_out = n0 + 1;
    const uint32_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int g = min(r0 + r, n_out - 1);
        wr[r] = reinterpret_cast<const uint32_t*>(g < n0 ? w0 + (size_t) g * n_in : w1);
    }
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const float2* xt = reinterpret_cast<const float2*>(x + (size_t) tok * n_in);
    const int npairs = n_in / 2;
    for (int pair = t; pair < npairs; pair += 256) {
        const float2 in = xt[pair];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r0 + r >= n_out) break;
            const uint32_t weight = wr[r][pair];
            acc[r] = __fmaf_rn(router_f32_from_bf16((uint16_t) weight), in.x, acc[r]);
            acc[r] = __fmaf_rn(router_f32_from_bf16((uint16_t) (weight >> 16)), in.y, acc[r]);
        }
    }
    __shared__ float partials[R][8];
    float sum = router_mmvf_warp_scatter4(acc);
    if ((t & 31) < R) partials[t & 31][t >> 5] = sum;
    __syncthreads();
    if (t < 32) {
        float pv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) pv[r] = (t < 8) ? partials[r][t] : 0.0f;
        sum = router_mmvf_warp_scatter4(pv);
    }
    if (t < R) {
        const int g = r0 + t;
        if (g < n_out) {
            if (g < n0) y0[(size_t) tok * n0 + g] = sum;
            else y1[tok] = sum;
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (t == 0) {
        const unsigned int total_blocks = gridDim.x * gridDim.y;
        const unsigned int done =
            __hip_atomic_fetch_add(&g_hip_route_pair_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (done + 1u == total_blocks) {
            __hip_atomic_store(&g_hip_route_pair_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            is_last = 1;
        } else {
            is_last = 0;
        }
    }
    __syncthreads();
    if (!is_last) return;

    __shared__ int16_t s_cnt[512];
    __shared__ int16_t s_first[512];
    __shared__ int16_t s_ent[512];
    __shared__ int32_t s_ids[64];
    const int w = t >> 5;
    const int lane = t & 31;
    for (int i = t; i < p.n_expert; i += 256) s_cnt[i] = 0;
    if (w < NT) {
        const volatile float* vy0 = static_cast<const volatile float*>(y0) + (size_t) w * (REG * 32);
        const int mine = route_row<REG, KT, NORM>(vy0, ids + (size_t) w * KT, weights + (size_t) w * KT, lane);
        if (lane < KT) s_ids[w * KT + lane] = mine;
    }
    __syncthreads();
    if (w != 0) return;

    constexpr int n = NT * KT;
    const bool v0 = (lane < n);
    const int x0 = v0 ? s_ids[lane] : -1;
    const bool v1 = (lane + 32 < n);
    const int x1 = v1 ? s_ids[lane + 32] : -1;
    const int32_t slot0 = (v0 && x0 >= 0 && x0 < p.n_expert) ? p.res[x0] : -1;
    const int32_t slot1 = (v1 && x1 >= 0 && x1 < p.n_expert) ? p.res[x1] : -1;
    if (p.tally != nullptr) {
        if (slot0 >= 0) atomicAdd(&p.tally[x0], 1u);
        if (slot1 >= 0) atomicAdd(&p.tally[x1], 1u);
    }
    if (__ballot_sync(0xffffffffu, (v0 && slot0 < 0) || (v1 && slot1 < 0)) != 0u) {
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    unsigned same0 = __ballot_sync(0xffffffffu, v0);
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (x0 >> bit) & 1);
        same0 &= (x0 >> bit) & 1 ? set : ~set;
    }
    int r0_pos = 0;
    if (v0) {
        r0_pos = __popc(same0 & ((1u << lane) - 1u));
        if (r0_pos == 0) s_first[x0] = (int16_t) lane;
        if (lane == __ffs(same0) - 1) s_cnt[x0] = (int16_t) __popc(same0);
    }
    __syncwarp();
    unsigned same1 = __ballot_sync(0xffffffffu, v1);
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (x1 >> bit) & 1);
        same1 &= (x1 >> bit) & 1 ? set : ~set;
    }
    int r1_pos = 0;
    if (v1) {
        const int base = (int) s_cnt[x1];
        r1_pos = base + __popc(same1 & ((1u << lane) - 1u));
        if (r1_pos == 0) s_first[x1] = (int16_t) (lane + 32);
        __syncwarp(same1);
        if (lane == __ffs(same1) - 1) s_cnt[x1] = (int16_t) (base + __popc(same1));
    }
    __syncwarp();
    const bool f0 = (v0 && (int) s_first[x0] == lane);
    const bool f1 = (v1 && (int) s_first[x1] == lane + 32);
    const int g0 = f0 ? 1 : 0, e0 = f0 ? (int) s_cnt[x0] : 0;
    const int g1 = f1 ? 1 : 0, e1 = f1 ? (int) s_cnt[x1] : 0;
    int ig0 = g0, ie0 = e0, ig1 = g1, ie1 = e1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int vg0 = __shfl_up_sync(0xffffffffu, ig0, o);
        const int ve0 = __shfl_up_sync(0xffffffffu, ie0, o);
        const int vg1 = __shfl_up_sync(0xffffffffu, ig1, o);
        const int ve1 = __shfl_up_sync(0xffffffffu, ie1, o);
        if (lane >= o) { ig0 += vg0; ie0 += ve0; ig1 += vg1; ie1 += ve1; }
    }
    const int tot_g0 = __shfl_sync(0xffffffffu, ig0, 31);
    const int tot_e0 = __shfl_sync(0xffffffffu, ie0, 31);
    const int groups = tot_g0 + __shfl_sync(0xffffffffu, ig1, 31);
    const int grp0 = ig0 - g0, ent0 = ie0 - e0;
    const int grp1 = tot_g0 + ig1 - g1, ent1 = tot_e0 + ie1 - e1;

    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok_out = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (f0) {
        ptr[grp0] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot0] : (size_t) slot0 * (size_t) p.blob));
        start[grp0] = ent0;
        s_ent[x0] = (int16_t) ent0;
    }
    if (f1) {
        ptr[grp1] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot1] : (size_t) slot1 * (size_t) p.blob));
        start[grp1] = ent1;
        s_ent[x1] = (int16_t) ent1;
    }
    __syncwarp();
    if (v0) {
        const int at0 = (int) s_ent[x0] + r0_pos;
        dst[at0] = lane;
        tok_out[at0] = lane / KT;
    }
    if (v1) {
        const int at1 = (int) s_ent[x1] + r1_pos;
        dst[at1] = lane + 32;
        tok_out[at1] = (lane + 32) / KT;
    }
    if (lane == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}

#if defined(BASALT_HIP_GFX11)
// logits another block of the launch has just written: read past the block's own cache
struct RouterFreshLogits {
    const float* p;
    __device__ __forceinline__ float operator[](int i) const {
        return __builtin_nontemporal_load((const __attribute__((address_space(1))) float*) p + i);
    }
};
// One block takes four rows for up to four tokens: the rows' weights are read once or twice a window, not once a token.  Each
// token's sums run in the order of the launch per token above, so the bits are the same.
template <int REG, int KT, bool NORM, int NT>
__launch_bounds__(256, 2)
__global__ void hip_router_bf16_pair_plan_multi_gfx11_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w0,
                                     float* __restrict__ y0, int n0, const uint16_t* __restrict__ w1,
                                     float* __restrict__ y1, int32_t* __restrict__ ids,
                                     float* __restrict__ weights, ResidentPlanArgs p) {
    constexpr int R = 4, N = 2048, S = N / 512;   // S: the pairs of a thread
    const unsigned rows = (unsigned) ((n0 + 1 + R - 1) / R);
    constexpr int G = NT > 4 ? (NT + 1) / 2 : NT;   // the tokens of a block
    typedef const __attribute__((address_space(1))) uint32_t* gu32;
    typedef const __attribute__((address_space(1))) float2* gf2;
    const int t = (int) threadIdx.x;
    const int r0 = (int) blockIdx.x * R;
    const int n_out = n0 + 1;
    const int k0 = (int) blockIdx.y * G;
    uint32_t wv[S][R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int g = min(r0 + r, n_out - 1);
        const gu32 row = (gu32) reinterpret_cast<const uint32_t*>(g < n0 ? w0 + (size_t) g * N : w1);
#pragma unroll
        for (int i = 0; i < S; ++i) wv[i][r] = __builtin_nontemporal_load(row + t + i * 256);
    }
    float acc[G][R];
#pragma unroll
    for (int k = 0; k < G; ++k) {
        const gf2 xt = (gf2) reinterpret_cast<const float2*>(x + (size_t) min(k0 + k, NT - 1) * N);
        float2 in[S];
#pragma unroll
        for (int i = 0; i < S; ++i) { in[i].x = xt[t + i * 256].x; in[i].y = xt[t + i * 256].y; }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < S; ++i) {
                a = __fmaf_rn(router_f32_from_bf16((uint16_t) wv[i][r]), in[i].x, a);
                a = __fmaf_rn(__uint_as_float(wv[i][r] & 0xffff0000u), in[i].y, a);
            }
            acc[k][r] = a;
        }
    }
    __shared__ float partials[G][R][8];
    const int lane = t & 31, w = t >> 5;
#pragma unroll
    for (int k = 0; k < G; ++k) {
        const float sum = router_mmvf_warp_scatter4(acc[k]);
        if (lane < R) partials[k][lane][w] = sum;
    }
    __syncthreads();
    if (w < G && k0 + w < NT) {   // a warp a token
        float pv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) pv[r] = lane < 8 ? partials[w][r][lane & 7] : 0.0f;
        const float sum = router_mmvf_warp_scatter4(pv);
        const int g = r0 + lane;
        if (lane < R && g < n_out) {
            if (g < n0) y0[(size_t) (k0 + w) * n0 + g] = sum;
            else y1[k0 + w] = sum;
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int is_last;
    if (t == 0) {
        const unsigned int total_blocks = rows * gridDim.y;
        const unsigned int done =
            __hip_atomic_fetch_add(&g_hip_route_pair_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (done + 1u == total_blocks) {
            __hip_atomic_store(&g_hip_route_pair_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            is_last = 1;
        } else {
            is_last = 0;
        }
    }
    __syncthreads();
    if (!is_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    __shared__ int16_t s_cnt[512];
    __shared__ int16_t s_first[512];
    __shared__ int16_t s_ent[512];
    __shared__ int32_t s_ids[64];
    for (int i = t; i < p.n_expert; i += 256) s_cnt[i] = 0;
    if (w < NT) {
        const RouterFreshLogits vy0{y0 + (size_t) w * (REG * 32)};
        const int mine = route_row<REG, KT, NORM>(vy0, ids + (size_t) w * KT, weights + (size_t) w * KT, lane);
        if (lane < KT) s_ids[w * KT + lane] = mine;
    }
    __syncthreads();
    if (w != 0) return;

    constexpr int n = NT * KT;
    const bool v0 = (lane < n);
    const int x0 = v0 ? s_ids[lane] : -1;
    const bool v1 = (lane + 32 < n);
    const int x1 = v1 ? s_ids[lane + 32] : -1;
    const int32_t slot0 = (v0 && x0 >= 0 && x0 < p.n_expert) ? p.res[x0] : -1;
    const int32_t slot1 = (v1 && x1 >= 0 && x1 < p.n_expert) ? p.res[x1] : -1;
    if (p.tally != nullptr) {
        if (slot0 >= 0) atomicAdd(&p.tally[x0], 1u);
        if (slot1 >= 0) atomicAdd(&p.tally[x1], 1u);
    }
    if (__ballot_sync(0xffffffffu, (v0 && slot0 < 0) || (v1 && slot1 < 0)) != 0u) {
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    unsigned same0 = __ballot_sync(0xffffffffu, v0);
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (x0 >> bit) & 1);
        same0 &= (x0 >> bit) & 1 ? set : ~set;
    }
    int r0_pos = 0;
    if (v0) {
        r0_pos = __popc(same0 & ((1u << lane) - 1u));
        if (r0_pos == 0) s_first[x0] = (int16_t) lane;
        if (lane == __ffs(same0) - 1) s_cnt[x0] = (int16_t) __popc(same0);
    }
    __syncwarp();
    unsigned same1 = __ballot_sync(0xffffffffu, v1);
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (x1 >> bit) & 1);
        same1 &= (x1 >> bit) & 1 ? set : ~set;
    }
    int r1_pos = 0;
    if (v1) {
        const int base = (int) s_cnt[x1];
        r1_pos = base + __popc(same1 & ((1u << lane) - 1u));
        if (r1_pos == 0) s_first[x1] = (int16_t) (lane + 32);
        __syncwarp(same1);
        if (lane == __ffs(same1) - 1) s_cnt[x1] = (int16_t) (base + __popc(same1));
    }
    __syncwarp();
    const bool f0 = (v0 && (int) s_first[x0] == lane);
    const bool f1 = (v1 && (int) s_first[x1] == lane + 32);
    const int g0 = f0 ? 1 : 0, e0 = f0 ? (int) s_cnt[x0] : 0;
    const int g1 = f1 ? 1 : 0, e1 = f1 ? (int) s_cnt[x1] : 0;
    int ig0 = g0, ie0 = e0, ig1 = g1, ie1 = e1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int vg0 = __shfl_up_sync(0xffffffffu, ig0, o);
        const int ve0 = __shfl_up_sync(0xffffffffu, ie0, o);
        const int vg1 = __shfl_up_sync(0xffffffffu, ig1, o);
        const int ve1 = __shfl_up_sync(0xffffffffu, ie1, o);
        if (lane >= o) { ig0 += vg0; ie0 += ve0; ig1 += vg1; ie1 += ve1; }
    }
    const int tot_g0 = __shfl_sync(0xffffffffu, ig0, 31);
    const int tot_e0 = __shfl_sync(0xffffffffu, ie0, 31);
    const int groups = tot_g0 + __shfl_sync(0xffffffffu, ig1, 31);
    const int grp0 = ig0 - g0, ent0 = ie0 - e0;
    const int grp1 = tot_g0 + ig1 - g1, ent1 = tot_e0 + ie1 - e1;

    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok_out = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (f0) {
        ptr[grp0] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot0] : (size_t) slot0 * (size_t) p.blob));
        start[grp0] = ent0;
        s_ent[x0] = (int16_t) ent0;
    }
    if (f1) {
        ptr[grp1] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot1] : (size_t) slot1 * (size_t) p.blob));
        start[grp1] = ent1;
        s_ent[x1] = (int16_t) ent1;
    }
    __syncwarp();
    if (v0) {
        const int at0 = (int) s_ent[x0] + r0_pos;
        dst[at0] = lane;
        tok_out[at0] = lane / KT;
    }
    if (v1) {
        const int at1 = (int) s_ent[x1] + r1_pos;
        dst[at1] = lane + 32;
        tok_out[at1] = (lane + 32) / KT;
    }
    if (lane == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}
#endif

template <int REG, int KT, bool NORM>
void launch_hip_router_pair_plan_multi(const float* x, const uint16_t* w0, float* y0, int n0,
                                       const uint16_t* w1, float* y1, int n_in, int n_tok, int32_t* ids,
                                       float* weights, const ResidentPlanArgs& plan, cudaStream_t cs) {
    const dim3 grid((unsigned) ((n0 + 1 + 3) / 4), (unsigned) n_tok);
    const dim3 block(256);
#if defined(BASALT_HIP_GFX11)
    if (n_in == 2048 && n_tok >= 3) {
        const dim3 rows((unsigned) ((n0 + 1 + 3) / 4), n_tok > 4 ? 2u : 1u);
        switch (n_tok) {
            case 2: hip_router_bf16_pair_plan_multi_gfx11_kernel<REG, KT, NORM, 2><<<rows, block, 0, cs>>>(x, w0, y0, n0, w1, y1, ids, weights, plan); return;
            case 3: hip_router_bf16_pair_plan_multi_gfx11_kernel<REG, KT, NORM, 3><<<rows, block, 0, cs>>>(x, w0, y0, n0, w1, y1, ids, weights, plan); return;
            case 4: hip_router_bf16_pair_plan_multi_gfx11_kernel<REG, KT, NORM, 4><<<rows, block, 0, cs>>>(x, w0, y0, n0, w1, y1, ids, weights, plan); return;
            case 5: hip_router_bf16_pair_plan_multi_gfx11_kernel<REG, KT, NORM, 5><<<rows, block, 0, cs>>>(x, w0, y0, n0, w1, y1, ids, weights, plan); return;
            case 6: hip_router_bf16_pair_plan_multi_gfx11_kernel<REG, KT, NORM, 6><<<rows, block, 0, cs>>>(x, w0, y0, n0, w1, y1, ids, weights, plan); return;
            case 7: if constexpr (7 * KT <= 64) hip_router_bf16_pair_plan_multi_gfx11_kernel<REG, KT, NORM, 7><<<rows, block, 0, cs>>>(x, w0, y0, n0, w1, y1, ids, weights, plan); return;
            case 8: if constexpr (8 * KT <= 64) hip_router_bf16_pair_plan_multi_gfx11_kernel<REG, KT, NORM, 8><<<rows, block, 0, cs>>>(x, w0, y0, n0, w1, y1, ids, weights, plan); return;
            default: break;
        }
    }
#endif
    switch (n_tok) {
        case 2: hip_router_bf16_pair_plan_multi_kernel<REG, KT, NORM, 2><<<grid, block, 0, cs>>>(x, w0, y0, n0, w1, y1, n_in, ids, weights, plan); break;
        case 3: hip_router_bf16_pair_plan_multi_kernel<REG, KT, NORM, 3><<<grid, block, 0, cs>>>(x, w0, y0, n0, w1, y1, n_in, ids, weights, plan); break;
        case 4: hip_router_bf16_pair_plan_multi_kernel<REG, KT, NORM, 4><<<grid, block, 0, cs>>>(x, w0, y0, n0, w1, y1, n_in, ids, weights, plan); break;
        case 5: hip_router_bf16_pair_plan_multi_kernel<REG, KT, NORM, 5><<<grid, block, 0, cs>>>(x, w0, y0, n0, w1, y1, n_in, ids, weights, plan); break;
        case 6: hip_router_bf16_pair_plan_multi_kernel<REG, KT, NORM, 6><<<grid, block, 0, cs>>>(x, w0, y0, n0, w1, y1, n_in, ids, weights, plan); break;
        case 7: if constexpr (7 * KT <= 64) hip_router_bf16_pair_plan_multi_kernel<REG, KT, NORM, 7><<<grid, block, 0, cs>>>(x, w0, y0, n0, w1, y1, n_in, ids, weights, plan); break;
        case 8: if constexpr (8 * KT <= 64) hip_router_bf16_pair_plan_multi_kernel<REG, KT, NORM, 8><<<grid, block, 0, cs>>>(x, w0, y0, n0, w1, y1, n_in, ids, weights, plan); break;
        default: throw std::invalid_argument("native router (bf16 pair plan multi): unsupported n_tok");
    }
}
void native_router_bf16_pair_plan_t1(const float* x, const uint16_t* w_router, float* logits, int n_expert,
                                     const uint16_t* w_gate, float* gate_out, int n_in, int32_t* ids, float* weights,
                                     int k, bool norm, const ResidentPlanArgs& plan, void* stream) {
    if (!stream || !x || !w_router || !w_gate || !gate_out || (n_in & 1) != 0 || n_in <= 0 ||
        !valid(logits, (size_t) n_expert * 4) || !valid(ids, (size_t) k * 4) || !valid(weights, (size_t) k * 4) ||
        plan.plan == nullptr || plan.res == nullptr)
        throw std::invalid_argument("native router (bf16 pair plan t1): invalid arguments");
    const dim3 grid((unsigned) ((n_expert + 1 + 3) / 4));
    const dim3 block(256);
    auto cs = static_cast<cudaStream_t>(stream);
    if (n_expert == 256 && k == 8) {
        if (norm) hip_router_bf16_pair_plan_t1_kernel<8, 8, true><<<grid, block, 0, cs>>>(x, w_router, logits, n_expert, w_gate, gate_out, n_in, ids, weights, plan);
        else      hip_router_bf16_pair_plan_t1_kernel<8, 8, false><<<grid, block, 0, cs>>>(x, w_router, logits, n_expert, w_gate, gate_out, n_in, ids, weights, plan);
    } else if (n_expert == 512 && k == 10) {
        if (norm) hip_router_bf16_pair_plan_t1_kernel<16, 10, true><<<grid, block, 0, cs>>>(x, w_router, logits, n_expert, w_gate, gate_out, n_in, ids, weights, plan);
        else      hip_router_bf16_pair_plan_t1_kernel<16, 10, false><<<grid, block, 0, cs>>>(x, w_router, logits, n_expert, w_gate, gate_out, n_in, ids, weights, plan);
    } else {
        throw std::invalid_argument("native router (bf16 pair plan t1): unsupported experts/picks");
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_router_bf16_pair_plan_multi(const float* x, const uint16_t* w_router, float* logits, int n_expert,
                                        const uint16_t* w_gate, float* gate_out, int n_in, int n_tok, int32_t* ids,
                                        float* weights, int k, bool norm, const ResidentPlanArgs& plan, void* stream) {
    if (!stream || !x || !w_router || !w_gate || !gate_out || (n_in & 1) != 0 || n_in <= 0 ||
        n_tok < 2 || n_tok > 8 || n_tok * k > 64 ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4) || plan.plan == nullptr || plan.res == nullptr)
        throw std::invalid_argument("native router (bf16 pair plan multi): invalid arguments");
    auto cs = static_cast<cudaStream_t>(stream);
    if (n_expert == 256 && k == 8) {
        if (norm) launch_hip_router_pair_plan_multi<8, 8, true>(x, w_router, logits, n_expert, w_gate, gate_out, n_in, n_tok, ids, weights, plan, cs);
        else      launch_hip_router_pair_plan_multi<8, 8, false>(x, w_router, logits, n_expert, w_gate, gate_out, n_in, n_tok, ids, weights, plan, cs);
    } else if (n_expert == 512 && k == 10) {
        if (norm) launch_hip_router_pair_plan_multi<16, 10, true>(x, w_router, logits, n_expert, w_gate, gate_out, n_in, n_tok, ids, weights, plan, cs);
        else      launch_hip_router_pair_plan_multi<16, 10, false>(x, w_router, logits, n_expert, w_gate, gate_out, n_in, n_tok, ids, weights, plan, cs);
    } else {
        throw std::invalid_argument("native router (bf16 pair plan multi): unsupported experts/picks");
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#endif

void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok,
                       unsigned long long* counts, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("route prior requires a stream and aligned [n,512]/[n,10] buffers");
    launch_pdl(route_prior, dim3((unsigned) n_tok), dim3(32), 0, static_cast<cudaStream_t>(stream), logits, held,
               std::exp(lambda), ids, weights, counts);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
