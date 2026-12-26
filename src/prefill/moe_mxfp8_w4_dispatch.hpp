#pragma once

#include "basalt/prefill/moe_mxfp8.hpp"

#include <cmath>
#include <limits>
#include <string_view>

namespace basalt::prefill::mxfp8::detail {

constexpr int kW4WmmaRows = 16;
constexpr int kW4WmmaCols = 32;
constexpr int kW4WmmaTiles = kBlockTokensW4 / kW4WmmaRows;
static_assert(kBlockTokensW4 % kW4WmmaRows == 0);

inline bool is_gfx1101_arch(std::string_view arch) {
    return arch == "gfx1101" || arch.starts_with("gfx1101:");
}

// The kernel uses whole output tiles and one 32-value scale group per K step. These are host-visible
// checks only: as in the scalar path, the caller supplies valid device-side bounds, gather and scatter.
inline bool w4_wmma_eligible(const Product& p) {
    constexpr int64_t kMaxGridDim = 65535;
    constexpr int64_t kMaxRows = std::numeric_limits<int32_t>::max();
    if (!p.prefer_w4_wmma || !p.w_mxfp4 || p.swiglu || p.dst_f16 || p.w_off != 0 ||
        p.w_rows <= 0 || p.w_rows % kW4WmmaCols != 0 || p.w_rows / kW4WmmaCols > kMaxGridDim ||
        p.w_cols <= 0 || p.w_cols % 32 != 0 || p.w_cols > kMaxRows ||
        p.n <= 0 || p.n > 1024 || p.blocks <= 0 || p.blocks > kMaxGridDim / kW4WmmaTiles ||
        !p.act || p.act_rows <= 0 || p.act_rows > kMaxRows || !p.bounds || !p.blk_off)
        return false;
    if (!p.blobs && (!p.base || p.stride < (size_t)p.w_rows * (p.w_cols / 32) * 17)) return false;
    if (p.relu2_act)
        return p.relu2_rows > 0 && p.relu2_rows <= kMaxRows && p.relu2_cap > 0.0f && std::isfinite(p.relu2_cap);
    return p.dst && p.ld_dst >= p.w_rows && p.ld_dst <= kMaxRows;
}

/// Shared by the product dispatcher and the direct parity test. True only when it dispatches the WMMA kernel.
bool try_run_w4_wmma(const Product& p, void* stream);

}  // namespace basalt::prefill::mxfp8::detail
