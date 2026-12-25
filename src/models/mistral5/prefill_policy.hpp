#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

// On a small single-session, heavily file-spilled tier, processing the prompt
// on the window path avoids staging every off-card expert for each layer.
constexpr bool prefill_window_only(int64_t context, int slots, bool peers, int64_t file, int64_t total) {
    return context <= 4096 && slots == 1 && !peers && total > 0 && file >= (total - 1) / 4 + 1;
}

}  // namespace basalt::models::mistral5
