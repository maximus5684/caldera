#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace basalt::models::mistral5 {

// On a small single-session, heavily file-spilled tier, processing the prompt
// on the window path avoids staging every off-card expert for each layer.
constexpr bool prefill_window_only(int64_t context, int slots, bool peers, int64_t file, int64_t total) {
    return context <= 4096 && slots == 1 && !peers && total > 0 && file >= (total - 1) / 4 + 1;
}

constexpr int kBoundedPrefillRows = 1024;
constexpr int kBoundedPrefillExperts = 64;

struct BoundedExpertGroup {
    std::array<int, kBoundedPrefillExperts> experts{};
    std::array<int32_t, kBoundedPrefillExperts + 1> bounds{};
    int count = 0;
    int32_t first = 0;
};

// `bounds` is the full stable expert sort. Removing empty buckets leaves a contiguous gather/scatter
// slice for each group, so the original pair IDs never need to be copied back or renumbered.
constexpr BoundedExpertGroup next_bounded_expert_group(std::span<const int32_t> bounds, int& expert) {
    BoundedExpertGroup group;
    group.first = bounds[expert];
    for (; expert + 1 < (int) bounds.size() && group.count < kBoundedPrefillExperts; ++expert) {
        if (bounds[expert] == bounds[expert + 1]) continue;
        group.experts[group.count++] = expert;
        group.bounds[group.count] = bounds[expert + 1] - group.first;
    }
    return group;
}

}  // namespace basalt::models::mistral5
