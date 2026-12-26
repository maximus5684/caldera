#include "models/mistral5/prefill_policy.hpp"

using namespace basalt::models::mistral5;

// Heavy file spill is a distinct case: staging the whole off-card tier for
// each layer can be slower than reading the experts actually routed to.
static_assert(prefill_window_only(4096, 1, false, 4031, 14336));
static_assert(prefill_window_only(4096, 1, false, 3584, 14336));
static_assert(!prefill_window_only(4096, 1, false, 3583, 14336));
static_assert(!prefill_window_only(4096, 1, false, 0, 14336));
static_assert(!prefill_window_only(4096, 1, false, 0, 0));
static_assert(!prefill_window_only(4096, 1, true, 4031, 14336));
static_assert(!prefill_window_only(4096, 2, false, 4031, 14336));
static_assert(!prefill_window_only(8192, 1, false, 4031, 14336));

constexpr bool groups_keep_all_pairs() {
    // One empty bucket at the front, at the bank boundary and at the end. Each used
    // bucket has two original pair IDs (the last has more than a WMMA row tile).
    std::array<int32_t, 69> bounds{};
    for (int e = 0; e < 68; ++e)
        bounds[e + 1] = bounds[e] + (e == 0 || e == 65 || e == 67 ? 0 : e == 66 ? 17 : 2);
    int e = 0;
    const auto a = next_bounded_expert_group(bounds, e);
    if (e != 65 || a.count != 64 || a.first != 0 || a.bounds[64] != 128) return false;
    for (int i = 0; i < a.count; ++i)
        if (a.experts[i] != i + 1 || a.bounds[i] != 2 * i) return false;
    const auto b = next_bounded_expert_group(bounds, e);
    return e == 68 && b.count == 1 && b.experts[0] == 66 && b.bounds[0] == 0 &&
           b.first == 128 && b.bounds[1] == 17 && b.first + b.bounds[1] == bounds.back();
}
static_assert(groups_keep_all_pairs());

int main() {}
