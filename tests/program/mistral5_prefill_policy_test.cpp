#include "models/mistral5/prefill_policy.hpp"

using basalt::models::mistral5::prefill_window_only;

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

int main() {}
