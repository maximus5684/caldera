// Direct gfx1101 W4A8 parity at the Mistral 5 routed projection shapes, with a double CPU oracle.
#include "basalt/gpu/runtime.hpp"
#include "prefill/moe_mxfp8_w4_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace mx = basalt::prefill::mxfp8;
namespace w4 = mx::detail;

namespace {
constexpr int kRows = 121, kExperts = 3, kSplit = 103;
constexpr float kCap = 16.0f;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void ck(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }

template <typename T> struct Device {
    T* ptr = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) { ck(cudaMalloc(&ptr, n * sizeof(T))); }
    explicit Device(const std::vector<T>& host) : Device(host.size()) {
        ck(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(ptr); }
    std::vector<T> get() const {
        std::vector<T> out(n);
        ck(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    void poison() { ck(cudaMemset(ptr, 0xff, n * sizeof(T))); }
};

size_t scale_offset(int rows, int cols) { return ((size_t)rows * cols + 15) & ~size_t(15); }

double fp8(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    if (e == 15 && m == 7) return std::numeric_limits<double>::quiet_NaN();
    const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : m / 512.0;
    return c & 128 ? -v : v;
}
double fp4(int c) {
    constexpr double v[] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8 ? -1.0 : 1.0) * v[c & 7];
}

struct Error {
    double max_abs = 0, max_rel = 0, diff2 = 0, ref2 = 0;
    void add(double actual, double ref) {
        require(std::isfinite(actual) && std::isfinite(ref), "non-finite or unwritten output");
        const double d = std::abs(actual - ref);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(std::abs(ref), 1.0));
        diff2 += d * d;
        ref2 += ref * ref;
    }
    double l2() const { return std::sqrt(diff2 / ref2); }
    void report(const char* what) const {
        std::printf("  %s: max abs %.6g max rel (floor 1) %.6g rel L2 %.6g\n", what, max_abs, max_rel, l2());
    }
};

struct Fixture {
    const int n, k, groups, rows;
    const size_t stride, xscale;
    std::vector<uint8_t> weights, act;
    std::vector<int32_t> gather, scatter;
    Fixture(int out, int in, bool up, bool extreme)
        : n(out), k(in), groups(k / 32), rows(extreme ? 1 : kRows), stride((size_t)n * groups * 17),
          xscale(scale_offset(rows, k)), weights(kExperts * stride), act(mx::act_bytes(rows, k)), gather(rows),
          scatter(rows) {
        std::mt19937 rng(19);
        if (extreme) {
            // Both paired scales are 2^4. Applying the operands separately would underflow the smallest FP8
            // codes and overflow the largest FP4/FP8 codes on conversion to BF16, despite a finite dot product.
            for (size_t i = 0; i < weights.size(); i += 17) weights[i] = 127;
            std::fill(act.begin() + xscale, act.end(), 127);
            for (int e = 0; e < kExperts; ++e) for (int col = 0; col < n; ++col) {
                auto* w = weights.data() + e * stride + (size_t)col * groups * 17;
                w[0] = 254;
                w[17] = 4;
                w[1] = 0x07;  // 6 * min E4M3 subnormal
                w[18] = 0x01; // 0.5 * max E4M3 finite
            }
            act[xscale] = 4;
            act[xscale + 1] = 254;
            act[0] = 0x01;
            act[32] = 0x7e;
        } else {
            for (size_t i = 0; i < weights.size(); i += 17) {
                weights[i] = (uint8_t)(123 + rng() % 5);
                for (int j = 1; j <= 16; ++j) weights[i + j] = (uint8_t)rng();
            }
            for (size_t i = 0; i < (size_t)rows * k; ++i) {
                const auto q = (uint8_t)rng();
                act[i] = (q & 127) == 127 ? q - 1 : q;
            }
            for (size_t i = xscale; i < act.size(); ++i) act[i] = (uint8_t)(113 + rng() % 8);
        }
        std::iota(gather.begin(), gather.end(), 0);
        std::iota(scatter.begin(), scatter.end(), 0);
        if (up) std::shuffle(gather.begin(), gather.end(), rng);
        std::shuffle(scatter.begin(), scatter.end(), rng);
    }
    double dot(int row, int col) const {
        const int e = row < kSplit ? 0 : 2;
        const auto* w = weights.data() + stride * e + (size_t)col * groups * 17;
        const int ar = gather[row];
        double sum = 0;
        for (int g = 0; g < groups; ++g) {
            const auto* wg = w + g * 17;
            const int exp = int(wg[0]) + int(act[xscale + (size_t)ar * groups + g]) - 254;
            for (int i = 0; i < 32; ++i) {
                const int code = (wg[1 + i % 16] >> (i / 16 * 4)) & 15;
                sum += std::ldexp(fp4(code) * fp8(act[(size_t)ar * k + g * 32 + i]), exp);
            }
        }
        return sum;
    }
};

double read_mx(const std::vector<uint8_t>& q, size_t off, int n, int row, int col) {
    const uint8_t scale = q[off + (size_t)row * (n / 32) + col / 32];
    require(scale < 255, "reserved or unwritten output scale");
    return std::ldexp(fp8(q[(size_t)row * n + col]), int(scale) - 127);
}

void exercise(int n, int k, bool up, bool extreme) {
    const Fixture f(n, k, up, extreme);
    const int split = std::min(kSplit, f.rows);
    Device<uint8_t> weights(f.weights), act(f.act), qout(mx::act_bytes(f.rows, n));
    Device<int32_t> bounds({0, split, split, f.rows}), off(kExperts + 1), gather(f.gather), scatter(f.scatter);
    std::vector<unsigned long long> table(kExperts);
    for (int e = 0; e < kExperts; ++e) table[e] = reinterpret_cast<unsigned long long>(weights.ptr + e * f.stride);
    Device<unsigned long long> blobs(table);
    Device<float> out((size_t)f.rows * n);
    mx::plan_blocks_w4(bounds.ptr, kExperts, off.ptr, nullptr);
    ck(cudaGetLastError());

    mx::Product p;
    p.blobs = blobs.ptr;
    p.n = kExperts;
    p.w_rows = n;
    p.w_cols = k;
    p.act_rows = f.rows;
    p.act = act.ptr;
    p.ids = up ? gather.ptr : nullptr;
    p.bounds = bounds.ptr;
    p.blk_off = off.ptr;
    p.blocks = mx::max_blocks_w4(f.rows, kExperts);
    p.dst_ids = scatter.ptr;
    p.w_mxfp4 = true;
    p.dst = out.ptr;
    p.ld_dst = n;

    auto launch = [&](bool wmma) {
        p.prefer_w4_wmma = wmma;
        if (wmma) {
            require(w4::try_run_w4_wmma(p, nullptr), "expected a gfx1101 WMMA launch, not scalar fallback");
        } else {
            require(!w4::try_run_w4_wmma(p, nullptr), "scalar control unexpectedly selected WMMA");
            mx::run(p, nullptr);
        }
        ck(cudaGetLastError());
    };
    out.poison();
    launch(false);
    const auto scalar = out.get();
    out.poison();
    launch(true);
    const auto wmma = out.get();
    Error raw, cpu_scalar, cpu_wmma;
    for (size_t i = 0; i < wmma.size(); ++i) raw.add(wmma[i], scalar[i]);
    const std::vector<int> probe_rows = extreme ? std::vector{0} : std::vector{0, 15, 16, 95, 96, 102, 103, 120};
    for (int row : probe_rows) for (int col : {0, 14, 15, 16, 31, 32, n - 1}) {
        const double ref = f.dot(row, col);
        const size_t idx = (size_t)f.scatter[row] * n + col;
        cpu_scalar.add(scalar[idx], ref);
        cpu_wmma.add(wmma[idx], ref);
    }
    std::printf("W4A8 N=%d K=%d R=%d%s\n", n, k, f.rows, extreme ? " extreme paired scales" : "");
    raw.report("FP32 WMMA vs scalar");
    cpu_scalar.report("FP32 scalar vs double");
    cpu_wmma.report("FP32 WMMA vs double");
    require(raw.l2() < 2e-5 && cpu_scalar.max_rel < 1e-3 && cpu_wmma.max_rel < 1e-3, "FP32 parity");
    if (extreme) {
        // The deliberately tiny term is exactly representable but would pass the general relative tolerance alone.
        require(cpu_scalar.max_abs == 0.0 && cpu_wmma.max_abs == 0.0, "extreme paired scales lost an exact term");
        return;
    }

    // The same expert-2 row, relocated from a partial final tile into a one-row batch. Also cover base+stride
    // storage and the normal dispatcher (the preceding direct WMMA arm cannot silently run scalar).
    Device<int32_t> one_bounds({0, 0, 0, 1}), one_off(kExperts + 1), one_gather(std::vector{f.gather.back()});
    Device<float> one(n);
    one.poison();
    auto q = p;
    q.blobs = nullptr;
    q.base = weights.ptr;
    q.stride = f.stride;
    q.bounds = one_bounds.ptr;
    q.blk_off = one_off.ptr;
    q.blocks = mx::max_blocks_w4(1, kExperts);
    q.ids = one_gather.ptr;
    q.dst_ids = nullptr;
    q.dst = one.ptr;
    mx::plan_blocks_w4(q.bounds, q.n, one_off.ptr, nullptr);
    mx::run(q, nullptr);
    ck(cudaGetLastError());
    const auto relocated = one.get();
    require(std::memcmp(relocated.data(), wmma.data() + (size_t)f.scatter.back() * n, n * sizeof(float)) == 0,
            "FP32 row changed with batch width or tile position");

    if (!up) return;
    p.dst = nullptr;
    p.ld_dst = 0;
    p.dst_ids = nullptr;
    p.relu2_act = qout.ptr;
    p.relu2_rows = f.rows;
    p.relu2_cap = kCap;
    qout.poison();
    launch(false);
    const auto sq_scalar = qout.get();
    qout.poison();
    launch(true);
    const auto sq_wmma = qout.get();
    const size_t qscale = scale_offset(f.rows, n);
    Error fused, fused_scalar_cpu, fused_wmma_cpu;
    for (int row = 0; row < f.rows; ++row) for (int col = 0; col < n; ++col)
        fused.add(read_mx(sq_wmma, qscale, n, row, col), read_mx(sq_scalar, qscale, n, row, col));
    for (int row : probe_rows) for (int col : {0, 14, 15, 16, 31, 32, n - 1}) {
        const double v = std::max(kCap * std::tanh(f.dot(row, col) / kCap), 0.0);
        const double ref = v * v;
        fused_scalar_cpu.add(read_mx(sq_scalar, qscale, n, row, col), ref);
        fused_wmma_cpu.add(read_mx(sq_wmma, qscale, n, row, col), ref);
    }
    fused.report("ReLU2+MXFP8 WMMA vs scalar");
    fused_scalar_cpu.report("ReLU2+MXFP8 scalar vs double before output rounding");
    fused_wmma_cpu.report("ReLU2+MXFP8 WMMA vs double before output rounding");
    require(fused.l2() < 1e-3 && fused_scalar_cpu.max_rel < 0.07 && fused_wmma_cpu.max_rel < 0.07, "fused parity");

    Device<uint8_t> one_q(mx::act_bytes(1, n));
    one_q.poison();
    q.dst = nullptr;
    q.ld_dst = 0;
    q.relu2_act = one_q.ptr;
    q.relu2_rows = 1;
    q.relu2_cap = kCap;
    require(w4::try_run_w4_wmma(q, nullptr), "expected WMMA for the relocated fused row");
    ck(cudaGetLastError());
    const auto one_sq = one_q.get();
    require(std::memcmp(one_sq.data(), sq_wmma.data() + (size_t)(f.rows - 1) * n, n) == 0 &&
            std::memcmp(one_sq.data() + scale_offset(1, n), sq_wmma.data() + qscale + (size_t)(f.rows - 1) * (n / 32),
                        n / 32) == 0,
            "fused encodings changed with batch width or tile position");
}
}  // namespace

int main() try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("no GPU device: skipped");
        return 77;
    }
    int device = 0;
    cudaDeviceProp prop{};
    ck(cudaGetDevice(&device));
    ck(cudaGetDeviceProperties(&prop, device));
    if (!w4::is_gfx1101_arch(prop.gcnArchName)) {
        std::puts("current GPU is not gfx1101: skipped");
        return 77;
    }
    exercise(4096, 768, true, false);
    exercise(768, 4096, false, false);
    exercise(4096, 768, true, true);
    std::puts("W4A8 parity passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "W4A8 parity failed: %s\n", e.what());
    return 1;
}
