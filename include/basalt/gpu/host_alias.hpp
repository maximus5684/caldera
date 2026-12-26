// include/basalt/gpu/host_alias.hpp - HIP on Windows: keep the card's addresses of registered RAM out of host use.
//
// hipHostRegister enters the RAM under two addresses in HIP's lookup: the host's and the card's. On Windows the card's
// address is not reserved in this process, so a thread's stack or a heap block may later be laid on the very same
// number. HIP then takes a copy from (or to) that stack for one from the registered RAM: it does not wait, reports
// success, and moves the wrong bytes.
//
// Registering therefore reserves the card's range in the host's address space at once. What was already in use there
// is kept in a list, and copies from or to it go through a pinned buffer. BASALT_HIP_HOST_ALIAS=0 leaves both off.
#ifndef BASALT_GPU_HOST_ALIAS_HPP
#define BASALT_GPU_HOST_ALIAS_HPP

#include "basalt/platform/memory.hpp"

#if BASALT_PLATFORM_WINDOWS && defined(BASALT_BACKEND_HIP)

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace basalt::gpu {

class HostAlias {
public:
    struct Stats {
        uint64_t ranges = 0, bytes = 0, lo = 0, hi = 0;   // card addresses of registered RAM
        uint64_t taken = 0;                                // 64-KiB pieces already used by the host
        uint64_t rerouted = 0;                             // copies rerouted through a pinned buffer
    };

    static HostAlias& get() {
        static HostAlias* one = new HostAlias;   // never destroyed: threads may still unregister at exit
        return *one;
    }

    void added(void* host, size_t bytes) {
        void* d = nullptr;
        if (hipHostGetDevicePointer(&d, host, 0) != hipSuccess || d == nullptr || d == host) return;
        Range r;
        r.lo = (uint64_t) d & ~(kPiece - 1);
        r.hi = ((uint64_t) d + bytes + kPiece - 1) & ~(kPiece - 1);
        std::lock_guard<std::mutex> g(mu_);
        if (on_) reserve(r.lo, r.hi, r);
        ranges_[host] = std::move(r);
    }

    void removed(void* host) {
        std::lock_guard<std::mutex> g(mu_);
        const auto it = ranges_.find(host);
        if (it == ranges_.end()) return;
        for (void* p : it->second.held) basalt::platform::release_noaccess(p);
        taken_.fetch_sub(it->second.taken.size());
        ranges_.erase(it);
    }

    // Whether host memory [p, p + n) shares its address with a card address of registered RAM.
    bool shares(const void* p, size_t n) const {
        const uint64_t a = (uint64_t) p, b = a + (n ? n : 1);
        std::lock_guard<std::mutex> g(mu_);
        for (const auto& [host, r] : ranges_)
            if (a < r.hi && b > r.lo) return true;
        return false;
    }

    // Only pieces the host held before they could be reserved, normally none at all.
    bool reroute(const void* p, size_t n) const {
        if (taken_.load(std::memory_order_acquire) == 0) return false;
        const uint64_t a = (uint64_t) p, b = a + (n ? n : 1);
        std::lock_guard<std::mutex> g(mu_);
        for (const auto& [host, r] : ranges_)
            for (uint64_t t : r.taken)
                if (a < t + kPiece && b > t) return true;
        return false;
    }

    hipError_t copy(void* dst, const void* src, size_t n, hipMemcpyKind kind, hipStream_t st) {
        void* pin = nullptr;
        hipError_t e = hipHostMalloc(&pin, n, hipHostMallocDefault);
        if (e != hipSuccess) return e;
        const bool in = kind == hipMemcpyHostToDevice;
        if (in) std::memcpy(pin, src, n);
        e = hipMemcpyAsync(in ? dst : pin, in ? pin : src, n, kind, st);
        const hipError_t w = hipStreamSynchronize(st);
        if (e == hipSuccess) e = w;
        if (e == hipSuccess && !in) std::memcpy(dst, pin, n);
        (void) hipHostFree(pin);
        rerouted_.fetch_add(1);
        return e;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> g(mu_);
        Stats s;
        for (const auto& [host, r] : ranges_) {
            ++s.ranges;
            s.bytes += r.hi - r.lo;
            if (s.lo == 0 || r.lo < s.lo) s.lo = r.lo;
            if (r.hi > s.hi) s.hi = r.hi;
        }
        s.taken = taken_.load();
        s.rerouted = rerouted_.load();
        return s;
    }

    bool on() const { return on_; }

private:
    static constexpr uint64_t kPiece = 65536;   // Windows reserves in steps of 64 KiB
    struct Range {
        uint64_t lo = 0, hi = 0;
        std::vector<void*> held;
        std::vector<uint64_t> taken;
    };

    HostAlias() {
        const char* e = std::getenv("BASALT_HIP_HOST_ALIAS");
        on_ = !(e && std::strcmp(e, "0") == 0);
    }

    void reserve(uint64_t lo, uint64_t hi, Range& r) {
        if (lo >= hi) return;
        void* p = basalt::platform::reserve_noaccess((void*) lo, hi - lo);
        if (p == (void*) lo) {
            r.held.push_back(p);
            return;
        }
        if (p) basalt::platform::release_noaccess(p);
        if (hi - lo <= kPiece) {
            r.taken.push_back(lo);
            taken_.fetch_add(1, std::memory_order_release);
            return;
        }
        const uint64_t mid = lo + ((hi - lo) / 2 & ~(kPiece - 1));
        reserve(lo, mid, r);
        reserve(mid, hi, r);
    }

    mutable std::mutex mu_;
    std::map<void*, Range> ranges_;
    std::atomic<uint64_t> taken_{0}, rerouted_{0};
    bool on_ = true;
};

}  // namespace basalt::gpu

#endif  // BASALT_PLATFORM_WINDOWS && defined(BASALT_BACKEND_HIP)

#endif  // BASALT_GPU_HOST_ALIAS_HPP
