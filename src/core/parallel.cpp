#include "core/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__APPLE__)
#include <pthread.h>
#include <sys/sysctl.h>
#endif

namespace potflow::detail {
namespace {

thread_local bool t_in_parallel = false;

void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

// Spins until done() for up to about kSpin, checking the clock every few hundred tries; returns
// whether done() came true. Parallel regions often follow one another within microseconds (the
// solver's vector operations), where waking threads through the kernel would cost more than the
// region itself.
template <class Done>
bool spin_until(Done done) {
    constexpr auto kSpin = std::chrono::microseconds(100);
    const auto stop = std::chrono::steady_clock::now() + kSpin;
    for (;;) {
        for (int i = 0; i < 256; ++i) {
            if (done()) {
                return true;
            }
            cpu_relax();
        }
        if (std::chrono::steady_clock::now() > stop) {
            return done();
        }
    }
}

// Each worker waits on its own flag, so a region wakes only the workers it has chunks for and
// waits only for them: a region of 8 tasks on 32 threads wakes 7 workers, not 31 through one lock
// (c7i.8xlarge, 129k-panel wing: the preconditioner's solves, regions of 1 to 8 tasks, ran slower on
// 32 threads than on 4). Waits spin first, then sleep on the flag (C++20 atomic wait: a futex on
// Linux, no mutex).
class Pool {
public:
    explicit Pool(int threads) { start(threads); }
    ~Pool() { stop(); }

    [[nodiscard]] int size() const { return static_cast<int>(workers_.size()) + 1; }

    void resize(int threads) {
        stop();
        start(threads);
    }

    void run(std::size_t n, std::size_t grain, void (*body)(void*, std::size_t, std::size_t),
             void* context) {
        std::unique_lock lock(run_mutex_);  // one parallel region at a time
        body_ = body;
        context_ = context;
        n_ = n;
        grain_ = std::max<std::size_t>(1, grain);
        next_.store(0, std::memory_order_relaxed);
        const std::size_t chunks = (n + grain_ - 1) / grain_;
        const auto helpers = static_cast<std::uint32_t>(std::min(workers_.size(), chunks - 1));
        pending_.store(helpers, std::memory_order_relaxed);
        for (std::uint32_t w = 0; w < helpers; ++w) {
            wake(w);
        }
        work();
        const auto finished = [&] { return pending_.load(std::memory_order_acquire) == 0; };
        if (!spin_until(finished)) {
            for (std::uint32_t left; (left = pending_.load(std::memory_order_acquire)) != 0;) {
                pending_.wait(left, std::memory_order_acquire);
            }
        }
    }

private:
    struct alignas(64) Flag {
        std::atomic<std::uint32_t> generation{0};
    };

    void start(int threads) {
        quit_ = false;
        const auto count = static_cast<std::size_t>(std::max(0, threads - 1));
        flags_ = std::make_unique<Flag[]>(count);
        for (std::size_t w = 0; w < count; ++w) {
            workers_.emplace_back([this, w] { loop(flags_[w].generation); });
        }
    }

    void stop() {
        quit_ = true;
        for (std::size_t w = 0; w < workers_.size(); ++w) {
            wake(w);
        }
        for (auto& t : workers_) {
            t.join();
        }
        workers_.clear();
    }

    void wake(std::size_t w) {
        flags_[w].generation.fetch_add(1, std::memory_order_release);
        flags_[w].generation.notify_one();
    }

    void work() {
        t_in_parallel = true;
        for (;;) {
            const std::size_t b = next_.fetch_add(grain_, std::memory_order_relaxed);
            if (b >= n_) {
                break;
            }
            body_(context_, b, std::min(n_, b + grain_));
        }
        t_in_parallel = false;
    }

    void loop(std::atomic<std::uint32_t>& generation) {
#if defined(__APPLE__)
        // Ask for performance cores: these threads run the solver's compute-bound loops.
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        std::uint32_t seen = 0;
        for (;;) {
            const auto changed = [&] {
                return generation.load(std::memory_order_acquire) != seen;
            };
            if (!spin_until(changed)) {
                generation.wait(seen, std::memory_order_acquire);
            }
            seen = generation.load(std::memory_order_acquire);
            if (quit_) {
                return;
            }
            work();
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                pending_.notify_one();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::unique_ptr<Flag[]> flags_;
    std::mutex run_mutex_;
    std::atomic<bool> quit_{false};
    std::atomic<std::uint32_t> pending_{0};
    void (*body_)(void*, std::size_t, std::size_t) = nullptr;
    void* context_ = nullptr;
    std::size_t n_ = 0, grain_ = 1;
    std::atomic<std::size_t> next_{0};
};

int default_threads() {
    if (const char* env = std::getenv("POTFLOW_NUM_THREADS")) {
        const int n = std::atoi(env);
        if (n > 0) {
            return n;
        }
    }
#if defined(__APPLE__)
    // Performance cores only: efficiency cores take chunks they finish last, and the regions wait
    // for them (M4 Max, 129k-panel wing: a Metal solve's host work 1.6 times as fast on 12 threads
    // as on 16).
    int performance = 0;
    std::size_t size = sizeof(performance);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &performance, &size, nullptr, 0) == 0 &&
        performance > 0) {
        return performance;
    }
#endif
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

Pool& pool() {
    static Pool p(default_threads());
    return p;
}

}  // namespace

int num_threads() { return pool().size(); }

void set_num_threads(int n) { pool().resize(std::max(1, n)); }

void parallel_chunks(std::size_t n, std::size_t grain,
                     void (*body)(void*, std::size_t, std::size_t), void* context) {
    if (n == 0) {
        return;
    }
    if (t_in_parallel || n <= grain || pool().size() == 1) {
        body(context, 0, n);
        return;
    }
    pool().run(n, grain, body, context);
}

}  // namespace potflow::detail
