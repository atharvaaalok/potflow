#include "core/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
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
        pending_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
        publish();
        work();
        const auto finished = [&] { return pending_.load(std::memory_order_acquire) == 0; };
        if (!spin_until(finished)) {
            std::unique_lock g(mutex_);
            done_.wait(g, finished);
        }
    }

private:
    void start(int threads) {
        quit_ = false;
        for (int i = 1; i < threads; ++i) {
            workers_.emplace_back([this] { loop(); });
        }
    }

    void stop() {
        quit_ = true;
        publish();
        for (auto& t : workers_) {
            t.join();
        }
        workers_.clear();
    }

    // Starts the next generation: spinning workers see it at once, sleeping ones are woken. The
    // mutex orders the change before any worker's check-and-sleep.
    void publish() {
        {
            std::lock_guard g(mutex_);
            generation_.fetch_add(1, std::memory_order_release);
        }
        wake_.notify_all();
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

    void loop() {
#if defined(__APPLE__)
        // Ask for performance cores: these threads run the solver's compute-bound loops.
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        std::uint64_t seen = 0;
        for (;;) {
            const auto changed = [&] {
                return generation_.load(std::memory_order_acquire) != seen;
            };
            if (!spin_until(changed)) {
                std::unique_lock g(mutex_);
                wake_.wait(g, changed);
            }
            seen = generation_.load(std::memory_order_acquire);
            if (quit_) {
                return;
            }
            work();
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard g(mutex_);
                done_.notify_one();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex run_mutex_, mutex_;
    std::condition_variable wake_, done_;
    std::atomic<std::uint64_t> generation_{0};
    std::atomic<bool> quit_{false};
    std::atomic<int> pending_{0};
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
