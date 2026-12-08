#include "core/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#endif

namespace potflow::detail {
namespace {

thread_local bool t_in_parallel = false;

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
        {
            std::lock_guard g(mutex_);
            body_ = body;
            context_ = context;
            n_ = n;
            grain_ = std::max<std::size_t>(1, grain);
            next_.store(0, std::memory_order_relaxed);
            pending_ = static_cast<int>(workers_.size());
            ++generation_;
        }
        wake_.notify_all();
        work();
        std::unique_lock g(mutex_);
        done_.wait(g, [&] { return pending_ == 0; });
    }

private:
    void start(int threads) {
        quit_ = false;
        for (int i = 1; i < threads; ++i) {
            workers_.emplace_back([this] { loop(); });
        }
    }

    void stop() {
        {
            std::lock_guard g(mutex_);
            quit_ = true;
            ++generation_;
        }
        wake_.notify_all();
        for (auto& t : workers_) {
            t.join();
        }
        workers_.clear();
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
            {
                std::unique_lock g(mutex_);
                wake_.wait(g, [&] { return generation_ != seen; });
                seen = generation_;
                if (quit_) {
                    return;
                }
            }
            work();
            std::lock_guard g(mutex_);
            if (--pending_ == 0) {
                done_.notify_one();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex run_mutex_, mutex_;
    std::condition_variable wake_, done_;
    std::uint64_t generation_ = 0;
    bool quit_ = false;
    int pending_ = 0;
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
