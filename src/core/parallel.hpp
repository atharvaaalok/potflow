// A small persistent thread pool with dynamic chunk scheduling.
//
// potflow uses its own pool rather than OpenMP so that Python wheels carry no OpenMP runtime, which
// would clash with the copies NumPy, PyTorch and others load into the same process.
#pragma once

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace potflow::detail {

// Number of worker threads (including the caller). Set with set_num_threads or the
// POTFLOW_NUM_THREADS environment variable; defaults to the hardware concurrency.
int num_threads();
void set_num_threads(int n);

// Calls body(begin, end) over [0, n) in chunks of about `grain` items, on all threads. Calls made
// from inside a running parallel region run serially on the calling thread.
void parallel_chunks(std::size_t n, std::size_t grain, void (*body)(void*, std::size_t, std::size_t),
                     void* context);

template <class F>
void parallel_for_chunks(std::size_t n, std::size_t grain, F&& f) {
    parallel_chunks(
        n, grain,
        [](void* c, std::size_t b, std::size_t e) { (*static_cast<std::remove_reference_t<F>*>(c))(b, e); },
        &f);
}

// Calls f(i) for every i in [0, n), in parallel.
template <class F>
void parallel_for(std::size_t n, F&& f) {
    const std::size_t grain = std::max<std::size_t>(1, n / (static_cast<std::size_t>(num_threads()) * 16));
    parallel_for_chunks(n, grain, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) {
            f(i);
        }
    });
}

}  // namespace potflow::detail
