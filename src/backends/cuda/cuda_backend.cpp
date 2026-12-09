// The CUDA backend: the shared kernels on NVIDIA GPUs through the CUDA driver API.
//
// The driver library (libcuda.so.1, installed with every NVIDIA driver) is opened at run time, so
// the library neither links CUDA nor needs it to load: machines without an NVIDIA GPU simply have
// no CUDA backend. The kernels are embedded as PTX and compiled by the driver for the GPU at hand
// (cached by the driver after the first run).
#include <dlfcn.h>

#include <algorithm>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "backends/panel_data.hpp"
#include "backends/treecode.hpp"
#include "core/backend.hpp"

namespace potflow::detail {
namespace {

// The kernels: a fat binary holding PTX and machine code for the GPUs the build chose.
alignas(8) const unsigned char kImage[] = {
#include "cuda_image.inc"
};
    ;

constexpr int kMaxK = 6;
constexpr std::size_t kGroup = 256;  // threads per block, as in kernels.cu

struct Params {
    std::uint32_t n, npad, strips, m;
    float dir[3];
};

// The few driver API types and constants used here, as declared in cuda.h.
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;
constexpr int kAttrMultiprocessors = 16;  // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
constexpr int kAttrThreadsPerSm = 39;     // CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR
constexpr int kJitErrorLog = 5;           // CU_JIT_ERROR_LOG_BUFFER
constexpr int kJitErrorLogSize = 6;       // CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES

// The driver API entry points, looked up in libcuda at run time.
struct Driver {
    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGetCount)(int*);
    CUresult (*cuDeviceGet)(CUdevice*, int);
    CUresult (*cuDeviceGetName)(char*, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**);
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (*cuMemAlloc)(CUdeviceptr*, std::size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemAllocHost)(void**, std::size_t);
    CUresult (*cuMemFreeHost)(void*);
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, std::size_t);
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, std::size_t);
    CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, std::size_t);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned,
                               unsigned, unsigned, CUstream, void**, void**);
    CUresult (*cuGetErrorString)(CUresult, const char**);

    // Empty when every symbol was found, else what is missing.
    std::string load(void* lib) {
        std::string missing;
        auto get = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name));
            if (fn == nullptr) {
                missing += std::string(missing.empty() ? "" : ", ") + name;
            }
        };
        get(cuInit, "cuInit");
        get(cuDeviceGetCount, "cuDeviceGetCount");
        get(cuDeviceGet, "cuDeviceGet");
        get(cuDeviceGetName, "cuDeviceGetName");
        get(cuDeviceGetAttribute, "cuDeviceGetAttribute");
        get(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
        get(cuCtxSetCurrent, "cuCtxSetCurrent");
        get(cuModuleLoadDataEx, "cuModuleLoadDataEx");
        get(cuModuleGetFunction, "cuModuleGetFunction");
        get(cuMemAlloc, "cuMemAlloc_v2");
        get(cuMemFree, "cuMemFree_v2");
        get(cuMemAllocHost, "cuMemAllocHost_v2");
        get(cuMemFreeHost, "cuMemFreeHost");
        get(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
        get(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
        get(cuMemsetD8, "cuMemsetD8_v2");
        get(cuLaunchKernel, "cuLaunchKernel");
        get(cuGetErrorString, "cuGetErrorString");
        return missing;
    }
};

// The driver, one GPU's primary context and the loaded kernels, set up once per process.
struct Device {
    Driver api{};
    CUcontext ctx = nullptr;
    CUfunction apply[kMaxK + 1] = {};
    CUfunction source[kMaxK + 1] = {};
    CUfunction apply_tree[kMaxK + 1] = {};
    CUfunction source_tree[kMaxK + 1] = {};
    CUfunction leaf_moments = nullptr, shift_moments = nullptr;
    CUfunction velocity = nullptr;
    std::string name;
    std::size_t threads = 0;  // resident threads the GPU can hold
    std::string error;

    Device() {
        void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (lib == nullptr) {
            error = "no NVIDIA driver (libcuda.so.1 not found)";
            return;
        }
        if (std::string missing = api.load(lib); !missing.empty()) {
            error = "the NVIDIA driver is too old (missing " + missing + ")";
            return;
        }
        int count = 0;
        if (api.cuInit(0) != 0 || api.cuDeviceGetCount(&count) != 0 || count == 0) {
            error = "no usable NVIDIA GPU";
            return;
        }
        int ordinal = 0;
        if (const char* env = std::getenv("POTFLOW_CUDA_DEVICE")) {
            ordinal = std::atoi(env);
        }
        CUdevice dev = 0;
        char buf[256] = {};
        int sms = 0, per_sm = 0;
        if (api.cuDeviceGet(&dev, ordinal) != 0 || api.cuDeviceGetName(buf, sizeof buf, dev) != 0 ||
            api.cuDeviceGetAttribute(&sms, kAttrMultiprocessors, dev) != 0 ||
            api.cuDeviceGetAttribute(&per_sm, kAttrThreadsPerSm, dev) != 0 ||
            api.cuDevicePrimaryCtxRetain(&ctx, dev) != 0 || api.cuCtxSetCurrent(ctx) != 0) {
            error = "could not open NVIDIA GPU " + std::to_string(ordinal);
            return;
        }
        name = buf;
        threads = static_cast<std::size_t>(sms) * static_cast<std::size_t>(per_sm);

        // Machine code if the image has it for this GPU, else the driver compiles the PTX (and
        // caches the result across runs).
        std::vector<char> log(8192, '\0');
        int opts[] = {kJitErrorLog, kJitErrorLogSize};
        void* vals[] = {log.data(), reinterpret_cast<void*>(log.size())};
        CUmodule mod = nullptr;
        if (const CUresult r = api.cuModuleLoadDataEx(&mod, kImage, 2, opts, vals); r != 0) {
            error = "the CUDA kernels failed to compile for " + name + " (" + message(r) +
                    "): " + log.data();
            return;
        }
        for (int k = 1; k <= kMaxK; ++k) {
            const std::string kk = std::to_string(k);
            if (api.cuModuleGetFunction(&apply[k], mod, ("pf_apply" + kk).c_str()) != 0 ||
                api.cuModuleGetFunction(&source[k], mod, ("pf_source" + kk).c_str()) != 0 ||
                api.cuModuleGetFunction(&apply_tree[k], mod, ("pf_apply_tree" + kk).c_str()) !=
                    0 ||
                api.cuModuleGetFunction(&source_tree[k], mod, ("pf_source_tree" + kk).c_str()) !=
                    0) {
                error = "CUDA kernel missing";
                return;
            }
        }
        if (api.cuModuleGetFunction(&velocity, mod, "pf_velocity") != 0 ||
            api.cuModuleGetFunction(&leaf_moments, mod, "pf_leaf_moments") != 0 ||
            api.cuModuleGetFunction(&shift_moments, mod, "pf_shift_moments") != 0) {
            error = "CUDA kernel missing";
        }
    }

    [[nodiscard]] bool ok() const { return error.empty(); }

    [[nodiscard]] std::string message(CUresult r) const {
        const char* s = nullptr;
        api.cuGetErrorString(r, &s);
        return s != nullptr ? s : "CUDA error " + std::to_string(r);
    }

    void check(CUresult r, const char* what) const {
        if (r != 0) {
            throw std::runtime_error(std::string("potflow: CUDA ") + what +
                                     " failed: " + message(r));
        }
    }

    static Device& get() {
        static Device d;
        return d;
    }
};

// Device memory that grows on demand.
class DeviceBuffer {
public:
    explicit DeviceBuffer(Device& dev) : dev_(&dev) {}
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        if (ptr_ != 0) {
            dev_->api.cuMemFree(ptr_);
        }
    }

    CUdeviceptr ensure(std::size_t bytes) {
        bytes = std::max<std::size_t>(bytes, 16);
        if (bytes > size_) {
            if (ptr_ != 0) {
                dev_->api.cuMemFree(ptr_);
                ptr_ = 0;
                size_ = 0;
            }
            dev_->check(dev_->api.cuMemAlloc(&ptr_, bytes), "memory allocation");
            size_ = bytes;
        }
        return ptr_;
    }
    CUdeviceptr upload(const void* data, std::size_t bytes) {
        ensure(bytes);
        if (bytes > 0) {
            dev_->check(dev_->api.cuMemcpyHtoD(ptr_, data, bytes), "upload");
        }
        return ptr_;
    }
    [[nodiscard]] CUdeviceptr get() const { return ptr_; }
    [[nodiscard]] std::size_t size() const { return size_; }

private:
    Device* dev_;
    CUdeviceptr ptr_ = 0;
    std::size_t size_ = 0;
};

// Page-locked host memory (fast transfers) that grows on demand.
template <class T>
class HostBuffer {
public:
    explicit HostBuffer(Device& dev) : dev_(&dev) {}
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
    ~HostBuffer() {
        if (ptr_ != nullptr) {
            dev_->api.cuMemFreeHost(ptr_);
        }
    }

    T* ensure(std::size_t count) {
        count = std::max<std::size_t>(count, 1);
        if (count > count_) {
            if (ptr_ != nullptr) {
                dev_->api.cuMemFreeHost(ptr_);
                ptr_ = nullptr;
                count_ = 0;
            }
            void* p = nullptr;
            dev_->check(dev_->api.cuMemAllocHost(&p, count * sizeof(T)), "host allocation");
            ptr_ = static_cast<T*>(p);
            count_ = count;
        }
        return ptr_;
    }

private:
    Device* dev_;
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

// The treecode's arguments, as kernels.cu declares them.
struct TreeArgs {
    CUdeviceptr centre, far_offset, far, near_offset, near, moments;
    std::uint32_t nodes;
};

class CudaBackend final : public Backend {
public:
    // The treecode pays off from about this many panels (L40S, solves: 1.3 times as fast at 37k
    // panels, 1.5 at 129k, 2.4 at 329k the first time, 1.8, 2.2 and 4.0 again; the host's set-up
    // of the treecode about cancels its gain below 30k).
    static constexpr std::size_t kTreeMinPanels = 30000;
    static constexpr std::size_t kTreeSplits = 16;

    CudaBackend(const Geometry& g, const BackendOptions& options, Device& dev)
        : dev_(dev), d_(make_panel_data(g, options.far_field_ratio, kGroup)), panels_(dev),
          tx_(dev), ty_(dev), tz_(dev), strips_(dev), s_(dev), sw_(dev), sigma_(dev), points_(dev),
          out_(dev), centre_(dev), far_offset_(dev), far_(dev), near_offset_(dev), near_(dev),
          area_(dev), moments_(dev), basis_(dev), leaves_(dev), leaf_range_(dev), left_(dev),
          right_(dev), level_(dev), hs_(dev), hsw_(dev), hout_(dev) {
        // Small problems split each target's panel sum over several blocks, so that the GPU has
        // about twice the threads it can hold resident.
        splits_ = std::clamp<std::size_t>(2 * dev.threads / d_.npad, 1,
                                          std::max<std::size_t>(1, d_.n / kGroup));
        set_current();
        panels_.upload(d_.panels.data(), d_.panels.size() * sizeof(PanelRecord));
        tx_.upload(d_.tx.data(), d_.npad * sizeof(float));
        ty_.upload(d_.ty.data(), d_.npad * sizeof(float));
        tz_.upload(d_.tz.data(), d_.npad * sizeof(float));
        strips_.upload(d_.strips.data(), d_.strips.size() * sizeof(StripRecord));
        params_.n = static_cast<std::uint32_t>(d_.n);
        params_.npad = static_cast<std::uint32_t>(d_.npad);
        params_.strips = static_cast<std::uint32_t>(d_.strips.size());
        std::memcpy(params_.dir, d_.dir, sizeof(params_.dir));
        if (const double theta = tree_theta_for(options, d_.n, kTreeMinPanels); theta > 0) {
            tree_ = std::make_unique<TreeCode>(make_treecode(d_, theta));
            const TreeCode& t = *tree_;
            tree_args_.centre = centre_.upload(t.center.data(), t.center.size() * sizeof(float));
            tree_args_.far_offset = far_offset_.upload(t.far_offset.data(),
                                                       t.far_offset.size() * sizeof(std::uint32_t));
            tree_args_.far = far_.upload(t.far.data(), t.far.size() * sizeof(std::uint32_t));
            tree_args_.near_offset = near_offset_.upload(
                t.near_offset.data(), t.near_offset.size() * sizeof(std::uint32_t));
            tree_args_.near = near_.upload(t.near.data(), t.near.size() * sizeof(std::uint32_t));
            area_.upload(d_.area.data(), d_.area.size() * sizeof(float));
            basis_.upload(t.basis.data(), t.basis.size() * sizeof(float));
            leaves_.upload(t.leaves.data(), t.leaves.size() * sizeof(std::uint32_t));
            leaf_range_.upload(t.leaf_range.data(), t.leaf_range.size() * sizeof(std::uint32_t));
            left_.upload(t.left.data(), t.left.size() * sizeof(std::int32_t));
            right_.upload(t.right.data(), t.right.size() * sizeof(std::int32_t));
            level_.upload(t.level.data(), t.level.size() * sizeof(std::uint32_t));
            tree_args_.nodes = static_cast<std::uint32_t>(t.nodes);
            // Each group's lists are split over several warps, which keeps the GPU full and evens
            // out the groups' unequal work (L40S, 129k panels: 7.6 ms unsplit, 2.6 in 16 splits;
            // 37k: 3.6 and 0.8).
            tree_splits_ = kTreeSplits;
        }
    }

    [[nodiscard]] std::string name() const override {
        return "cuda-" + dev_.name + (tree_ ? "-tree" : "");
    }

    void apply(const double* mu, double* y, int k) override {
        const std::lock_guard lock(mutex_);
        set_current();
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const auto off = static_cast<std::size_t>(done) * d_.n;
            const std::size_t count = static_cast<std::size_t>(kk) * d_.n;
            float* s = hs_.ensure(count);
            gather_sorted(d_, mu + off, kk, s);
            const std::size_t nsw = static_cast<std::size_t>(kk) * d_.strips.size();
            float* sw = hsw_.ensure(nsw);
            strip_strengths(d_, s, kk, sw);
            CUdeviceptr ds = s_.upload(s, count * sizeof(float));
            CUdeviceptr dsw = sw_.upload(sw, nsw * sizeof(float));
            CUdeviceptr dp = panels_.get(), dx = tx_.get(), dy = ty_.get(), dz = tz_.get();
            CUdeviceptr dst = strips_.get();
            CUdeviceptr dout = out_.ensure(out_count(kk) * sizeof(double));
            if (tree_) {
                compute_moments(ds, kk, true);
                void* args[] = {&dp,  &dx,   &dy,      &dz,         &ds,
                                &dst, &dsw,  &dout,    &params_, &tree_args_};
                launch(dev_.apply_tree[kk], args, tree_splits_);
            } else {
                void* args[] = {&dp, &dx, &dy, &dz, &ds, &dst, &dsw, &dout, &params_};
                launch(dev_.apply[kk], args, splits_);
            }
            scatter(kk, y + off);
        }
    }

    void source(const double* sigma, double* b, int k) override {
        const std::lock_guard lock(mutex_);
        set_current();
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const auto off = static_cast<std::size_t>(done) * d_.n;
            const std::size_t count = static_cast<std::size_t>(kk) * d_.n;
            float* s = hs_.ensure(count);
            gather_sorted(d_, sigma + off, kk, s);
            CUdeviceptr ds = s_.upload(s, count * sizeof(float));
            CUdeviceptr dp = panels_.get(), dx = tx_.get(), dy = ty_.get(), dz = tz_.get();
            CUdeviceptr dout = out_.ensure(out_count(kk) * sizeof(double));
            if (tree_) {
                compute_moments(ds, kk, false);
                CUdeviceptr da = area_.get();
                void* args[] = {&dp, &dx, &dy, &dz, &ds, &da, &dout, &params_, &tree_args_};
                launch(dev_.source_tree[kk], args, tree_splits_);
            } else {
                void* args[] = {&dp, &dx, &dy, &dz, &ds, &dout, &params_};
                launch(dev_.source[kk], args, splits_);
            }
            scatter(kk, b + off);
        }
    }

    void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                  Vec3d* grad) override {
        if (m == 0) {
            return;
        }
        const std::lock_guard lock(mutex_);
        set_current();
        std::vector<float> p(3 * m);
        for (std::size_t i = 0; i < m; ++i) {
            p[3 * i] = static_cast<float>(points[i].x);
            p[3 * i + 1] = static_cast<float>(points[i].y);
            p[3 * i + 2] = static_cast<float>(points[i].z);
        }
        std::vector<float> s(d_.n), sw(d_.strips.size()), sg(d_.n);
        gather_sorted(d_, mu, 1, s.data());
        strip_strengths(d_, s.data(), 1, sw.data());
        gather_sorted(d_, sigma, 1, sg.data());
        CUdeviceptr dp = panels_.get(), dst = strips_.get();
        CUdeviceptr dpts = points_.upload(p.data(), p.size() * sizeof(float));
        CUdeviceptr dmu = s_.upload(s.data(), s.size() * sizeof(float));
        CUdeviceptr dsg = sigma_.upload(sg.data(), sg.size() * sizeof(float));
        CUdeviceptr dsw = sw_.upload(sw.data(), sw.size() * sizeof(float));
        CUdeviceptr dout = out_.ensure(3 * m * sizeof(double));
        Params prm = params_;
        prm.m = static_cast<std::uint32_t>(m);
        void* args[] = {&dp, &dpts, &dmu, &dsg, &dsw, &dst, &dout, &prm};
        const auto blocks = static_cast<unsigned>((m + kGroup - 1) / kGroup);
        dev_.check(dev_.api.cuLaunchKernel(dev_.velocity, blocks, 1, 1, kGroup, 1, 1, 0, nullptr,
                                           args, nullptr),
                   "launch");
        std::vector<double> g(3 * m);
        dev_.check(dev_.api.cuMemcpyDtoH(g.data(), dout, g.size() * sizeof(double)), "download");
        for (std::size_t i = 0; i < m; ++i) {
            grad[i] = {g[3 * i], g[3 * i + 1], g[3 * i + 2]};
        }
    }

private:
    void set_current() const { dev_.check(dev_.api.cuCtxSetCurrent(dev_.ctx), "context"); }

    [[nodiscard]] std::size_t out_count(int k) const {
        return static_cast<std::size_t>(k) * d_.npad;
    }

    // Runs a kernel over npad targets x splits, adding into the zeroed output; the download that
    // follows waits for it.
    void launch(CUfunction f, void** args, std::size_t splits) {
        dev_.check(dev_.api.cuMemsetD8(out_.get(), 0, out_.size()), "memset");
        dev_.check(dev_.api.cuLaunchKernel(f, static_cast<unsigned>(d_.npad / kGroup),
                                           static_cast<unsigned>(splits), 1, kGroup, 1, 1, 0,
                                           nullptr, args, nullptr),
                   "launch");
    }

    // The treecode's moments of the k strength vectors s (sorted, on the GPU): the leaves from
    // their panels, then the other nodes a level at a time from the deepest.
    void compute_moments(CUdeviceptr s, int k, bool doublet) {
        const TreeCode& t = *tree_;
        auto blocks = [](std::size_t threads) {
            return static_cast<unsigned>((threads + kGroup - 1) / kGroup);
        };
        tree_args_.moments =
            moments_.ensure(static_cast<std::size_t>(k) * t.nodes * kTreeTerms * sizeof(float));
        CUdeviceptr leaves = leaves_.get(), range = leaf_range_.get(), basis = basis_.get();
        CUdeviceptr panels = panels_.get(), area = area_.get(), mom = tree_args_.moments;
        auto count = static_cast<std::uint32_t>(t.leaves.size());
        auto n = static_cast<std::uint32_t>(d_.n), nodes = static_cast<std::uint32_t>(t.nodes);
        auto kk = static_cast<std::uint32_t>(k), dbl = static_cast<std::uint32_t>(doublet);
        void* leaf_args[] = {&leaves, &range, &basis, &panels, &area, &s, &mom, &count, &n,
                             &nodes,  &kk,    &dbl};
        dev_.check(dev_.api.cuLaunchKernel(dev_.leaf_moments, blocks(count * kk), 1, 1, kGroup, 1,
                                           1, 0, nullptr, leaf_args, nullptr),
                   "launch");
        CUdeviceptr left = left_.get(), right = right_.get(), centre = tree_args_.centre;
        for (std::size_t lv = 0; lv + 1 < t.level_offset.size(); ++lv) {
            CUdeviceptr level = level_.get() + t.level_offset[lv] * sizeof(std::uint32_t);
            auto c = static_cast<std::uint32_t>(t.level_offset[lv + 1] - t.level_offset[lv]);
            void* args[] = {&level, &left, &right, &centre, &mom, &c, &nodes, &kk};
            dev_.check(dev_.api.cuLaunchKernel(dev_.shift_moments, blocks(c * kk), 1, 1, kGroup,
                                               1, 1, 0, nullptr, args, nullptr),
                       "launch");
        }
    }

    // y (k x n, original order) <- the results (k x npad, sorted).
    void scatter(int k, double* y) {
        const std::size_t count = out_count(k);
        double* o = hout_.ensure(count);
        dev_.check(dev_.api.cuMemcpyDtoH(o, out_.get(), count * sizeof(double)), "download");
        for (std::size_t c = 0; c < static_cast<std::size_t>(k); ++c) {
            const double* oc = o + c * d_.npad;
            double* yc = y + c * d_.n;
            for (std::size_t s = 0; s < d_.n; ++s) {
                yc[d_.order[s]] = oc[s];
            }
        }
    }

    Device& dev_;
    PanelData d_;
    std::size_t splits_ = 1, tree_splits_ = 1;
    Params params_{};
    DeviceBuffer panels_, tx_, ty_, tz_, strips_, s_, sw_, sigma_, points_, out_;
    std::unique_ptr<TreeCode> tree_;
    TreeArgs tree_args_{};
    DeviceBuffer centre_, far_offset_, far_, near_offset_, near_, area_, moments_;
    DeviceBuffer basis_, leaves_, leaf_range_, left_, right_, level_;
    HostBuffer<float> hs_, hsw_;
    HostBuffer<double> hout_;
    std::mutex mutex_;  // one operation at a time: the buffers are shared
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend(const Geometry& geometry, const BackendOptions& options,
                                           std::string* why_not) {
    Device& dev = Device::get();  // initialised once, thread-safely
    if (!dev.ok()) {
        if (why_not != nullptr) {
            *why_not = dev.error;
        }
        return nullptr;
    }
    return std::make_unique<CudaBackend>(geometry, options, dev);
}

}  // namespace potflow::detail
