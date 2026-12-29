// The CUDA backend: the shared kernels on NVIDIA GPUs through the CUDA driver API.
//
// The driver library (libcuda.so.1, installed with every NVIDIA driver) is opened at run time, so
// the library neither links CUDA nor needs it to load: machines without an NVIDIA GPU simply have
// no CUDA backend. The kernels are embedded as PTX and compiled by the driver for the GPU at hand
// (cached by the driver after the first run).
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "backends/blocks.hpp"
#include "backends/panel_data.hpp"
#include "backends/shape_terms.hpp"
#include "backends/treecode.hpp"
#include "core/backend.hpp"
#include "core/parallel.hpp"

namespace potflow::detail {
namespace {

// The kernels: a fat binary holding PTX and machine code for the GPUs the build chose.
alignas(8) const unsigned char kImage[] = {
#include "cuda_image.inc"
};
    ;

constexpr int kMaxK = 6;
constexpr std::size_t kGroup = 256;        // threads per block, as in kernels.cu
constexpr std::size_t kMaxNeumannSplits = 256;  // see CudaBackend::ranges
// The threads the dense kernels' splits aim at: about twice what the largest GPUs hold resident.
// A constant, not this GPU's count, so that every GPU splits the sums alike and rounds alike.
constexpr std::size_t kSplitThreads = std::size_t{1} << 19;
// The most the split sums' slots hold, in doubles (64 MB): larger launches go in batches of
// targets (CudaBackend::split_run). A batch's last wave leaves the GPU part idle (a 328,700-panel
// wing's repeat solve in two batches, 32 MB: 144.2 ms, against 142.4 in one).
constexpr std::size_t kSlotDoubles = std::size_t{1} << 23;
constexpr std::size_t kChunk = 8 * kGroup;  // elements per block in kernels.cu's reductions
constexpr int kMaxBasis = 64;              // GMRES's restart + 1, at most, as in kernels.cu
constexpr std::size_t kPanelWidth = 16;    // columns the block LU factors at a time, as there
// Sorting field points (kernels.cu's): partial bounding boxes, buckets of a pass of the radix
// sort, and keys a block counts and scatters.
constexpr std::size_t kBoxBlocks = 64, kDigits = 256, kSortTile = 8 * kGroup;
// The block LU's stage (kernels.cu's pf_block_lu) for blocks of s panels: the first panel's
// rows and U's rows beside it, each padded to a multiple of 4.
constexpr std::size_t lu_stage(std::size_t s) {
    const auto four = [](std::size_t x) { return (x + 3) / 4 * 4; };
    return (four(s) + four(s > kPanelWidth ? s - kPanelWidth : 0)) * kPanelWidth * sizeof(float);
}
static_assert(lu_stage(kBlockCap) + 256 <= 48 * 1024);

struct Params {
    std::uint32_t n, npad, strips, m;
    float dir[3];
    std::uint32_t first;  // the launch's first target (operators)
    std::uint64_t tlo;    // device pointer: the targets' rounding errors (float4)
    std::uint32_t rows;   // the launch's targets (operators: their splits' slots' stride)
};

// The few driver API types and constants used here, as declared in cuda.h.
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;
constexpr int kJitErrorLog = 5;           // CU_JIT_ERROR_LOG_BUFFER
constexpr int kJitErrorLogSize = 6;       // CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES

// The driver API entry points, looked up in libcuda at run time.
struct Driver {
    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGetCount)(int*);
    CUresult (*cuDeviceGet)(CUdevice*, int);
    CUresult (*cuDeviceGetName)(char*, int, CUdevice);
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

// The operator kernels for each right-hand side count k, in one version (kernels.cu).
struct Operators {
    CUfunction apply[kMaxK + 1] = {};
    CUfunction source[kMaxK + 1] = {};
    CUfunction apply_tree[kMaxK + 1] = {};
    CUfunction source_tree[kMaxK + 1] = {};
};
using Kernels = CUfunction (Operators::*)[kMaxK + 1];  // one operator, for each k

// The driver, one GPU's primary context and the loaded kernels, set up once per process.
struct Device {
    Driver api{};
    CUcontext ctx = nullptr;
    Operators plain, sheets;  // without and with Neumann rows
    CUfunction leaf_moments = nullptr, shift_moments = nullptr, strip_moments = nullptr;
    CUfunction velocity = nullptr, velocity_tree = nullptr, group_lists = nullptr;
    CUfunction points_box = nullptr, points_keys = nullptr, points_finish = nullptr;
    CUfunction sort_count = nullptr, sort_scan = nullptr, sort_scatter = nullptr;
    CUfunction block_assemble = nullptr, block_lu = nullptr, block_solve = nullptr;
    CUfunction to_float = nullptr, strip_strengths = nullptr, pair_omega = nullptr,
               finish = nullptr, add_potentials = nullptr;
    CUfunction gm_residual = nullptr, gm_dots = nullptr, gm_subtract = nullptr, gm_sum = nullptr;
    CUfunction gm_scale = nullptr, gm_update = nullptr;
    // The gradients' (adjoint.cu, shape.cu): the gathers in each version, then the others.
    struct Gradients {
        CUfunction far = nullptr, strip_far = nullptr, near = nullptr, near_source = nullptr,
                   strip_near = nullptr, dense = nullptr, dense_source = nullptr,
                   shape_targets = nullptr, shape_sources = nullptr, shape_strips = nullptr,
                   dense_shape = nullptr, far_ext = nullptr, strip_far_ext = nullptr;
    } plain_t, sheets_t;
    CUfunction push_t = nullptr, leaf_t = nullptr, strip_moments_t = nullptr, correct_t = nullptr,
               strip_strengths_t = nullptr, fold_t = nullptr, to_lambda = nullptr,
               block_solve_t = nullptr, block_gather_t = nullptr, chunk_sums = nullptr,
               split_sums = nullptr, leaf_shape = nullptr, target_terms = nullptr,
               centres_shape = nullptr;
    CUfunction field_count = nullptr, field_lists = nullptr, field_targets = nullptr,
               field_lows = nullptr, field_near_t = nullptr;  // field.cu's
    std::string name;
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
        if (api.cuDeviceGet(&dev, ordinal) != 0 || api.cuDeviceGetName(buf, sizeof buf, dev) != 0 ||
            api.cuDevicePrimaryCtxRetain(&ctx, dev) != 0 || api.cuCtxSetCurrent(ctx) != 0) {
            error = "could not open NVIDIA GPU " + std::to_string(ordinal);
            return;
        }
        name = buf;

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
        for (auto [ops, version] : {std::pair{&plain, ""}, std::pair{&sheets, "_sheets"}}) {
            for (int k = 1; k <= kMaxK; ++k) {
                const std::string kk = version + std::to_string(k);
                const std::pair<CUfunction*, std::string> kernels[] = {
                    {&ops->apply[k], "pf_apply" + kk},
                    {&ops->source[k], "pf_source" + kk},
                    {&ops->apply_tree[k], "pf_apply_tree" + kk},
                    {&ops->source_tree[k], "pf_source_tree" + kk},
                };
                for (const auto& [fn, kernel] : kernels) {
                    if (api.cuModuleGetFunction(fn, mod, kernel.c_str()) != 0) {
                        error = "CUDA kernel missing: " + kernel;
                        return;
                    }
                }
            }
        }
        for (auto [g, version] :
             {std::pair{&plain_t, std::string()}, std::pair{&sheets_t, std::string("_sheets")}}) {
            const std::pair<CUfunction*, std::string> kernels[] = {
                {&g->far, "pf_far_t" + version},
                {&g->strip_far, "pf_strip_far_t" + version},
                {&g->near, "pf_near_t" + version},
                {&g->near_source, "pf_near_source_t" + version},
                {&g->strip_near, "pf_strip_near_t" + version},
                {&g->dense, "pf_dense_t" + version},
                {&g->dense_source, "pf_dense_source_t" + version},
                {&g->shape_targets, "pf_shape_targets" + version},
                {&g->shape_sources, "pf_shape_sources" + version},
                {&g->shape_strips, "pf_shape_strips" + version},
                {&g->dense_shape, "pf_dense_shape_t" + version},
                {&g->far_ext, "pf_far_ext_t" + version},
                {&g->strip_far_ext, "pf_strip_far_ext_t" + version},
            };
            for (const auto& [fn, kernel] : kernels) {
                if (api.cuModuleGetFunction(fn, mod, kernel.c_str()) != 0) {
                    error = "CUDA kernel missing: " + kernel;
                    return;
                }
            }
        }
        const std::pair<CUfunction*, const char*> named[] = {
            {&velocity, "pf_velocity"},
            {&velocity_tree, "pf_velocity_tree"},
            {&group_lists, "pf_group_lists"},
            {&points_box, "pf_points_box"},
            {&points_keys, "pf_points_keys"},
            {&points_finish, "pf_points_finish"},
            {&sort_count, "pf_sort_count"},
            {&sort_scan, "pf_sort_scan"},
            {&sort_scatter, "pf_sort_scatter"},
            {&leaf_moments, "pf_leaf_moments"},
            {&shift_moments, "pf_shift_moments"},
            {&strip_moments, "pf_strip_moments"},
            {&block_assemble, "pf_block_assemble"},
            {&block_lu, "pf_block_lu"},
            {&block_solve, "pf_block_solve"},
            {&to_float, "pf_to_float"},
            {&strip_strengths, "pf_strip_strengths"},
            {&pair_omega, "pf_pair_omega"},
            {&finish, "pf_finish"},
            {&add_potentials, "pf_add_potentials"},
            {&gm_residual, "pf_gm_residual"},
            {&gm_dots, "pf_gm_dots"},
            {&gm_subtract, "pf_gm_subtract"},
            {&gm_sum, "pf_gm_sum"},
            {&gm_scale, "pf_gm_scale"},
            {&gm_update, "pf_gm_update"},
            {&push_t, "pf_push_t"},
            {&leaf_t, "pf_leaf_t"},
            {&strip_moments_t, "pf_strip_moments_t"},
            {&correct_t, "pf_correct_t"},
            {&strip_strengths_t, "pf_strip_strengths_t"},
            {&fold_t, "pf_fold_t"},
            {&to_lambda, "pf_to_lambda"},
            {&block_solve_t, "pf_block_solve_t"},
            {&block_gather_t, "pf_block_gather_t"},
            {&chunk_sums, "pf_chunk_sums"},
            {&split_sums, "pf_split_sums"},
            {&leaf_shape, "pf_leaf_shape"},
            {&centres_shape, "pf_centres_shape"},
            {&target_terms, "pf_target_terms"},
            {&field_count, "pf_field_count"},
            {&field_lists, "pf_field_lists"},
            {&field_targets, "pf_field_targets"},
            {&field_lows, "pf_field_lows"},
            {&field_near_t, "pf_field_near_t"},
        };
        for (const auto& [fn, kernel] : named) {
            if (api.cuModuleGetFunction(fn, mod, kernel) != 0) {
                error = std::string("CUDA kernel missing: ") + kernel;
                return;
            }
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
    template <class T>
    CUdeviceptr upload(const std::vector<T>& v) {
        return upload(v.data(), v.size() * sizeof(T));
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
    CUdeviceptr strip_centre, strip_lists, strip_moments;
    std::uint32_t strip_nodes, groups;
    float frame[9];
};

// The flow field's arguments, as kernels.cu declares them.
struct FieldArgs {
    CUdeviceptr points, order, part, centre, left, right, range, moments, area;
    std::uint32_t stride;
    float theta;
    CUdeviceptr strip_centre, strip_child, strip_range, strip_moments;
    std::uint32_t strip_nodes;
    float strip_theta;
    float frame[9];
};

// The interaction lists' arguments, as kernels.cu declares them.
struct ListArgs {
    CUdeviceptr tx, ty, tz, reach, start, centre, left, right, range, strip_centre, strip_child,
        strip_range, count, far_offset, far, near_offset, near, strip_lists;
    std::uint32_t targets, groups, strip_nodes, fill;
    float theta, sheet_theta, strip_theta;
    float e[3];
};

// The block preconditioner's arguments, as kernels.cu declares them.
struct BlockArgs {
    CUdeviceptr offset, panel, matrix, factors, perm;
};

// One vector of each active system, as kernels.cu's Vectors and ConstVectors.
struct Vectors {
    CUdeviceptr p[kMaxK] = {};
};

// The gradients' gathers' chunks and arguments, as adjoint.cu declares them.
struct Chunk {
    std::uint32_t item, begin, end, slot;
};
struct AdjointArgs {
    CUdeviceptr chunks, list;
    std::uint32_t count, dense;
    CUdeviceptr lambda, tx, ty, tz, qn, panels, area, range, centre, strips;
    float frame[9];
    CUdeviceptr out, mu, sigma, sw, top, slots, dslots, self;
};

// field.cu's FieldAdjoint.
struct FieldAdjoint {
    CUdeviceptr w, self, counts, offsets, lists, gt, gx;
    std::uint32_t rows;
};

class CudaKrylov;

class CudaBackend final : public Backend {
public:
    static constexpr std::size_t kTreeSplits = 16;

    CudaBackend(const Geometry& g, const BackendOptions& options, Device& dev)
        : dev_(dev), d_(make_panel_data(g, options.far_field_ratio, kGroup)), panels_(dev),
          tx_(dev), ty_(dev), tz_(dev), tlo_(dev), q_(dev), strips_(dev), s_(dev), sw_(dev),
          sigma_(dev), points_(dev), out_(dev), slots_(dev), unknown_(dev), fix_target_(dev),
          fix_col_(dev), fix_val_(dev), fix_panel_(dev), fix_row_(dev), fix_tval_(dev),
          beside_(dev), centre_(dev), far_offset_(dev), far_(dev), near_offset_(dev), near_(dev),
          area_(dev), moments_(dev), leaves_(dev), leaf_range_(dev), left_(dev), right_(dev),
          level_(dev), range_(dev), field_points_(dev), field_order_(dev), field_part_(dev),
          field_raw_(dev), field_box_(dev), field_key_(dev), field_key2_(dev), field_count_(dev),
          strip_upper_(dev), strip_lower_(dev), strip_centre_(dev), strip_lists_(dev),
          strip_child_(dev), strip_range_(dev), strip_table_offset_(dev), strip_table_(dev),
          strip_moments_(dev), hs_(dev), hsw_(dev), hout_(dev) {
        // Small problems split each target's panel sum over several blocks, so that the GPU has
        // about twice the threads it can hold resident (kSplitThreads).
        splits_ = std::clamp<std::size_t>(kSplitThreads / d_.npad, 1,
                                          std::max<std::size_t>(1, d_.n / kGroup));
        set_current();
        panels_.upload(d_.panels.data(), d_.panels.size() * sizeof(PanelRecord));
        // Every panel's target data: the blocks' rows take mirror images' too.
        const std::size_t targets = d_.tx.size();
        tx_.upload(d_.tx.data(), targets * sizeof(float));
        ty_.upload(d_.ty.data(), targets * sizeof(float));
        tz_.upload(d_.tz.data(), targets * sizeof(float));
        std::vector<float> tl(4 * targets, 0.0f);
        for (std::size_t s = 0; s < targets; ++s) {
            tl[4 * s] = d_.lx[s];
            tl[4 * s + 1] = d_.ly[s];
            tl[4 * s + 2] = d_.lz[s];
        }
        params_.tlo = tlo_.upload(tl);
        neumann_from_ = d_.npad;
        if (!d_.qx.empty()) {
            std::vector<float> q(4 * targets, 0.0f);
            for (std::size_t s = 0; s < targets; ++s) {
                q[4 * s] = d_.qx[s];
                q[4 * s + 1] = d_.qy[s];
                q[4 * s + 2] = d_.qz[s];
                q[4 * s + 3] = d_.reach[s];
            }
            dq_ = q_.upload(q);
            // Neumann rows come last (make_panel_data keeps them apart): the targets from the
            // thread block that holds the first take the kernels with them, the others the plain
            // ones, whose registers and paths they do not burden (L40S, 129k-panel wing with 1.9%
            // of its rows Neumann: operators 20% faster than with every target taking them).
            std::size_t first = 0;
            while (first < d_.m && d_.qx[first] == 0.0f && d_.qy[first] == 0.0f &&
                   d_.qz[first] == 0.0f) {
                ++first;
            }
            neumann_from_ = first / kGroup * kGroup;
        }
        if (!d_.unknown.empty()) {
            unknown_.upload(d_.unknown);
        }
        beside_.upload(d_.beside);
        strips_.upload(d_.strips.data(), d_.strips.size() * sizeof(StripRecord));
        strip_upper_.upload(d_.strip_upper);
        strip_lower_.upload(d_.strip_lower);
        params_.n = static_cast<std::uint32_t>(d_.n);
        params_.npad = static_cast<std::uint32_t>(d_.npad);
        params_.strips = static_cast<std::uint32_t>(d_.strips.size());
        std::memcpy(params_.dir, d_.dir, sizeof(params_.dir));
        field_theta_ = field_theta(options);
        if (const double theta = tree_theta_for(options, d_.n); theta > 0) {
            tree_ = std::make_unique<TreeCode>(make_treecode(d_, theta, 0));
            upload_clusters(*tree_);
            make_lists(*tree_);
            // Each group's lists are split over several warps, which keeps the GPU full and evens
            // out the groups' unequal work (L40S, 129k panels: 7.6 ms unsplit, 2.6 in 16 splits;
            // 37k: 3.6 and 0.8).
            tree_splits_ = kTreeSplits;
        }
        correct_precise();
    }

    [[nodiscard]] std::string name() const override {
        return "cuda-" + dev_.name + (tree_ ? "-tree" : "");
    }

    void apply(const double* mu, double* y, int k) override {
        const std::lock_guard lock(mutex_);
        set_current();
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const auto off = static_cast<std::size_t>(done) * d_.m;
            const std::size_t count = static_cast<std::size_t>(kk) * d_.n;
            float* s = hs_.ensure(count);
            gather_sorted(d_, mu + off, kk, s);
            const std::size_t nsw = static_cast<std::size_t>(kk) * d_.strips.size();
            float* sw = hsw_.ensure(nsw);
            strip_strengths(d_, s, kk, sw);
            s_.upload(s, count * sizeof(float));
            sw_.upload(sw, nsw * sizeof(float));
            apply_sorted(kk);
            scatter(kk, y + off);
        }
    }

    std::unique_ptr<Krylov> krylov(const double* b, int k, int restart, double radius) override;
    std::unique_ptr<Krylov> krylov_transposed(const double* b, const double* x0, int k, int restart,
                                              double radius) override;

    void source(const double* sigma, double* b, int k) override {
        const std::lock_guard lock(mutex_);
        set_current();
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const auto off = static_cast<std::size_t>(done) * d_.m;
            const std::size_t count = static_cast<std::size_t>(kk) * d_.n;
            float* s = hs_.ensure(count);
            gather_sorted(d_, sigma + off, kk, s);
            CUdeviceptr ds = s_.upload(s, count * sizeof(float));
            CUdeviceptr dp = panels_.get(), dx = tx_.get(), dy = ty_.get(), dz = tz_.get();
            const std::size_t splits = tree_ ? tree_splits_ : splits_;
            CUdeviceptr dslots = split_slots(kk, splits);
            if (tree_) {
                compute_moments(ds, kk, false);
                CUdeviceptr da = area_.get();
                void* args[] = {&dp, &dx, &dy, &dz, &ds, &da, &dslots, &params_, &tree_args_, &dq_};
                launch(&Operators::source_tree, kk, args, splits);
            } else {
                void* args[] = {&dp, &dx, &dy, &dz, &ds, &dslots, &params_, &dq_};
                launch(&Operators::source, kk, args, splits);
            }
            scatter(kk, b + off);
        }
    }

    void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                  const FieldMap& map, Vec3d* v) override {
        if (m == 0) {
            return;
        }
        const std::lock_guard lock(mutex_);
        set_current();
        std::vector<float> s(d_.n), sw(d_.strips.size()), sg(d_.n);
        gather_sorted(d_, mu, 1, s.data());
        strip_strengths(d_, s.data(), 1, sw.data());
        gather_sorted(d_, sigma, 1, sg.data());
        CUdeviceptr dp = panels_.get(), dst = strips_.get();
        CUdeviceptr dmu = s_.upload(s.data(), s.size() * sizeof(float));
        CUdeviceptr dsg = sigma_.upload(sg.data(), sg.size() * sizeof(float));
        CUdeviceptr dsw = sw_.upload(sw.data(), sw.size() * sizeof(float));
        CUdeviceptr dout = out_.ensure(3 * m * sizeof(double));
        Params prm = params_;
        prm.m = static_cast<std::uint32_t>(m);
        static_assert(sizeof(Vec3d) == 3 * sizeof(double));
        if (const TreeCode* t = field_tree()) {
            // The maps on the GPU: the points' in pf_points_keys, the velocities' in
            // pf_velocity_tree.
            FieldArgs fa = field_args(*t, points, m, map, dmu, dsg, dsw);
            FieldMap fm = map;
            void* args[] = {&dp, &dmu, &dsg, &dsw, &dst, &dout, &prm, &fa, &fm};
            run(dev_.velocity_tree, groups(fa.stride), 1, args);
            dev_.check(dev_.api.cuMemcpyDtoH(v, dout, 3 * m * sizeof(double)), "download");
            return;
        }
        std::vector<Vec3d> q(m);
        std::vector<float> p(6 * m);
        for (std::size_t i = 0; i < m; ++i) {
            q[i] = map.to_solved(points[i]);
            split(q[i], &p[6 * i], &p[6 * i + 3]);
        }
        CUdeviceptr dpts = points_.upload(p.data(), p.size() * sizeof(float));
        void* args[] = {&dp, &dpts, &dmu, &dsg, &dsw, &dst, &dout, &prm};
        run(dev_.velocity, groups(m), 1, args);
        dev_.check(dev_.api.cuMemcpyDtoH(v, dout, 3 * m * sizeof(double)), "download");
        for (std::size_t i = 0; i < m; ++i) {
            v[i] = map.velocity(q[i], v[i]);
        }
    }

    // ---- Gradients: the adjoint solve on the GPU (CudaKrylov, transposed), the operators' shape
    // derivatives and the flow field's terms, which walk its tree as pf_velocity_tree does
    // (field.cu). With dense sums asked for, a CPU backend takes the flow field's.
    [[nodiscard]] bool has_gradients() const override { return field_theta_ > 0; }
    [[nodiscard]] bool has_operator_shapes() const override { return true; }
    void apply_transposed(const double* lambda, double* z, int k) override {
        transposed(lambda, z, k, true);
    }
    void source_transposed(const double* lambda, double* z, int k) override {
        transposed(lambda, z, k, false);
    }
    // The walk's sums into the panels and strips and the clusters' adjoint expansions, which the
    // leaves and the strips take as the operators' transposes' do.
    void velocity_transposed(const Vec3d* points, std::size_t m, const Vec3d* w, double* z_mu,
                             double* z_sigma) override {
        if (m == 0) {
            return;
        }
        const std::lock_guard lock(mutex_);
        set_current();
        const TreeCode& t = gradient_field_tree();
        Adjoint& a = adjoint();
        const std::size_t n = d_.n, ns = d_.strips.size();
        FieldGather f = field_gather(a, t, points, m, w, nullptr, 1.0f);
        // The panels' sums of w . grad Omega_j (zm) and w . grad S_j (zs), one array.
        const CUdeviceptr zm = zeroed(a.fz, 2 * n), zs = zm + n * sizeof(double);
        AdjointArgs& x = f.x;
        x.out = zm;
        gather(nullptr, dev_.field_near_t, a.field_near, x, f.prm, 2 * kLeafSize, 2 * kLeafSize,
               x.range, 2, static_cast<std::uint32_t>(n));
        const CUdeviceptr L = x.out = zeroed(a.L, t.nodes * kTreeTerms);
        x.centre = tree_args_.centre;
        gather(nullptr, dev_.sheets_t.far, a.field_far, x, f.prm, kTreeTerms, kTreeTerms, 0, 0);
        push_down(t, L);
        leaf_terms(t, L, zm, true);
        leaf_terms(t, L, zs, false);
        if (ns > 0 && t.strip_nodes > 0) {
            const CUdeviceptr SL = x.out = zeroed(a.SL, t.strip_nodes * kTreeTerms);
            x.centre = tree_args_.strip_centre;
            gather(nullptr, dev_.sheets_t.strip_far, a.field_strip_far, x, f.prm, kTreeTerms,
                   kTreeTerms, 0, 0);
            const CUdeviceptr zw = x.out = zeroed(a.zw, ns);
            gather(nullptr, dev_.sheets_t.strip_near, a.field_strip_near, x, f.prm, 1, 1, 0, 0);
            strip_terms(&t, SL, zw, zm);
        }
        // Into the unknowns: zs holds w . grad S's terms, the velocity's -sigma's.
        const CUdeviceptr y = a.fy.ensure(2 * d_.m * sizeof(double));
        fold(zm, y);
        fold(zs, y + d_.m * sizeof(double));
        const double* h = fetch(y, 2 * d_.m);
        for (std::size_t s = 0; s < d_.m; ++s) {
            z_mu[d_.order[s]] += h[s];
            z_sigma[d_.order[s]] -= h[d_.m + s];
        }
    }
    // M^-1 and M^-T for vectors on the host (GMRES runs there for more than kMaxK systems).
    BlockOperator preconditioner(double radius) override {
        return [this, radius](const double* r, double* z, int k) {
            precondition_host(r, z, k, radius, false);
        };
    }
    BlockOperator preconditioner_transposed(double radius) override {
        return [this, radius](const double* r, double* z, int k) {
            precondition_host(r, z, k, radius, true);
        };
    }

    // The targets' side a thread per target in splits, as apply; the sources' side as the
    // transposes gather (the clusters' adjoint expansions L as there, pushed down to the leaves);
    // the flow field's terms by its walk (field_shape); each target's own terms; all on the GPU.
    // Then on the host the strip clusters' terms and the results in the geometry's order.
    void shape(const AdjointSeeds& seeds, ShapeGradient& out) override {
        const std::lock_guard lock(mutex_);
        set_current();
        Adjoint& a = adjoint();
        const std::size_t n = d_.n, m = d_.m, ns = d_.strips.size(), npad = d_.npad;
        // The flow field's points: the thin sheets' centroids where g weighs their velocity (their
        // own panels' terms pf_target_terms', from mu g), and the field points.
        std::vector<Vec3d> sheet_at, sheet_g;
        std::vector<std::int32_t> sheet_self;
        // pf_target_terms' own and qb: npad float4s each, own's mu g at sheets' centroids.
        const bool sheets = seeds.g != nullptr && !d_.reach.empty();
        const bool qb = seeds.q != nullptr && !d_.qx.empty();
        std::vector<float> own_q(sheets || qb ? 8 * npad : 0, 0.0f);
        const auto put4 = [&](std::size_t at, const Vec3d& v) {
            own_q[4 * at] = static_cast<float>(v.x);
            own_q[4 * at + 1] = static_cast<float>(v.y);
            own_q[4 * at + 2] = static_cast<float>(v.z);
        };
        for (std::size_t s = 0; s < m && !own_q.empty(); ++s) {
            const std::size_t i = d_.order[s];
            if (sheets && d_.reach[s] > 1.0f && dot(seeds.g[i], seeds.g[i]) > 0) {
                sheet_at.push_back({double(d_.tx[s]) + d_.lx[s], double(d_.ty[s]) + d_.ly[s],
                                    double(d_.tz[s]) + d_.lz[s]});
                sheet_g.push_back(seeds.g[i]);
                sheet_self.push_back(static_cast<std::int32_t>(s));
                put4(s, seeds.g[i] * seeds.mu[i]);
            }
            if (qb) {
                put4(npad + s, seeds.q[i]);
            }
        }
        const bool field = !sheet_at.empty() || seeds.m > 0;
        const TreeCode* ft = field ? &gradient_field_tree() : nullptr;
        // The tree whose clusters' expansions the moments' terms take: the operators', else the
        // flow field's own.
        const TreeCode* tc = tree_ ? tree_.get() : ft;
        const std::size_t strip_nodes = tc != nullptr ? tc->strip_nodes : 0;
        std::vector<float> lam(d_.rows), mu(n), sigma(n), sw(ns);
        scatter_sorted_transposed(d_, seeds.lambda, 1, lam.data());
        gather_sorted(d_, seeds.mu, 1, mu.data());
        gather_sorted(d_, seeds.sigma, 1, sigma.data());
        strip_strengths(d_, mu.data(), 1, sw.data());
        const CUdeviceptr lambda = a.lambda.upload(lam);
        AdjointArgs x = adjoint_args(lambda);
        x.mu = s_.upload(mu);
        x.sigma = sigma_.upload(sigma);
        x.sw = sw_.upload(sw);
        if (tc != nullptr) {
            compute_moments(*tc, x.mu, 1, 2, moments_, x.sigma);  // A mu's less S sigma's
            compute_strip_moments(*tc, x.sw, 1);
        }
        // The targets' side: d/dt, d/dq and the strips' terms' moments (9 x rows), every row's
        // from the splits' slots (split_run), then every target's.
        const std::size_t rows = d_.rows;
        CUdeviceptr gt = out_.ensure(9 * rows * sizeof(double));
        CUdeviceptr dp = panels_.get(), dx = tx_.get(), dy = ty_.get(), dz = tz_.get();
        CUdeviceptr dst = strips_.get();
        Params prm = params_;
        // The operators' tree, if any (a flow field's own may have set tree_args_).
        TreeArgs ta = tree_ ? tree_args_ : TreeArgs{};
        const std::size_t splits = tree_ ? tree_splits_ : splits_;
        CUdeviceptr slots = slots_.ensure(slot_bytes(9, splits));
        void* targs[] = {&dp, &dx, &dy, &dz, &dst, &slots, &prm, &ta, &dq_, &x};
        for (const Range& r : ranges(splits)) {
            x.lambda = lambda + r.row * sizeof(float);
            split_run((r.sheets ? dev_.sheets_t : dev_.plain_t).shape_targets, prm, targs, r, 9, gt,
                      0);
        }
        x.lambda = lambda;
        add_potentials(gt, 9, false);
        // The sources' side (9 per panel, 6 per strip).
        CUdeviceptr gv = x.out = zeroed(a.gv, 9 * n);
        if (tree_) {
            x.range = range_.get();
            gather(&Device::Gradients::shape_sources, a.near, x, kLeafSize * 9, kLeafSize * 9,
                   x.range, 9);
        } else {
            dense(&Device::Gradients::dense_shape, x, 9);
        }
        CUdeviceptr gs = 0;
        if (ns > 0) {
            gs = x.out = zeroed(a.gs, 6 * ns);
            gather(&Device::Gradients::shape_strips, a.strip_near, x, 6, 6);
        }
        // The far field's adjoint expansions, the operators' then the flow field's: L to order p,
        // and T of order p + 1 for the clusters' centres.
        CUdeviceptr L = 0, SL = 0, T = 0, ST = 0;
        if (tc != nullptr) {
            L = zeroed(a.L, tc->nodes * kTreeTerms);
            SL = strip_nodes > 0 ? zeroed(a.SL, strip_nodes * kTreeTerms) : 0;
            T = zeroed(a.T, tc->nodes * kTreeTop);
            ST = strip_nodes > 0 ? zeroed(a.ST, strip_nodes * kTreeTop) : 0;
        }
        if (tree_) {
            x.out = L;
            x.top = T;
            x.centre = tree_args_.centre;
            gather(&Device::Gradients::far_ext, a.far, x, kTreeExt, kTreeTerms);
            if (strip_nodes > 0) {
                x.out = SL;
                x.top = ST;
                x.centre = tree_args_.strip_centre;
                gather(&Device::Gradients::strip_far_ext, a.strip_far, x, kTreeExt, kTreeTerms);
            }
        }
        std::vector<double> at_points;  // the field points' d/dx and strips' moments (6 each)
        const FieldOut fo{x, gv, gs, gt, L, SL, T, ST};
        if (!sheet_at.empty()) {
            (void)field_shape(*ft, sheet_at.data(), sheet_at.size(), sheet_g.data(),
                              sheet_self.data(), fo);
        }
        if (seeds.m > 0) {
            at_points = field_shape(*ft, seeds.points, seeds.m, seeds.points_g, nullptr, fo);
        }
        if (tc != nullptr) {
            push_down(*tc, L);
            CUdeviceptr leaves = leaves_.get(), range = leaf_range_.get();
            CUdeviceptr centre = tree_args_.centre;
            auto count = static_cast<std::uint32_t>(tc->leaves.size());
            void* args[] = {&leaves, &range, &centre, &dp, &L, &x.mu, &x.sigma, &gv, &count};
            run(dev_.leaf_shape, groups(tc->leaves.size() * kLeafSize * 9), 1, args);
            CUdeviceptr moments = moments_.get();
            CUdeviceptr cg = a.centres.ensure(3 * tc->nodes * sizeof(double));
            auto nodes = static_cast<std::uint32_t>(tc->nodes);
            void* cargs[] = {&T, &moments, &cg, &nodes};
            run(dev_.centres_shape, groups(tc->nodes), 1, cargs);
        }
        {
            CUdeviceptr own = own_q.empty() ? 0 : a.fw.upload(own_q);
            CUdeviceptr q = qb ? own + 4 * npad * sizeof(float) : 0;
            own = sheets ? own : 0;
            auto mm = static_cast<std::uint32_t>(m), rr = static_cast<std::uint32_t>(rows);
            auto extra = static_cast<std::uint32_t>(rows - npad);
            void* args[] = {&dp, &dq_, &x.lambda, &x.sigma, &own, &q, &gt, &gv, &mm, &rr, &extra};
            run(dev_.target_terms, groups(9 * m), 1, args);
        }

        std::vector<Vec3d> grad(3 * n);
        const double* g = fetch(gv, 9 * n);
        for (std::size_t j = 0; j < 3 * n; ++j) {
            grad[j] = {g[3 * j], g[3 * j + 1], g[3 * j + 2]};
        }
        if (tc != nullptr) {
            // Each cluster centre's derivative, half to its least and half to its greatest
            // vertex along each axis (extreme's: vertex 3 j + k of sorted panel j), in order.
            const std::vector<double> cg = download<double>(a.centres.get(), 3 * tc->nodes);
            for (std::size_t c = 0; c < tc->nodes; ++c) {
                const std::uint32_t* ex = &tc->extreme[6 * c];
                for (int e = 0; e < 2; ++e) {
                    grad[ex[e]].x += 0.5 * cg[3 * c];
                    grad[ex[2 + e]].y += 0.5 * cg[3 * c + 1];
                    grad[ex[4 + e]].z += 0.5 * cg[3 * c + 2];
                }
            }
        }
        // The strips' terms' moments about their own points, for the wake direction's derivative.
        Vec3d moment{};
        const double* tq = fetch(gt + 6 * rows * sizeof(double), 3 * rows);
        for (std::size_t s = 0; s < m; ++s) {
            moment += Vec3d{tq[s], tq[rows + s], tq[2 * rows + s]};
        }
        for (std::size_t p = 0; p < seeds.m; ++p) {
            moment += Vec3d{at_points[6 * p + 3], at_points[6 * p + 4], at_points[6 * p + 5]};
        }
        std::vector<double> gsh = ns > 0 ? download(gs, 6 * ns) : std::vector<double>{};
        gsh.push_back(0.0);
        for (std::size_t w = 0; w < ns; ++w) {
            // The strip's pairs' part's moment about a: (b - a) x d/db.
            const StripRecord& r = d_.strips[w];
            const Vec3d l{r.l[0] + double(r.l_lo[0]), r.l[1] + double(r.l_lo[1]),
                          r.l[2] + double(r.l_lo[2])};
            moment += cross(l, Vec3d{gsh[6 * w + 3], gsh[6 * w + 4], gsh[6 * w + 5]});
        }
        if (strip_nodes > 0) {
            const std::vector<double> SLh = download(SL, strip_nodes * kTreeTerms);
            moment += strip_moments_shape(d_, *tc, SLh.data(), sw.data(), gsh.data());
            strip_centres_shape(
                *tc, download(ST, strip_nodes * kTreeTop).data(),
                download<float>(strip_moments_.get(), strip_nodes * kTreeTerms).data(), gsh.data());
        }
        store_shape(d_, seeds, grad, gsh.data(), moment, out);
        for (std::size_t p = 0; p < seeds.m; ++p) {
            out.points[p] += Vec3d{at_points[6 * p], at_points[6 * p + 1], at_points[6 * p + 2]};
        }
    }

private:
    friend class CudaKrylov;

    // ---- Gradients: the operators' transposes (adjoint.cu), gathered over the interaction lists
    // turned around, in chunks of at most kAdjointChunk groups (a warp's work).
    static constexpr std::uint32_t kAdjointChunk = 16;
    static_assert(kLeafSize == 8, "adjoint.cu's kLeafSlots");
    static constexpr std::size_t kWarps = kGroup / 32;

    // The chunks of one kind of item (clusters, leaves, strips, strip clusters) on the GPU: count's
    // of the plain targets' groups, of the Neumann rows' (neumann_from_ on), which their own
    // kernels take, and of those with rows of their potentials (PanelData::rows), once more for
    // these; the lists of groups they index; per item, its slots' range (offset; items + 1); and
    // the items' ids where they are not their indices (id).
    struct Chunks {
        explicit Chunks(Device& dev) : list(dev), chunk(dev), offset(dev), id(dev) {}
        DeviceBuffer list, chunk, offset, id;
        std::size_t items = 0;
        std::array<std::size_t, 3> count{};
    };

    // What the transposes need, made on first use: the chunks of the clusters, the leaves, the
    // strips and the strip clusters (without the tree, the strips' alone); the vectors and outputs.
    struct Adjoint {
        explicit Adjoint(Device& dev)
            : far(dev), near(dev), strip_near(dev), strip_far(dev), fold_offset(dev),
              fold_panel(dev), strip_panel(dev), strip_offset(dev), strip_entry(dev),
              member_offset(dev), member_entry(dev), lambda(dev), z(dev), zw(dev), L(dev), SL(dev),
              T(dev), ST(dev), centres(dev), gv(dev), gs(dev), field_far(dev), field_near(dev),
              field_strip_near(dev), field_strip_far(dev), fw(dev), fself(dev), flam(dev), flo(dev),
              fcount(dev), foffset(dev), flists(dev), fz(dev), fy(dev), fgx(dev) {}
        Chunks far, near, strip_near, strip_far;
        // The gathers' lists for pf_fold_t (each unknown's panels; mirror images only),
        // pf_strip_strengths_t (the panels with strips, each one's) and pf_strip_moments_t (each
        // strip's clusters with their rows of the table, of tree member_tree's strip clusters).
        DeviceBuffer fold_offset, fold_panel, strip_panel, strip_offset, strip_entry;
        DeviceBuffer member_offset, member_entry;
        std::size_t strip_panels = 0;
        const TreeCode* member_tree = nullptr;
        DeviceBuffer lambda;        // float, rows
        DeviceBuffer z, zw, L, SL;  // double: per panel, strip, cluster term, strip cluster term
        DeviceBuffer T, ST;         // shape's: per cluster and strip cluster, terms of order p + 1
        DeviceBuffer centres;       //   and the clusters' centres' derivatives (3 each)
        DeviceBuffer gv, gs;        // shape's: 9 per panel, 6 per strip
        // The flow field's (field_gather): the chunks of its lists turned around; its sorted
        // points' weights, own panels, lambdas and rounding errors; its walk's counts, offsets and
        // lists; the panels' sums (two fields), the unknowns', the points' shape terms (6 each).
        Chunks field_far, field_near, field_strip_near, field_strip_far;
        DeviceBuffer fw, fself, flam, flo, fcount, foffset, flists, fz, fy, fgx;
    };

    Adjoint& adjoint() {
        if (adjoint_) {
            return *adjoint_;
        }
        auto a = std::make_unique<Adjoint>(dev_);
        const std::size_t ns = d_.strips.size();
        const auto range = [](const std::vector<std::uint32_t>& offset) {
            return [&offset](std::size_t i) {
                return std::array<std::uint32_t, 2>{offset[i], offset[i + 1]};
            };
        };
        const auto same = [](std::size_t i) { return i; };
        if (tree_) {
            const std::size_t groups = d_.npad / kTreeGroup;
            const InverseLists v = invert_lists(d_, *tree_, download_lists(groups), groups);
            make_chunks(a->far, tree_->nodes, v.far, range(v.far_offset), same);
            make_chunks(a->near, v.leaf.size(), v.near, range(v.near_offset),
                        [&](std::size_t q) { return v.leaf[q]; });
            if (ns > 0) {
                make_chunks(a->strip_near, ns, v.strip_near, range(v.strip_near_offset), same);
                make_chunks(a->strip_far, tree_->strip_nodes, v.strip_far,
                            range(v.strip_far_offset), same);
            }
        } else if (ns > 0) {
            // Every group of the unknowns' targets lists every strip (the panels' sums are dense).
            const std::size_t groups = (d_.m + kTreeGroup - 1) / kTreeGroup;
            std::vector<std::uint32_t> all(groups);
            for (std::uint32_t g = 0; g < groups; ++g) {
                all[g] = g;
            }
            const auto whole = [&](std::size_t) {
                return std::array<std::uint32_t, 2>{0, static_cast<std::uint32_t>(groups)};
            };
            make_chunks(a->strip_near, ns, all, whole, same);
        }
        if (!d_.unknown.empty()) {
            std::vector<std::uint32_t> offset(d_.m + 1, 0), panel(d_.n);
            for (std::size_t p = 0; p < d_.n; ++p) {
                ++offset[d_.unknown[p] + 1];
            }
            std::partial_sum(offset.begin(), offset.end(), offset.begin());
            std::vector<std::uint32_t> at(offset.begin(), offset.end() - 1);
            for (std::size_t p = 0; p < d_.n; ++p) {
                panel[at[d_.unknown[p]]++] = static_cast<std::uint32_t>(p);
            }
            a->fold_offset.upload(offset);
            a->fold_panel.upload(panel);
        }
        if (ns > 0) {
            // Strip w's entry at its upper panel is w + 1, at its lower -(w + 1).
            std::vector<std::uint32_t> count(d_.n, 0);
            for (std::size_t w = 0; w < ns; ++w) {
                ++count[d_.strip_upper[w]];
                if (d_.strip_lower[w] != kNoPanel) {
                    ++count[d_.strip_lower[w]];
                }
            }
            std::vector<std::uint32_t> panel, offset{0}, at(d_.n);
            for (std::uint32_t p = 0; p < d_.n; ++p) {
                if (count[p] > 0) {
                    at[p] = offset.back();
                    panel.push_back(p);
                    offset.push_back(offset.back() + count[p]);
                }
            }
            std::vector<std::int32_t> entry(offset.back());
            for (std::size_t w = 0; w < ns; ++w) {
                const auto e = static_cast<std::int32_t>(w + 1);
                entry[at[d_.strip_upper[w]]++] = e;
                if (d_.strip_lower[w] != kNoPanel) {
                    entry[at[d_.strip_lower[w]]++] = -e;
                }
            }
            a->strip_panels = panel.size();
            a->strip_panel.upload(panel);
            a->strip_offset.upload(offset);
            a->strip_entry.upload(entry);
        }
        adjoint_ = std::move(a);
        return *adjoint_;
    }

    // The operators' interaction lists, from the GPU (make_lists).
    [[nodiscard]] FieldLists download_lists(std::size_t groups) const {
        FieldLists l;
        l.far_offset = download<std::uint32_t>(far_offset_.get(), groups + 1);
        l.far = download<std::uint32_t>(far_.get(), l.far_offset[groups]);
        l.near_offset = download<std::uint32_t>(near_offset_.get(), groups + 1);
        l.near = download<std::uint32_t>(near_.get(), l.near_offset[groups]);
        if (tree_->strip_nodes > 0) {
            // One array (TreeArgs): the far lists' offsets, the near lists', then the lists.
            const std::vector<std::uint32_t> head =
                download<std::uint32_t>(strip_lists_.get(), 2 * (groups + 1));
            const std::vector<std::uint32_t> sl =
                download<std::uint32_t>(strip_lists_.get(), head[2 * groups + 1]);
            const std::uint32_t far = head[0], near = head[groups + 1];
            for (std::size_t g = 0; g <= groups; ++g) {
                l.strip_far_offset.push_back(head[g] - far);
                l.strip_near_offset.push_back(head[groups + 1 + g] - near);
            }
            l.strip_far.assign(sl.begin() + far, sl.begin() + head[groups]);
            l.strip_near.assign(sl.begin() + near, sl.end());
        }
        return l;
    }

    // Cuts each item's groups, entries range(a) of list (increasing), into chunks (Chunks), a flow
    // field's all for the Neumann rows' kernels; id(a) is the item the kernels see.
    template <class Of, class Id>
    void make_chunks(Chunks& c, std::size_t items, const std::vector<std::uint32_t>& list,
                     Of&& range, Id&& id, bool field = false) {
        const auto gn = static_cast<std::uint32_t>(field ? 0 : neumann_from_ / kTreeGroup);
        const auto gp =
            field ? ~std::uint32_t{0} : static_cast<std::uint32_t>(d_.target(d_.npad) / kTreeGroup);
        std::array<std::vector<Chunk>, 3> kinds;
        std::vector<std::uint32_t> offset{0}, ids(items);
        std::uint32_t slot = 0;
        bool same = true;
        for (std::size_t a = 0; a < items; ++a) {
            const auto [b, e] = range(a);
            const auto from = [&, b = b, e = e](std::uint32_t group) {
                return static_cast<std::uint32_t>(
                    std::lower_bound(list.begin() + b, list.begin() + e, group) - list.begin());
            };
            const auto item = static_cast<std::uint32_t>(id(a));
            const std::uint32_t mid = from(gn);
            const std::array<std::array<std::uint32_t, 2>, 3> parts{
                {{b, mid}, {mid, e}, {from(gp), e}}};
            for (std::size_t kind = 0; kind < 3; ++kind) {
                const auto [lo, hi] = parts[kind];
                for (std::uint32_t s = lo; s < hi; s += kAdjointChunk) {
                    kinds[kind].push_back({item, s, std::min(hi, s + kAdjointChunk), slot++});
                }
            }
            offset.push_back(slot);
            ids[a] = item;
            same = same && item == a;
        }
        std::vector<Chunk> all;
        all.reserve(slot);
        for (std::size_t kind = 0; kind < 3; ++kind) {
            all.insert(all.end(), kinds[kind].begin(), kinds[kind].end());
            c.count[kind] = kinds[kind].size();
        }
        c.list.upload(list);
        c.chunk.upload(all);
        c.offset.upload(offset);
        if (!same) {
            c.id.upload(ids);
        }
        c.items = items;
    }

    // The gathers' arguments common to all, for lambda (float, rows, on the GPU).
    AdjointArgs adjoint_args(CUdeviceptr lambda) const {
        AdjointArgs x{};
        x.dense = tree_ ? 0 : 1;
        x.lambda = lambda;
        x.tx = tx_.get(), x.ty = ty_.get(), x.tz = tz_.get(), x.qn = dq_;
        x.panels = panels_.get(), x.area = area_.get(), x.strips = strips_.get();
        std::memcpy(x.frame, tree_args_.frame, sizeof(x.frame));
        return x;
    }

    // Runs gather kernel `which` over chunks c, each chunk's `width` sums into its slots, then
    // pf_chunk_sums: each item's sums over its chunks in order, added into x.out at item * split
    // (its first `split`) and x.top at item * (width - split) (the rest); or with leaf ranges
    // (range, as range_), `per` for each of the leaf's panels j at j * per.
    void gather(CUfunction Device::Gradients::* which, const Chunks& c, AdjointArgs x,
                std::uint32_t width, std::uint32_t split, CUdeviceptr range = 0,
                std::uint32_t per = 0) {
        gather(dev_.plain_t.*which, dev_.sheets_t.*which, c, x, params_, width, split, range, per);
    }
    // The same with kernels plain and sheets (the Neumann rows' chunks'), parameters prm, and the
    // leaves' panels' values c to x.out at c * stride + j (stride nonzero).
    void gather(CUfunction plain_f, CUfunction sheets_f, const Chunks& c, AdjointArgs x, Params prm,
                std::uint32_t width, std::uint32_t split, CUdeviceptr range, std::uint32_t per,
                std::uint32_t stride = 0) {
        const std::size_t all = c.count[0] + c.count[1] + c.count[2];
        if (all == 0) {
            return;
        }
        x.list = c.list.get();
        x.slots = slots_.ensure(all * width * sizeof(float));
        x.chunks = c.chunk.get();
        const CUdeviceptr lambda = x.lambda;
        for (std::size_t kind = 0; kind < 3; ++kind) {
            const std::size_t count = c.count[kind];
            if (count == 0) {
                continue;
            }
            x.count = static_cast<std::uint32_t>(count);
            x.lambda = lambda + (kind == 2 ? (d_.rows - d_.npad) * sizeof(float) : 0);
            void* args[] = {&x, &prm};
            run(kind == 1 ? sheets_f : plain_f, (count + kWarps - 1) / kWarps, 1, args);
            x.chunks += count * sizeof(Chunk);
        }
        CUdeviceptr offset = c.offset.get(), id = c.id.get();
        auto items = static_cast<std::uint32_t>(c.items);
        void* args[] = {&x.slots, &width,  &split, &offset, &id,   &range,
                        &per,     &stride, &items, &x.out,  &x.top};
        run(dev_.chunk_sums, groups(c.items * width), 1, args);
    }

    // y (sorted unknowns, double, on the GPU) = A^T lambda (doublet) or S^T lambda, for one vector
    // lambda (float, rows, on the GPU): the gathers into the panels' z, the strips' zw and the
    // clusters' L; L pushed down the tree and the leaves' shares; the strips' sums; the precise
    // path's corrections; then folded into the unknowns.
    void transposed_sorted(CUdeviceptr lambda, CUdeviceptr y, bool doublet) {
        Adjoint& a = adjoint();
        const std::size_t n = d_.n, ns = d_.strips.size();
        const bool strips = doublet && ns > 0;
        const bool strip_far = strips && tree_ && tree_->strip_nodes > 0;
        AdjointArgs x = adjoint_args(lambda);
        CUdeviceptr z = zeroed(a.z, n);
        CUdeviceptr zw = strips ? zeroed(a.zw, ns) : 0;
        x.out = z;
        if (tree_) {
            x.range = range_.get();
            gather(doublet ? &Device::Gradients::near : &Device::Gradients::near_source, a.near, x,
                   kLeafSize, kLeafSize, x.range, 1);
        } else {
            dense(doublet ? &Device::Gradients::dense : &Device::Gradients::dense_source, x, 1);
        }
        if (strips) {
            x.out = zw;
            gather(&Device::Gradients::strip_near, a.strip_near, x, 1, 1);
        }
        CUdeviceptr SL = 0;
        if (strip_far) {
            SL = x.out = zeroed(a.SL, tree_->strip_nodes * kTreeTerms);
            x.centre = tree_args_.strip_centre;
            gather(&Device::Gradients::strip_far, a.strip_far, x, kTreeTerms, kTreeTerms);
        }
        if (tree_) {
            CUdeviceptr L = zeroed(a.L, tree_->nodes * kTreeTerms);
            x.out = L;
            x.centre = tree_args_.centre;
            gather(&Device::Gradients::far, a.far, x, kTreeTerms, kTreeTerms);
            push_down(*tree_, L);
            leaf_terms(*tree_, L, z, doublet);
        }
        if (doublet && fix_pairs_ > 0) {
            CUdeviceptr off = fix_panel_.get(), row = fix_row_.get(), val = fix_tval_.get();
            auto count = static_cast<std::uint32_t>(n);
            void* args[] = {&off, &row, &val, &lambda, &z, &count};
            run(dev_.correct_t, groups(n), 1, args);
        }
        if (strips) {
            strip_terms(strip_far ? tree_.get() : nullptr, SL, zw, z);
        }
        fold(z, y);
    }

    // The clusters' adjoint expansions L (cluster, term; double, on the GPU) pushed down the tree
    // level by level from the root, the transpose of the upward pass.
    void push_down(const TreeCode& t, CUdeviceptr L) {
        CUdeviceptr left = left_.get(), right = right_.get(), centre = tree_args_.centre;
        for (std::size_t lv = t.level_offset.size() - 1; lv-- > 0;) {
            CUdeviceptr level = level_.get() + t.level_offset[lv] * sizeof(std::uint32_t);
            auto count = static_cast<std::uint32_t>(t.level_offset[lv + 1] - t.level_offset[lv]);
            if (count > 0) {
                void* args[] = {&level, &left, &right, &centre, &L, &count};
                run(dev_.push_t, groups(count), 1, args);
            }
        }
    }

    // z (per panel) gains the leaves' panels' shares of L, pushed down to tree t's leaves: of
    // their doublet layers (doublet) or their source layers.
    void leaf_terms(const TreeCode& t, CUdeviceptr L, CUdeviceptr z, bool doublet) {
        CUdeviceptr centre = tree_args_.centre;
        CUdeviceptr leaves = leaves_.get(), range = leaf_range_.get(), dp = panels_.get();
        CUdeviceptr area = area_.get();
        auto count = static_cast<std::uint32_t>(t.leaves.size());
        std::uint32_t mode = doublet ? 1 : 0;
        void* args[] = {&leaves, &range, &centre, &dp, &area, &L, &z, &count, &mode};
        run(dev_.leaf_t, groups(count), 1, args);
    }

    // z (per panel) gains the strips' sums zw, with the strip clusters' expansions SL taken by
    // their strips first where tree t (if any) has them, through the strips' strengths.
    void strip_terms(const TreeCode* t, CUdeviceptr SL, CUdeviceptr zw, CUdeviceptr z) {
        Adjoint& a = adjoint();
        if (t != nullptr && t->strip_nodes > 0) {
            if (a.member_tree != t) {
                strip_members(a, *t);
            }
            CUdeviceptr offset = a.member_offset.get(), entry = a.member_entry.get();
            CUdeviceptr table = strip_table_.get();
            auto strips = static_cast<std::uint32_t>(d_.strips.size());
            void* args[] = {&offset, &entry, &table, &SL, &zw, &strips};
            run(dev_.strip_moments_t, groups(strips), 1, args);
        }
        CUdeviceptr panel = a.strip_panel.get(), offset = a.strip_offset.get();
        CUdeviceptr entry = a.strip_entry.get();
        auto count = static_cast<std::uint32_t>(a.strip_panels);
        void* args[] = {&zw, &panel, &offset, &entry, &z, &count};
        run(dev_.strip_strengths_t, groups(a.strip_panels), 1, args);
    }

    // pf_strip_moments_t's lists for tree t: strip cluster c holds strips [range[2c],
    // range[2c + 1]), their rows of the table from table_offset[c]; each strip's entries are its
    // clusters in order, each with its row.
    void strip_members(Adjoint& a, const TreeCode& t) {
        const std::vector<std::uint32_t>& range = t.strip_range;
        std::vector<std::uint32_t> offset(d_.strips.size() + 1, 0);
        for (std::size_t c = 0; c < t.strip_nodes; ++c) {
            for (std::uint32_t j = range[2 * c]; j < range[2 * c + 1]; ++j) {
                ++offset[j + 1];
            }
        }
        std::partial_sum(offset.begin(), offset.end(), offset.begin());
        std::vector<std::uint32_t> at(offset.begin(), offset.end() - 1);
        std::vector<std::array<std::uint32_t, 2>> entry(offset.back());
        for (std::size_t c = 0; c < t.strip_nodes; ++c) {
            for (std::uint32_t j = range[2 * c]; j < range[2 * c + 1]; ++j) {
                entry[at[j]++] = {static_cast<std::uint32_t>(c),
                                  t.strip_table_offset[c] + (j - range[2 * c])};
            }
        }
        a.member_offset.upload(offset);
        a.member_entry.upload(entry.data(), entry.size() * sizeof(entry[0]));
        a.member_tree = &t;
    }

    // y (sorted unknowns) = the panels' z, images' folded into their originals'.
    void fold(CUdeviceptr z, CUdeviceptr y) {
        Adjoint& a = adjoint();
        CUdeviceptr offset = a.fold_offset.get(), panel = a.fold_panel.get();
        auto m = static_cast<std::uint32_t>(d_.m);
        void* args[] = {&z, &offset, &panel, &y, &m};
        run(dev_.fold_t, groups(d_.m), 1, args);
    }

    // The flow field's tree, which its gradients' terms walk (has_gradients).
    const TreeCode& gradient_field_tree() {
        const TreeCode* t = field_tree();
        if (t == nullptr) {
            throw std::logic_error("potflow: the CUDA backend's flow field has no tree");
        }
        return *t;
    }

    // The field's weights w (m of them, in the caller's order; as the gathers' targets' q, with
    // 1 for their far_scale) and the sorted panels self (null: none, -1 each) whose centroids the
    // points are, uploaded in the points' sorted order (field_order_) and padded to S with zero
    // weights; and a.flam: lam at the points with weights, 0 elsewhere.
    FieldAdjoint field_weights(Adjoint& a, std::size_t S, std::size_t m, const Vec3d* w,
                               const std::int32_t* self, float lam) {
        const std::vector<std::uint32_t> order = download<std::uint32_t>(field_order_.get(), m);
        std::vector<float> wf(4 * S, 0.0f), lf(S, 0.0f);
        std::vector<std::int32_t> sf(S, -1);
        for (std::size_t i = 0; i < m; ++i) {
            const Vec3d& x = w[order[i]];
            wf[4 * i] = static_cast<float>(x.x);
            wf[4 * i + 1] = static_cast<float>(x.y);
            wf[4 * i + 2] = static_cast<float>(x.z);
            wf[4 * i + 3] = 1.0f;
            if (wf[4 * i] != 0.0f || wf[4 * i + 1] != 0.0f || wf[4 * i + 2] != 0.0f) {
                lf[i] = lam;
            }
            if (self != nullptr) {
                sf[i] = self[order[i]];
            }
        }
        FieldAdjoint fx{};
        fx.w = a.fw.upload(wf);
        fx.self = a.fself.upload(sf);
        fx.rows = static_cast<std::uint32_t>(d_.rows);
        a.flam.upload(lf);
        return fx;
    }

    // The flow field's gathers' arguments (field_gather's): the points as their targets.
    struct FieldGather {
        AdjointArgs x;
        Params prm;
        CUdeviceptr gx = 0;  // the points' own terms (pf_field_targets without self)
    };

    // The flow field's lists at count points weighted by w (self: as field_shape's), from tree t's
    // walk with pf_velocity_tree's decisions, turned around and cut into a's field chunks as the
    // operators' lists are, all for the Neumann rows' kernels; the leaves' panel ranges. The walk
    // counts each group's lists (pf_field_count), then writes them (pf_field_lists) or, for shape
    // (mu, sigma and sw the strengths, gt the targets' terms), writes them and the points' own
    // terms (pf_field_targets) into gt at self's targets, else into the returned gx. The gathers'
    // lambda is lam at the points with weights.
    FieldGather field_gather(Adjoint& a, const TreeCode& t, const Vec3d* points, std::size_t count,
                             const Vec3d* w, const std::int32_t* self, float lam,
                             const AdjointArgs* shape = nullptr, CUdeviceptr gt = 0) {
        FieldArgs fa = field_points_args(t, points, count, FieldMap{});
        const std::size_t S = fa.stride, g = S / kTreeGroup;
        FieldAdjoint fx = field_weights(a, S, count, w, self, lam);
        fx.counts = a.fcount.ensure(4 * g * sizeof(std::uint32_t));
        dev_.check(dev_.api.cuMemsetD8(fx.counts, 0, 4 * g * sizeof(std::uint32_t)), "memset");
        CUdeviceptr dp = panels_.get(), dst = strips_.get();
        CUdeviceptr mu = shape != nullptr ? shape->mu : 0,
                    sigma = shape != nullptr ? shape->sigma : 0;
        CUdeviceptr sw = shape != nullptr ? shape->sw : 0;
        Params prm = params_;
        prm.m = static_cast<std::uint32_t>(count);
        void* args[] = {&dp, &mu, &sigma, &sw, &dst, &prm, &fa, &fx};
        run(dev_.field_count, groups(S), 1, args);
        // Each kind's lists in the groups' order, the kinds one after another.
        const std::vector<std::uint32_t> n = download<std::uint32_t>(fx.counts, 4 * g);
        std::array<std::vector<std::uint32_t>, 4> offset;
        std::array<std::size_t, 4> start{};
        std::size_t total = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            start[k] = total;
            offset[k].assign(g + 1, 0);
            for (std::size_t q = 0; q < g; ++q) {
                offset[k][q + 1] = offset[k][q] + n[4 * q + k];
            }
            total += offset[k][g];
        }
        std::vector<std::uint32_t> at(4 * g);
        for (std::size_t q = 0; q < g; ++q) {
            for (std::size_t k = 0; k < 4; ++k) {
                at[4 * q + k] = static_cast<std::uint32_t>(start[k] + offset[k][q]);
            }
        }
        fx.offsets = a.foffset.upload(at);
        fx.lists = a.flists.ensure(total * sizeof(std::uint32_t));
        FieldGather f;
        if (shape != nullptr) {
            fx.gt = gt;
            fx.gx = f.gx = self == nullptr ? zeroed(a.fgx, 6 * S) : 0;
        }
        run(shape != nullptr ? dev_.field_targets : dev_.field_lists, groups(S), 1, args);
        if (download<std::uint32_t>(fx.counts, 4 * g) != n) {
            throw std::logic_error("potflow: the CUDA flow field's walk listed differently twice");
        }
        const std::vector<std::uint32_t> lists = download<std::uint32_t>(fx.lists, total);
        FieldLists l;
        const auto take = [&](std::size_t k, std::vector<std::uint32_t>& o,
                              std::vector<std::uint32_t>& list) {
            o = std::move(offset[k]);
            list.assign(lists.begin() + static_cast<std::ptrdiff_t>(start[k]),
                        lists.begin() + static_cast<std::ptrdiff_t>(start[k] + o.back()));
        };
        take(0, l.far_offset, l.far);
        take(1, l.near_offset, l.near);
        take(2, l.strip_far_offset, l.strip_far);
        take(3, l.strip_near_offset, l.strip_near);
        const InverseLists v = invert_lists(d_, t, l, g);
        const auto range = [](const std::vector<std::uint32_t>& o) {
            return [&o](std::size_t i) { return std::array<std::uint32_t, 2>{o[i], o[i + 1]}; };
        };
        const auto same = [](std::size_t i) { return i; };
        make_chunks(a.field_far, t.nodes, v.far, range(v.far_offset), same, true);
        make_chunks(
            a.field_near, v.leaf.size(), v.near, range(v.near_offset),
            [&](std::size_t q) { return v.leaf[q]; }, true);
        if (t.strip_nodes > 0) {
            make_chunks(a.field_strip_near, d_.strips.size(), v.strip_near,
                        range(v.strip_near_offset), same, true);
            make_chunks(a.field_strip_far, t.strip_nodes, v.strip_far, range(v.strip_far_offset),
                        same, true);
        }
        // The points as the gathers' targets: their coordinates, rounding errors, weights as q.
        CUdeviceptr lo = a.flo.ensure(S * 4 * sizeof(float));
        auto SS = static_cast<std::uint32_t>(S);
        void* largs[] = {&fa.points, &SS, &lo};
        run(dev_.field_lows, groups(S), 1, largs);
        f.x = shape != nullptr ? *shape : adjoint_args(a.flam.get());
        f.x.lambda = a.flam.get();
        f.x.dense = 0;
        f.x.tx = fa.points;
        f.x.ty = fa.points + S * sizeof(float);
        f.x.tz = fa.points + 2 * S * sizeof(float);
        f.x.qn = fx.w;
        f.x.self = fx.self;
        f.x.range = range_.get();
        std::memcpy(f.x.frame, t.frame, sizeof(f.x.frame));
        f.prm = params_;
        f.prm.tlo = lo;
        return f;
    }

    // Where the flow field's shape terms go: shape's arguments (the strengths), its panels' and
    // strips' sums, its targets' and its clusters' expansions (to order p, and of order p + 1).
    struct FieldOut {
        AdjointArgs x;
        CUdeviceptr gv, gs, gt, L, SL, T, ST;
    };

    // The flow field's shape terms at count points (the problem solved's frame) weighted by w,
    // self[k] the sorted panel whose centroid point k is (null: none), by tree t's walk: the
    // sources' into o's sums and expansions; the points' into o.gt at self's targets, else
    // returned (6 per point in their own order: d/dx and the strips' terms' moments).
    std::vector<double> field_shape(const TreeCode& t, const Vec3d* points, std::size_t count,
                                    const Vec3d* w, const std::int32_t* self, const FieldOut& o) {
        Adjoint& a = adjoint();
        FieldGather f = field_gather(a, t, points, count, w, self, -1.0f, &o.x, o.gt);
        AdjointArgs& x = f.x;
        // The sources' sides, lambda -1, as shape's, but for each point's own panel (self).
        x.out = o.gv;
        gather(nullptr, dev_.sheets_t.shape_sources, a.field_near, x, f.prm, kLeafSize * 9,
               kLeafSize * 9, x.range, 9);
        x.out = o.L;
        x.top = o.T;
        x.centre = tree_args_.centre;
        gather(nullptr, dev_.sheets_t.far_ext, a.field_far, x, f.prm, kTreeExt, kTreeTerms, 0, 0);
        if (t.strip_nodes > 0) {
            x.out = o.gs;
            gather(nullptr, dev_.sheets_t.shape_strips, a.field_strip_near, x, f.prm, 6, 6, 0, 0);
            x.out = o.SL;
            x.top = o.ST;
            x.centre = tree_args_.strip_centre;
            gather(nullptr, dev_.sheets_t.strip_far_ext, a.field_strip_far, x, f.prm, kTreeExt,
                   kTreeTerms, 0, 0);
        }
        if (self != nullptr) {
            return {};
        }
        const std::vector<std::uint32_t> order = download<std::uint32_t>(field_order_.get(), count);
        const std::vector<double> g = download(f.gx, 6 * count);
        std::vector<double> at(6 * count);
        for (std::size_t i = 0; i < count; ++i) {
            std::copy_n(&g[6 * i], 6, &at[6 * static_cast<std::size_t>(order[i])]);
        }
        return at;
    }

    // Runs dense kernel `which` (a panel per thread) over the plain targets [0, neumann_from_), the
    // others [neumann_from_, m) and, as plain ones, those whose potentials have rows, each split
    // over the grid's y into parts enough for about kSplitThreads threads (each part 32 targets at
    // least), each part's `width` sums a panel in its slots; then x.out (width a panel) gains their
    // sums in order.
    void dense(CUfunction Device::Gradients::* which, AdjointArgs x, std::uint32_t width) {
        const std::size_t m = d_.m, n = d_.n, nf = std::min(neumann_from_, m);
        std::array<Range, 3> parts{{{false, 0, nf, 0, 0},
                                    {true, nf, m, 0, 0},
                                    {false, d_.target(d_.npad), m, d_.rows - d_.npad, 0}}};
        std::size_t all = 0;
        for (Range& r : parts) {
            r.splits =
                r.first >= r.end
                    ? 0
                    : std::clamp<std::size_t>((kSplitThreads + n - 1) / n, 1,
                                              (r.end - r.first + kTreeGroup - 1) / kTreeGroup);
            all += r.splits;
        }
        CUdeviceptr slots = slots_.ensure(all * n * width * sizeof(double));
        const CUdeviceptr lambda = x.lambda;
        x.dslots = slots;
        Params prm = params_;
        for (const Range& r : parts) {
            if (r.splits == 0) {
                continue;
            }
            prm.first = static_cast<std::uint32_t>(r.first);
            prm.m = static_cast<std::uint32_t>(r.end);
            x.lambda = lambda + r.row * sizeof(float);
            void* args[] = {&x, &prm};
            run((r.sheets ? dev_.sheets_t : dev_.plain_t).*which, groups(n), r.splits, args);
            x.dslots += r.splits * n * width * sizeof(double);
        }
        auto count = static_cast<std::uint32_t>(all), panels = static_cast<std::uint32_t>(n);
        void* args[] = {&slots, &count, &panels, &width, &x.out};
        run(dev_.split_sums, groups(n * width), 1, args);
    }

    // z = A^T lambda (doublet) or S^T lambda for k vectors (k x m, original order).
    void transposed(const double* lambda, double* z, int k, bool doublet) {
        const std::lock_guard lock(mutex_);
        set_current();
        Adjoint& a = adjoint();
        const std::size_t m = d_.m;
        std::vector<float> lam(d_.rows);
        CUdeviceptr y = out_.ensure(m * sizeof(double));
        for (std::size_t c = 0; c < static_cast<std::size_t>(k); ++c) {
            scatter_sorted_transposed(d_, lambda + c * m, 1, lam.data());
            transposed_sorted(a.lambda.upload(lam), y, doublet);
            const std::vector<double> ys = download(y, m);
            for (std::size_t s = 0; s < m; ++s) {
                z[c * m + d_.order[s]] = ys[s];
            }
        }
    }

    // out_ = A^T v for k vectors already on the GPU (double, sorted), as apply_vectors.
    void apply_transposed_vectors(Vectors v, int k) {
        Adjoint& a = adjoint();
        CUdeviceptr lambda = a.lambda.ensure(d_.rows * sizeof(float));
        CUdeviceptr out = out_.ensure(out_count(k) * sizeof(double)), beside = beside_.get();
        auto m = static_cast<std::uint32_t>(d_.m), npad = params_.npad;
        auto rows = static_cast<std::uint32_t>(d_.rows);
        auto trailing = static_cast<std::uint32_t>(d_.trailing_begin);
        for (int q = 0; q < k; ++q) {
            CUdeviceptr vq = v.p[q];
            void* args[] = {&vq, &lambda, &beside, &trailing, &m, &npad, &rows};
            run(dev_.to_lambda, groups(rows), 1, args);
            transposed_sorted(lambda, out + static_cast<std::size_t>(q) * d_.rows * sizeof(double),
                              true);
        }
    }

    // z = M^-T v for k vectors on the GPU (double, sorted), with the blocks built.
    void precondition_transposed(Vectors v, Vectors z, int k) {
        BlockArgs args = blocks_->args();
        CUdeviceptr size = blocks_->core_size.get();
        CUdeviceptr slots =
            slots_.ensure(static_cast<std::size_t>(k) * blocks_->rows * sizeof(float));
        auto kk = static_cast<std::uint32_t>(k), rows = static_cast<std::uint32_t>(blocks_->rows);
        void* a[] = {&args, &size, &v, &slots, &rows, &kk};
        run(dev_.block_solve_t, blocks_->count, 1, a,
            static_cast<std::size_t>(k) * blocks_->max_size * sizeof(float));
        CUdeviceptr offset = blocks_->unknown_offset.get(), row = blocks_->unknown_row.get();
        auto m = static_cast<std::uint32_t>(d_.m);
        void* g[] = {&slots, &rows, &offset, &row, &z, &m};
        run(dev_.block_gather_t, groups(d_.m), static_cast<std::size_t>(k), g);
    }

    // z = M^-1 r or M^-T r for k vectors on the host (k x m, original order).
    void precondition_host(const double* r, double* z, int k, double radius, bool transposed) {
        const std::lock_guard lock(mutex_);
        set_current();
        Blocks& b = blocks(radius);
        const std::size_t m = d_.m;
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const std::size_t off = static_cast<std::size_t>(done) * m;
            std::vector<double> sorted(static_cast<std::size_t>(kk) * m);
            for (std::size_t c = 0; c < static_cast<std::size_t>(kk); ++c) {
                for (std::size_t s = 0; s < m; ++s) {
                    sorted[c * m + s] = r[off + c * m + d_.order[s]];
                }
            }
            CUdeviceptr in = b.in.upload(sorted);
            CUdeviceptr out = b.out.ensure(sorted.size() * sizeof(double));
            Vectors v, w;
            for (int q = 0; q < kk; ++q) {
                v.p[q] = in + static_cast<std::size_t>(q) * m * sizeof(double);
                w.p[q] = out + static_cast<std::size_t>(q) * m * sizeof(double);
            }
            if (transposed) {
                precondition_transposed(v, w, kk);
            } else {
                dev_.check(dev_.api.cuMemsetD8(out, 0, sorted.size() * sizeof(double)), "memset");
                precondition(v, w, kk);
            }
            sorted = download(out, sorted.size());
            for (std::size_t c = 0; c < static_cast<std::size_t>(kk); ++c) {
                for (std::size_t s = 0; s < m; ++s) {
                    z[off + c * m + d_.order[s]] = sorted[c * m + s];
                }
            }
        }
    }

    // buf holding count doubles, zeroed.
    CUdeviceptr zeroed(DeviceBuffer& buf, std::size_t count) {
        CUdeviceptr p = buf.ensure(count * sizeof(double));
        dev_.check(dev_.api.cuMemsetD8(p, 0, count * sizeof(double)), "memset");
        return p;
    }
    // count doubles from the GPU, through page-locked memory (valid until the next fetch or
    // scatter).
    const double* fetch(CUdeviceptr p, std::size_t count) {
        double* h = hout_.ensure(count);
        dev_.check(dev_.api.cuMemcpyDtoH(h, p, count * sizeof(double)), "download");
        return h;
    }
    template <class T = double>
    std::vector<T> download(CUdeviceptr p, std::size_t count) const {
        std::vector<T> v(count);
        if (count > 0) {
            dev_.check(dev_.api.cuMemcpyDtoH(v.data(), p, count * sizeof(T)), "download");
        }
        return v;
    }

    // The arguments of pf_velocity_tree for m field points and mu and sigma (sorted, on the GPU):
    // the points in Morton order, as six arrays, and the clusters' moments of both layers.
    FieldArgs field_args(const TreeCode& t, const Vec3d* points, std::size_t m, const FieldMap& map,
                         CUdeviceptr mu, CUdeviceptr sigma, CUdeviceptr sw) {
        FieldArgs fa = field_points_args(t, points, m, map);
        compute_moments(t, mu, 1, 2, moments_, sigma);
        compute_strip_moments(t, sw, 1);
        fa.moments = moments_.get();
        fa.strip_moments = tree_args_.strip_moments;
        return fa;
    }

    // As field_args but the moments, which stay as they are.
    FieldArgs field_points_args(const TreeCode& t, const Vec3d* points, std::size_t m,
                                const FieldMap& map) {
        FieldArgs fa{};
        const std::size_t S = sort_field_points(points, m, map);
        fa.points = field_points_.get();
        fa.order = field_order_.get();
        fa.part = field_part_.get();
        fa.centre = tree_args_.centre;
        fa.left = left_.get();
        fa.right = right_.get();
        fa.range = range_.get();
        fa.moments = moments_.get();
        fa.area = area_.get();
        fa.stride = static_cast<std::uint32_t>(S);
        fa.theta = static_cast<float>(t.theta);
        fa.strip_centre = tree_args_.strip_centre;
        fa.strip_child = strip_child_.get();
        fa.strip_range = strip_range_.get();
        fa.strip_moments = tree_args_.strip_moments;
        fa.strip_nodes = static_cast<std::uint32_t>(t.strip_nodes);
        fa.strip_theta = static_cast<float>(t.theta * kStripTheta);
        std::memcpy(fa.frame, t.frame, sizeof(fa.frame));
        return fa;
    }

    // The m field points sorted on the GPU as sort_points sorts them on the host (pf_points_box,
    // pf_points_keys, a pass of pf_sort_count, pf_sort_scan and pf_sort_scatter a byte of the keys,
    // and pf_points_finish), into field_points_ (six float arrays), field_order_ and field_part_;
    // in field_raw_, the points at map.to_solved(p).
    // Returns their padded count. (L40S, a million points: 0.3 ms, against 23 to 27 on the 4
    // vCPUs of a g6e.xlarge.)
    std::size_t sort_field_points(const Vec3d* points, std::size_t m, const FieldMap& map) {
        static_assert(sizeof(Vec3d) == 3 * sizeof(double));
        const std::size_t S = field_padded(m), tiles = (m + kSortTile - 1) / kSortTile;
        const MortonBits mb = morton_bits(m);
        auto mm = static_cast<std::uint32_t>(m), SS = static_cast<std::uint32_t>(S);
        auto index_bits = static_cast<std::uint32_t>(mb.index);
        auto bits = static_cast<std::uint32_t>(mb.axis);
        auto nt = static_cast<std::uint32_t>(tiles);
        CUdeviceptr p = field_raw_.upload(points, m * sizeof(Vec3d));
        CUdeviceptr box = field_box_.ensure(6 * kBoxBlocks * sizeof(double));
        CUdeviceptr key = field_key_.ensure(m * sizeof(std::uint64_t));
        CUdeviceptr out = field_key2_.ensure(m * sizeof(std::uint64_t));
        CUdeviceptr count = field_count_.ensure(kDigits * (tiles + 1) * sizeof(std::uint32_t));
        CUdeviceptr total = count + kDigits * tiles * sizeof(std::uint32_t);
        FieldMap fm = map;
        void* box_args[] = {&p, &mm, &fm, &box};
        run(dev_.points_box, kBoxBlocks, 1, box_args);
        void* key_args[] = {&p, &mm, &fm, &box, &bits, &index_bits, &key};
        run(dev_.points_keys, groups(m), 1, key_args);
        for (std::uint32_t shift = index_bits; shift < index_bits + 3 * bits; shift += 8) {
            void* count_args[] = {&key, &mm, &shift, &count};
            run(dev_.sort_count, tiles, 1, count_args);
            void* scan_args[] = {&count, &nt, &total};
            run(dev_.sort_scan, kDigits, 1, scan_args);
            void* scatter_args[] = {&key, &mm, &shift, &count, &total, &out};
            run(dev_.sort_scatter, tiles, 1, scatter_args);
            std::swap(key, out);
        }
        CUdeviceptr xyz = field_points_.ensure(6 * S * sizeof(float));
        CUdeviceptr order = field_order_.ensure(m * sizeof(std::uint32_t));
        CUdeviceptr part = field_part_.ensure(S);
        void* finish_args[] = {&p, &key, &mm, &SS, &index_bits, &xyz, &order, &part};
        run(dev_.points_finish, groups(S), 1, finish_args);
        return S;
    }

    void set_current() const { dev_.check(dev_.api.cuCtxSetCurrent(dev_.ctx), "context"); }

    // Runs a kernel over gx x gy blocks of kGroup threads.
    void run(CUfunction f, std::size_t gx, std::size_t gy, void** args,
             std::size_t shared = 0) const {
        dev_.check(dev_.api.cuLaunchKernel(f, static_cast<unsigned>(gx), static_cast<unsigned>(gy),
                                           1, kGroup, 1, 1, static_cast<unsigned>(shared),
                                           nullptr, args, nullptr),
                   "launch");
    }
    static std::size_t groups(std::size_t threads) { return (threads + kGroup - 1) / kGroup; }

    // The doublet's precise path (near_doublet in kernels.cu): the pairs that may need it, and for
    // each, the solid angle in double from the 48-bit positions less the float value the kernels
    // use, which pf_pair_omega gives.
    void correct_precise() {
        const std::vector<std::array<std::uint32_t, 2>> pairs = precise_pairs(d_);
        if (pairs.empty()) {
            return;
        }
        auto count = static_cast<std::uint32_t>(pairs.size());
        DeviceBuffer pair(dev_), omega(dev_);
        CUdeviceptr dpair = pair.upload(pairs.data(), pairs.size() * sizeof(pairs[0]));
        CUdeviceptr domega = omega.ensure(pairs.size() * sizeof(float));
        CUdeviceptr dp = panels_.get(), dx = tx_.get(), dy = ty_.get(), dz = tz_.get();
        void* args[] = {&dp, &dx, &dy, &dz, &dpair, &count, &domega, &params_};
        run(dev_.pair_omega, groups(count), 1, args);
        std::vector<float> omegas(pairs.size());
        dev_.check(dev_.api.cuMemcpyDtoH(omegas.data(), domega, omegas.size() * sizeof(float)),
                   "download");
        // The rows that hold the targets' potentials: at trailing edges those of their own.
        const auto row_of = [&](std::uint32_t i) {
            const bool trailing = i >= d_.trailing_begin && i < d_.trailing_end;
            return static_cast<std::uint32_t>(trailing ? d_.potential_row(i) : i);
        };
        // By row (the pairs' order) for pf_finish, and by panel for pf_correct_t.
        std::vector<std::uint32_t> col(pairs.size()), target(d_.rows + 1, 0), panel(d_.n + 1, 0);
        std::vector<double> val(pairs.size());
        for (std::size_t e = 0; e < pairs.size(); ++e) {
            const auto [i, j] = pairs[e];
            col[e] = j;
            val[e] = precise_solid_angle(d_, i, j) - omegas[e];
            ++target[row_of(i) + 1];
            ++panel[j + 1];
        }
        std::partial_sum(target.begin(), target.end(), target.begin());
        std::partial_sum(panel.begin(), panel.end(), panel.begin());
        std::vector<std::uint32_t> row(pairs.size()), at(panel.begin(), panel.end() - 1);
        std::vector<double> tval(pairs.size());
        for (std::size_t e = 0; e < pairs.size(); ++e) {
            const std::uint32_t q = at[pairs[e][1]]++;
            row[q] = row_of(pairs[e][0]);
            tval[q] = val[e];
        }
        fix_pairs_ = pairs.size();
        fix_target_.upload(target);
        fix_col_.upload(col);
        fix_val_.upload(val);
        fix_panel_.upload(panel);
        fix_row_.upload(row);
        fix_tval_.upload(tval);
    }

    // out_ (k x rows, sorted) = A s for the k strength vectors in s_ (k x n, float, sorted) and
    // the strips' strengths in sw_, row by row: trailing edges' potentials are not added yet.
    void apply_sorted(int k) {
        CUdeviceptr ds = s_.get(), dsw = sw_.get();
        CUdeviceptr dp = panels_.get(), dx = tx_.get(), dy = ty_.get(), dz = tz_.get();
        CUdeviceptr dst = strips_.get();
        const std::size_t splits = tree_ ? tree_splits_ : splits_;
        CUdeviceptr dslots = split_slots(k, splits);
        if (tree_) {
            compute_moments(ds, k, true);
            compute_strip_moments(*tree_, dsw, k);
            void* args[] = {&dp,  &dx,     &dy,      &dz,         &ds, &dst,
                            &dsw, &dslots, &params_, &tree_args_, &dq_};
            launch(&Operators::apply_tree, k, args, splits, ds);
        } else {
            void* args[] = {&dp, &dx, &dy, &dz, &ds, &dst, &dsw, &dslots, &params_, &dq_};
            launch(&Operators::apply, k, args, splits, ds);
        }
    }

    // out_ = A v for k vectors already on the GPU (double, sorted).
    void apply_vectors(Vectors v, int k) {
        auto n = static_cast<std::uint32_t>(d_.n), strips = static_cast<std::uint32_t>(d_.strips.size());
        CUdeviceptr ds = s_.ensure(static_cast<std::size_t>(k) * d_.n * sizeof(float));
        CUdeviceptr dsw = sw_.ensure(static_cast<std::size_t>(k) * strips * sizeof(float));
        CUdeviceptr unknown = unknown_.get();
        void* to_float[] = {&v, &unknown, &ds, &n};
        run(dev_.to_float, groups(n), static_cast<std::size_t>(k), to_float);
        if (strips > 0) {
            CUdeviceptr up = strip_upper_.get(), lo = strip_lower_.get();
            void* args[] = {&ds, &up, &lo, &dsw, &n, &strips};
            run(dev_.strip_strengths, groups(strips), static_cast<std::size_t>(k), args);
        }
        apply_sorted(k);
        add_potentials(out_.get(), k, true);
    }

    // Each trailing edge's row of out (k x rows, double, on the GPU) gains the potentials it adds
    // (weighted), as scatter_sorted's; or its own target's alone, for sums over a target's rows.
    void add_potentials(CUdeviceptr out, int k, bool weighted) {
        if (d_.rows == d_.npad) {
            return;
        }
        CUdeviceptr beside = weighted ? beside_.get() : 0;
        auto first = static_cast<std::uint32_t>(d_.trailing_begin);
        auto m = static_cast<std::uint32_t>(d_.m), rows = static_cast<std::uint32_t>(d_.rows);
        auto extra = static_cast<std::uint32_t>(d_.rows - d_.npad);
        void* args[] = {&out, &beside, &first, &m, &rows, &extra};
        run(dev_.add_potentials, groups(d_.m - d_.trailing_begin), static_cast<std::size_t>(k),
            args);
    }

    // The block preconditioner (src/backends/blocks.hpp), assembled and factored on the GPU.
    struct Blocks {
        explicit Blocks(Device& dev)
            : offset(dev), panel(dev), matrix(dev), factors(dev), perm(dev), core_size(dev),
              strip_offset(dev), strip_of(dev), in(dev), out(dev), unknown_offset(dev),
              unknown_row(dev) {}
        double reach = 0;
        std::size_t count = 0, max_size = 0;
        DeviceBuffer offset, panel, matrix, factors, perm, core_size, strip_offset, strip_of;
        DeviceBuffer in, out;  // precondition_host's vectors
        // pf_block_gather_t's: each unknown's rows of the blocks (of `rows`), in the blocks' order.
        DeviceBuffer unknown_offset, unknown_row;
        std::size_t rows = 0;
        [[nodiscard]] BlockArgs args() const {
            return {offset.get(), panel.get(), matrix.get(), factors.get(), perm.get()};
        }
    };

    Blocks& blocks(double reach) {
        if (blocks_ && blocks_->reach == reach) {
            return *blocks_;
        }
        const BlockLayout layout = make_blocks(d_, kBlockCore, reach, kBlockCap);
        auto b = std::make_unique<Blocks>(dev_);
        b->reach = reach;
        b->count = layout.blocks();
        b->max_size = layout.max_size;
        b->offset.upload(layout.offset);
        b->panel.upload(layout.panel);
        b->matrix.upload(layout.matrix);
        b->core_size.upload(layout.core_size);
        b->strip_offset.upload(layout.strip_offset);
        b->strip_of.upload(layout.strip_of);
        b->factors.ensure(layout.matrix.back() * sizeof(float));
        b->perm.ensure(layout.panel.size() * sizeof(std::uint32_t));
        {
            b->rows = layout.panel.size();
            const auto unknown = [&](std::uint32_t p) {
                return d_.unknown.empty() ? p : d_.unknown[p];
            };
            std::vector<std::uint32_t> offset(d_.m + 1, 0), row(b->rows);
            for (const std::uint32_t p : layout.panel) {
                ++offset[unknown(p) + 1];
            }
            std::partial_sum(offset.begin(), offset.end(), offset.begin());
            std::vector<std::uint32_t> at(offset.begin(), offset.end() - 1);
            for (std::size_t r = 0; r < b->rows; ++r) {
                row[at[unknown(layout.panel[r])]++] = static_cast<std::uint32_t>(r);
            }
            b->unknown_offset.upload(offset);
            b->unknown_row.upload(row);
        }
        BlockArgs args = b->args();
        CUdeviceptr dp = panels_.get(), dst = strips_.get();
        CUdeviceptr so = b->strip_offset.get(), sf = b->strip_of.get(), beside = beside_.get();
        auto first = static_cast<std::uint32_t>(d_.trailing_begin);
        auto end = static_cast<std::uint32_t>(d_.trailing_end);
        void* assemble[] = {&dp, &dst, &so, &sf, &args, &params_, &dq_, &beside, &first, &end};
        run(dev_.block_assemble, b->count, groups(b->max_size * b->max_size / 4 + 1), assemble);
        void* lu[] = {&args};
        run(dev_.block_lu, b->count, 1, lu, lu_stage(b->max_size));
        blocks_ = std::move(b);
        return *blocks_;
    }

    // z = M^-1 v for k vectors on the GPU (double, sorted), with the blocks built.
    void precondition(Vectors v, Vectors z, int k) {
        BlockArgs args = blocks_->args();
        CUdeviceptr size = blocks_->core_size.get(), unknown = unknown_.get();
        auto kk = static_cast<std::uint32_t>(k);
        void* a[] = {&args, &size, &unknown, &v, &z, &kk};
        run(dev_.block_solve, blocks_->count, 1, a,
            static_cast<std::size_t>(k) * blocks_->max_size * sizeof(float));
    }

    [[nodiscard]] std::size_t out_count(int k) const {
        return static_cast<std::size_t>(k) * d_.rows;
    }

    // The slots of the operators' kernels' splits for k vectors (launch's), with out_ for their
    // sums.
    CUdeviceptr split_slots(int k, std::size_t splits) {
        out_.ensure(out_count(k) * sizeof(double));
        return slots_.ensure(slot_bytes(k, splits));
    }

    // The targets [first, end) of one launch of an operator, of the sheets' kernels or the plain
    // ones, in `splits` parts, and how far past them their rows are.
    struct Range {
        bool sheets;
        std::size_t first, end, row, splits;
    };
    // An operator's launches: the plain kernels' over the targets before neumann_from_ in `splits`,
    // the sheets' over the others, and the plain ones' again over those whose potentials have rows
    // (PanelData::rows). The last two are few, so they take more splits, up to kMaxNeumannSplits,
    // for their launches to fill the GPU too (a 12k-panel wing's direct sums: 0.59 ms with at most
    // 64, 0.47 with 256).
    [[nodiscard]] std::vector<Range> ranges(std::size_t splits) const {
        std::vector<Range> all;
        const auto add = [&](bool sheets, std::size_t first, std::size_t end, std::size_t row,
                             std::size_t most) {
            if (first < end) {
                all.push_back(
                    {sheets, first, end, row,
                     std::clamp<std::size_t>(splits * d_.npad / (end - first), splits, most)});
            }
        };
        const std::size_t few = std::max(splits, kMaxNeumannSplits);
        add(false, 0, neumann_from_, 0, splits);
        add(true, neumann_from_, d_.npad, 0, few);
        add(false, d_.target(d_.npad), d_.npad, d_.rows - d_.npad, few);
        return all;
    }

    // The bytes split_run's slots take for k values a target, over the ranges of `splits`.
    [[nodiscard]] std::size_t slot_bytes(std::size_t k, std::size_t splits) const {
        std::size_t most = 0;
        for (const Range& r : ranges(splits)) {
            most = std::max(most, r.splits * batch_rows(k, r.splits, r.end - r.first));
        }
        return k * sizeof(double) * most;
    }

    // The targets a batch of split_run takes of `count`: so many that its slots (k values a
    // target and split, sp splits) stay within kSlotDoubles, a multiple of kGroup.
    static std::size_t batch_rows(std::size_t k, std::size_t sp, std::size_t count) {
        return std::min(count, std::max(kGroup, kSlotDoubles / (k * sp) / kGroup * kGroup));
    }

    // Runs kernel f on range r's targets, a target per thread over the grid's x and split over its
    // y, in batches (batch_rows), each split's k sums a target into its slots (slots_, as
    // split_slots or slot_bytes sized them), and pf_finish after each batch: into the targets' rows
    // of out (k columns of d_.rows) the slots' sums in split order, with the precise path's
    // corrections of the strengths `corrected` (on the GPU; 0: none). args holds &prm, whose
    // `first` and `rows` each batch sets.
    void split_run(CUfunction f, Params& prm, void** args, const Range& r, int k, CUdeviceptr out,
                   CUdeviceptr corrected) {
        const std::size_t step = batch_rows(static_cast<std::size_t>(k), r.splits, r.end - r.first);
        CUdeviceptr slots = slots_.get(), s = corrected;
        CUdeviceptr off = corrected != 0 && fix_pairs_ > 0
                              ? fix_target_.get() + r.row * sizeof(std::uint32_t)
                              : 0;
        CUdeviceptr col = fix_col_.get(), val = fix_val_.get();
        out += r.row * sizeof(double);
        auto P = static_cast<std::uint32_t>(r.splits);
        std::uint32_t n = params_.n, stride = static_cast<std::uint32_t>(d_.rows), lanes = 1;
        while (lanes < 32 && lanes * 8 < P) {  // about 8 slots a lane
            lanes *= 2;
        }
        for (std::size_t b = r.first; b < r.end; b += step) {
            prm.first = static_cast<std::uint32_t>(b);
            prm.rows = static_cast<std::uint32_t>(std::min(step, r.end - b));
            run(f, prm.rows / kGroup, r.splits, args);
            std::uint32_t rows = prm.rows, f0 = prm.first;
            void* fin[] = {&slots, &P, &lanes, &rows, &f0, &off, &col, &val, &s, &n, &stride, &out};
            run(dev_.finish, groups(std::size_t{rows} * lanes), static_cast<std::size_t>(k), fin);
        }
        prm.first = 0;
        prm.rows = 0;
    }

    // Launches operator kernel `which` over its ranges, into out_ (split_run). Each split stores
    // its sums in its own slots, which pf_finish adds in order, so that the results repeat bit for
    // bit, with the precise path's corrections of the strengths `corrected` (the doublets', on
    // the GPU; 0: none). args holds &params_ and slots_ (split_slots).
    void launch(Kernels which, int k, void** args, std::size_t splits, CUdeviceptr corrected = 0) {
        for (const Range& r : ranges(splits)) {
            split_run(((r.sheets ? dev_.sheets : dev_.plain).*which)[k], params_, args, r, k,
                      out_.get(), corrected);
        }
    }

    // The treecode's moments of the k strength vectors s (sorted, on the GPU): the leaves from
    // their panels, then the other nodes a level at a time from the deepest.
    void compute_moments(CUdeviceptr s, int k, bool doublet) {
        compute_moments(*tree_, s, k, doublet ? 1 : 0, moments_);
    }

    // The same for tree t, into the buffer `into`, of sources (mode 0), doublets (1), or for the
    // flow field doublets of s less sources of sigma (2, k = 1); tree_args_.moments then points
    // to it.
    void compute_moments(const TreeCode& t, CUdeviceptr s, int k, std::uint32_t mode,
                         DeviceBuffer& into, CUdeviceptr sigma = 0) {
        auto blocks = [](std::size_t threads) {
            return static_cast<unsigned>((threads + kGroup - 1) / kGroup);
        };
        tree_args_.moments =
            into.ensure(static_cast<std::size_t>(k) * t.nodes * kTreeTerms * sizeof(float));
        CUdeviceptr leaves = leaves_.get(), range = leaf_range_.get(), centre = tree_args_.centre;
        CUdeviceptr panels = panels_.get(), area = area_.get(), mom = tree_args_.moments;
        auto count = static_cast<std::uint32_t>(t.leaves.size());
        auto n = static_cast<std::uint32_t>(d_.n), nodes = static_cast<std::uint32_t>(t.nodes);
        auto kk = static_cast<std::uint32_t>(k);
        void* leaf_args[] = {&leaves, &range, &centre, &panels, &area,  &s,
                             &mom,    &count, &n,      &nodes,  &kk,    &mode, &sigma};
        dev_.check(dev_.api.cuLaunchKernel(dev_.leaf_moments, blocks(count * kk), 1, 1, kGroup, 1,
                                           1, 0, nullptr, leaf_args, nullptr),
                   "launch");
        CUdeviceptr left = left_.get(), right = right_.get();
        for (std::size_t lv = 0; lv + 1 < t.level_offset.size(); ++lv) {
            CUdeviceptr level = level_.get() + t.level_offset[lv] * sizeof(std::uint32_t);
            auto c = static_cast<std::uint32_t>(t.level_offset[lv + 1] - t.level_offset[lv]);
            void* args[] = {&level, &left, &right, &centre, &mom, &c, &nodes, &kk};
            dev_.check(dev_.api.cuLaunchKernel(dev_.shift_moments, blocks(c * kk), 1, 1, kGroup,
                                               1, 1, 0, nullptr, args, nullptr),
                       "launch");
        }
    }

    // The strip clusters' moments for the k strength vectors sw (k x strips, on the GPU), into
    // strip_moments_ (tree_args_.strip_moments).
    void compute_strip_moments(const TreeCode& t, CUdeviceptr sw, int k) {
        if (t.strip_nodes == 0) {
            return;
        }
        CUdeviceptr range = strip_range_.get(), offset = strip_table_offset_.get();
        CUdeviceptr table = strip_table_.get();
        CUdeviceptr mom = strip_moments_.ensure(static_cast<std::size_t>(k) * t.strip_nodes *
                                                kTreeTerms * sizeof(float));
        tree_args_.strip_moments = mom;
        auto strips = static_cast<std::uint32_t>(d_.strips.size());
        auto nodes = static_cast<std::uint32_t>(t.strip_nodes);
        void* args[] = {&range, &offset, &table, &sw, &mom, &strips, &nodes};
        run(dev_.strip_moments, nodes, static_cast<std::size_t>(k), args);
    }

    // The clusters on the GPU, for the operators' kernels, the upward pass and the flow field's
    // tree walk; and the panels' areas.
    void upload_clusters(const TreeCode& t) {
        tree_args_.centre = centre_.upload(t.center.data(), t.center.size() * sizeof(float));
        tree_args_.nodes = static_cast<std::uint32_t>(t.nodes);
        area_.upload(d_.area.data(), d_.area.size() * sizeof(float));
        leaves_.upload(t.leaves.data(), t.leaves.size() * sizeof(std::uint32_t));
        leaf_range_.upload(t.leaf_range.data(), t.leaf_range.size() * sizeof(std::uint32_t));
        left_.upload(t.left.data(), t.left.size() * sizeof(std::int32_t));
        right_.upload(t.right.data(), t.right.size() * sizeof(std::int32_t));
        level_.upload(t.level.data(), t.level.size() * sizeof(std::uint32_t));
        std::vector<std::uint32_t> range(2 * t.nodes);
        for (std::size_t a = 0; a < t.nodes; ++a) {
            range[2 * a] = d_.tree[a].begin;
            range[2 * a + 1] = d_.tree[a].end;
        }
        range_.upload(range);
        // The strips' clusters: centres, children and ranges, their unit moments' table, frame.
        tree_args_.strip_nodes = static_cast<std::uint32_t>(t.strip_nodes);
        std::memcpy(tree_args_.frame, t.frame, sizeof(tree_args_.frame));
        if (t.strip_nodes == 0) {
            return;
        }
        tree_args_.strip_centre =
            strip_centre_.upload(t.strip_center.data(), t.strip_center.size() * sizeof(float));
        std::vector<std::int32_t> child(2 * t.strip_nodes);
        for (std::size_t a = 0; a < t.strip_nodes; ++a) {
            child[2 * a] = t.strip_left[a];
            child[2 * a + 1] = t.strip_right[a];
        }
        strip_child_.upload(child);
        strip_range_.upload(t.strip_range);
        strip_table_offset_.upload(t.strip_table_offset);
        strip_table_.upload(t.strip_table);
    }

    // The operators' interaction lists, on the GPU (pf_group_lists) from the clusters on it: a
    // pass counts each group's, their offsets follow on the host, and a second pass writes them.
    // (L40S, 129k panels: two passes of 0.4 ms, against 22 ms on the 4 vCPUs of a g6e.xlarge; the
    // lists differ from the host's by a borderline cluster in a million, as float rounds.)
    void make_lists(const TreeCode& t) {
        const std::size_t groups = d_.npad / kTreeGroup;
        std::vector<std::uint8_t> start(d_.tx.size(), 0);  // where leaves begin (images' too)
        for (std::size_t q = 0; q < t.leaves.size(); ++q) {
            start[t.leaf_range[2 * q]] = 1;
        }
        DeviceBuffer start_buf(dev_), reach(dev_), count(dev_);
        ListArgs la{};
        la.tx = tx_.get(), la.ty = ty_.get(), la.tz = tz_.get();
        la.reach = d_.reach.empty() ? 0 : reach.upload(d_.reach);
        la.start = start_buf.upload(start);
        la.centre = tree_args_.centre, la.left = left_.get(), la.right = right_.get();
        la.range = range_.get();
        la.strip_centre = tree_args_.strip_centre, la.strip_child = strip_child_.get();
        la.strip_range = strip_range_.get();
        la.count = count.ensure(4 * groups * sizeof(std::uint32_t));
        la.targets = static_cast<std::uint32_t>(d_.m == d_.n ? d_.npad : d_.m);
        la.groups = static_cast<std::uint32_t>(groups);
        la.strip_nodes = static_cast<std::uint32_t>(t.strip_nodes);
        la.theta = static_cast<float>(t.theta);
        la.sheet_theta = static_cast<float>(kSheetTheta);
        la.strip_theta = static_cast<float>(kStripTheta);
        la.e[0] = t.frame[6], la.e[1] = t.frame[7], la.e[2] = t.frame[8];
        void* args[] = {&la};
        run(dev_.group_lists, groups * 32 / kGroup + 1, 1, args);
        std::vector<std::uint32_t> c(4 * groups);
        dev_.check(dev_.api.cuMemcpyDtoH(c.data(), la.count, c.size() * sizeof(std::uint32_t)),
                   "download");
        // Offsets: the far and near lists' own; the strip lists' as one array (TreeArgs).
        std::vector<std::uint32_t> fo(groups + 1, 0), no(groups + 1, 0), sl(2 * (groups + 1), 0);
        for (std::size_t g = 0; g < groups; ++g) {
            fo[g + 1] = fo[g] + c[4 * g];
            no[g + 1] = no[g] + c[4 * g + 1];
            sl[g + 1] = sl[g] + c[4 * g + 2];
            sl[groups + 2 + g] = sl[groups + 1 + g] + c[4 * g + 3];
        }
        const std::uint32_t strip_far = sl[groups], strip_near = sl[2 * groups + 1];
        const auto head = static_cast<std::uint32_t>(sl.size());
        for (std::size_t q = 0; q <= groups; ++q) {
            sl[q] += head;
            sl[groups + 1 + q] += head + strip_far;
        }
        tree_args_.far_offset = la.far_offset = far_offset_.upload(fo);
        tree_args_.far = la.far = far_.ensure((fo[groups] + 1) * sizeof(std::uint32_t));
        tree_args_.near_offset = la.near_offset = near_offset_.upload(no);
        tree_args_.near = la.near = near_.ensure((no[groups] + 1) * sizeof(std::uint32_t));
        const std::size_t sl_size = sl.size() + strip_far + strip_near;
        tree_args_.strip_lists = la.strip_lists =
            strip_lists_.ensure(sl_size * sizeof(std::uint32_t));
        dev_.check(dev_.api.cuMemcpyHtoD(la.strip_lists, sl.data(), sl.size() * sizeof(sl[0])),
                   "upload");
        tree_args_.groups = la.groups;
        la.fill = 1;
        run(dev_.group_lists, groups * 32 / kGroup + 1, 1, args);
    }

    // The tree for the flow field: the operators', else one of its own without their lists, made
    // on first use; null if dense sums were asked for.
    const TreeCode* field_tree() {
        if (tree_ || field_theta_ <= 0) {
            return tree_.get();
        }
        if (!field_tree_) {
            field_tree_ = std::make_unique<TreeCode>(make_treecode(d_, field_theta_, 0));
            upload_clusters(*field_tree_);
        }
        return field_tree_.get();
    }

    // y (k x m, original order) <- the results (k x rows, sorted).
    void scatter(int k, double* y) {
        const std::size_t count = out_count(k);
        double* o = hout_.ensure(count);
        dev_.check(dev_.api.cuMemcpyDtoH(o, out_.get(), count * sizeof(double)), "download");
        scatter_sorted(d_, o, k, y);
    }

    Device& dev_;
    PanelData d_;
    std::size_t splits_ = 1, tree_splits_ = 1;
    Params params_{};
    DeviceBuffer panels_, tx_, ty_, tz_, tlo_, q_, strips_, s_, sw_, sigma_, points_, out_;
    DeviceBuffer slots_;    // the operators' kernels' splits' sums (launch)
    DeviceBuffer unknown_;  // PanelData::unknown, unallocated (null) without mirror images
    // The precise path's corrections (correct_precise): by row, each pair's panel and value;
    // by panel, each pair's row and value.
    DeviceBuffer fix_target_, fix_col_, fix_val_, fix_panel_, fix_row_, fix_tval_;
    DeviceBuffer beside_;  // PanelData::beside, unallocated (null) without trailing edges
    std::size_t fix_pairs_ = 0;
    CUdeviceptr dq_ = 0;  // the targets' Neumann vectors (float4), or null without thin sheets
    std::size_t neumann_from_ = 0;  // the first target of the Neumann kernels' launch
    double field_theta_ = 0;  // the flow field's (field_theta)
    std::unique_ptr<TreeCode> tree_, field_tree_;
    TreeArgs tree_args_{};
    DeviceBuffer centre_, far_offset_, far_, near_offset_, near_, area_, moments_;
    DeviceBuffer leaves_, leaf_range_, left_, right_, level_, range_;
    DeviceBuffer field_points_, field_order_, field_part_;
    DeviceBuffer field_raw_, field_box_, field_key_, field_key2_, field_count_;
    DeviceBuffer strip_upper_, strip_lower_;
    DeviceBuffer strip_centre_, strip_lists_, strip_child_, strip_range_, strip_table_offset_;
    DeviceBuffer strip_table_, strip_moments_;
    std::unique_ptr<Blocks> blocks_;
    std::unique_ptr<Adjoint> adjoint_;
    HostBuffer<float> hs_, hsw_;
    HostBuffer<double> hout_;
    std::mutex mutex_;  // one operation at a time: the buffers are shared
};

// GMRES's vectors on the GPU, in the panels' sorted order (GMRES does not depend on the order):
// every operation on them runs as kernels, and only the small Hessenberg algebra stays on the
// host, with one download of its coefficients per step. Preconditioned flexibly: the basis's
// preconditioned vectors Z_j = M^-1 V_j are kept and x += Z y, which needs no further
// application of M^-1 and holds even though M^-1 is applied in float. Transposed, it solves the
// adjoint systems A^T x = b, preconditioned by M^-T.
class CudaKrylov final : public Krylov {
public:
    // From x0 (k vectors, original order), or from zero if null.
    CudaKrylov(CudaBackend& be, const double* b, const double* x0, int k, int restart, double reach,
               bool transposed)
        : be_(be), n_(be.d_.m), k_(static_cast<std::size_t>(k)),
          m_(static_cast<std::size_t>(restart)), chunks_((n_ + kChunk - 1) / kChunk),
          hstride_(2 * (m_ + 1) + 1), reach_(reach), transposed_(transposed), zero_(x0 == nullptr),
          b_(be.dev_), x_(be.dev_), v_(be.dev_), z_(be.dev_), part_(be.dev_), h_(be.dev_),
          y_(be.dev_) {
        const std::lock_guard lock(be_.mutex_);
        be_.set_current();
        std::vector<double> sorted(k_ * n_);
        bnorm_.assign(k_, 0.0);
        for (std::size_t c = 0; c < k_; ++c) {
            for (std::size_t s = 0; s < n_; ++s) {
                sorted[c * n_ + s] = b[c * n_ + be.d_.order[s]];
            }
            for (std::size_t i = 0; i < n_; ++i) {
                bnorm_[c] += b[c * n_ + i] * b[c * n_ + i];
            }
            bnorm_[c] = std::sqrt(bnorm_[c]);
        }
        b_.upload(sorted);
        if (x0 != nullptr) {
            for (std::size_t c = 0; c < k_; ++c) {
                for (std::size_t s = 0; s < n_; ++s) {
                    sorted[c * n_ + s] = x0[c * n_ + be.d_.order[s]];
                }
            }
            x_.upload(sorted);
        } else {
            x_.ensure(k_ * n_ * sizeof(double));
            be_.dev_.check(be_.dev_.api.cuMemsetD8(x_.get(), 0, x_.size()), "memset");
        }
        v_.ensure(k_ * (m_ + 1) * n_ * sizeof(double));
        part_.ensure(k_ * (m_ + 1) * chunks_ * sizeof(double));
        h_.ensure(k_ * hstride_ * sizeof(double));
        y_.ensure(m_ * sizeof(double));
        hh_.resize(k_ * hstride_);
    }

    void b_norms(double* out) override { std::copy(bnorm_.begin(), bnorm_.end(), out); }

    void restart(std::span<const int> systems, double* beta) override {
        const std::lock_guard lock(be_.mutex_);
        be_.set_current();
        const std::size_t na = systems.size();
        if (zero_) {
            // A x = 0 for x = 0.
            const std::size_t bytes = be_.out_count(static_cast<int>(na)) * sizeof(double);
            be_.dev_.check(be_.dev_.api.cuMemsetD8(be_.out_.ensure(bytes), 0, bytes), "memset");
        } else {
            apply(vectors(x_, n_, 0, systems), na);
        }
        Vectors b = vectors(b_, n_, 0, systems), v0 = basis(0, systems);
        CUdeviceptr y = be_.out_.get(), part = part_.get();
        auto stride = static_cast<std::uint32_t>(be_.d_.rows), n = static_cast<std::uint32_t>(n_);
        void* args[] = {&b, &y, &stride, &v0, &n, &part};
        be_.run(be_.dev_.gm_residual, chunks_, na, args);
        sum(1, na, kNorm());
        scale(v0, na);
        download(na);
        for (std::size_t q = 0; q < na; ++q) {
            beta[q] = std::sqrt(hh_[q * hstride_ + kNorm()]);
        }
    }

    void step(std::span<const int> systems, int j, double* h) override {
        const std::lock_guard lock(be_.mutex_);
        be_.set_current();
        const std::size_t na = systems.size(), jj = static_cast<std::size_t>(j);
        Vectors in = basis(jj, systems);
        if (preconditioned_) {
            const Vectors z = vectors(z_, m_ * n_, jj * n_, systems);
            if (transposed_) {
                be_.precondition_transposed(in, z, static_cast<int>(na));
            } else {
                be_.precondition(in, z, static_cast<int>(na));
            }
            in = z;
        }
        apply(in, na);
        Vectors w;
        for (std::size_t q = 0; q < na; ++q) {
            w.p[q] = be_.out_.get() + q * be_.d_.rows * sizeof(double);
        }
        // Classical Gram-Schmidt twice: w's coefficients on V_0 .. V_j (h1), subtracted, again
        // (h2), subtracted, and the norm of what is left.
        Vectors all = basis(0, systems), next = basis(jj + 1, systems);
        auto count = static_cast<std::uint32_t>(jj + 1), n = static_cast<std::uint32_t>(n_);
        CUdeviceptr part = part_.get();
        void* dots[] = {&all, &count, &w, &n, &part};
        be_.run(be_.dev_.gm_dots, chunks_, na, dots);
        sum(count, na, kH1());
        subtract(all, count, kH1(), w, next, na, false);
        sum(count, na, kH2());
        subtract(all, count, kH2(), next, next, na, true);
        sum(1, na, kNorm());
        scale(next, na);
        download(na);
        for (std::size_t q = 0; q < na; ++q) {
            const double* hq = hh_.data() + q * hstride_;
            for (std::size_t l = 0; l <= jj; ++l) {
                h[q * (jj + 2) + l] = hq[kH1() + l] + hq[kH2() + l];
            }
            h[q * (jj + 2) + jj + 1] = std::sqrt(hq[kNorm()]);
        }
    }

    void update(int system, const double* y, int count) override {
        const std::lock_guard lock(be_.mutex_);
        be_.set_current();
        zero_ = false;
        const auto sys = static_cast<std::size_t>(system);
        CUdeviceptr dy = y_.upload(y, static_cast<std::size_t>(count) * sizeof(double));
        CUdeviceptr x = x_.get() + sys * n_ * sizeof(double);
        CUdeviceptr z = preconditioned_ ? z_.get() + sys * m_ * n_ * sizeof(double)
                                        : v_.get() + sys * (m_ + 1) * n_ * sizeof(double);
        auto cnt = static_cast<std::uint32_t>(count), n = static_cast<std::uint32_t>(n_);
        void* args[] = {&x, &z, &dy, &cnt, &n};
        be_.run(be_.dev_.gm_update, CudaBackend::groups(n_), 1, args);
    }

    bool precondition() override {
        if (reach_ <= 0) {
            return false;
        }
        const std::lock_guard lock(be_.mutex_);
        be_.set_current();
        be_.blocks(reach_);
        z_.ensure(k_ * m_ * n_ * sizeof(double));
        preconditioned_ = true;
        return true;
    }

    void solution(double* x) override {
        const std::lock_guard lock(be_.mutex_);
        be_.set_current();
        std::vector<double> sorted(k_ * n_);
        be_.dev_.check(
            be_.dev_.api.cuMemcpyDtoH(sorted.data(), x_.get(), sorted.size() * sizeof(double)),
            "download");
        for (std::size_t c = 0; c < k_; ++c) {
            for (std::size_t s = 0; s < n_; ++s) {
                x[c * n_ + be_.d_.order[s]] = sorted[c * n_ + s];
            }
        }
    }

private:
    // out_ = A v or A^T v.
    void apply(Vectors v, std::size_t na) {
        if (transposed_) {
            be_.apply_transposed_vectors(v, static_cast<int>(na));
        } else {
            be_.apply_vectors(v, static_cast<int>(na));
        }
    }

    // Where each active system's sums go in h_ (hstride_ doubles per active system).
    [[nodiscard]] static std::size_t kH1() { return 0; }
    [[nodiscard]] std::size_t kH2() const { return m_ + 1; }
    [[nodiscard]] std::size_t kNorm() const { return 2 * (m_ + 1); }

    // Vector `offset` of each listed system's run of `stride` doubles in buf.
    static Vectors vectors(const DeviceBuffer& buf, std::size_t stride, std::size_t offset,
                           std::span<const int> systems) {
        Vectors v;
        for (std::size_t q = 0; q < systems.size(); ++q) {
            v.p[q] = buf.get() +
                     (static_cast<std::size_t>(systems[q]) * stride + offset) * sizeof(double);
        }
        return v;
    }
    [[nodiscard]] Vectors basis(std::size_t j, std::span<const int> systems) const {
        return vectors(v_, (m_ + 1) * n_, j * n_, systems);
    }

    // h_[q * hstride_ + at + l] = the sum of part_'s chunks for item (q, l), l < count.
    void sum(std::uint32_t count, std::size_t na, std::size_t at) {
        CUdeviceptr part = part_.get(), out = h_.get() + at * sizeof(double);
        auto chunks = static_cast<std::uint32_t>(chunks_);
        auto items = static_cast<std::uint32_t>(count * na);
        auto stride = static_cast<std::uint32_t>(hstride_);
        void* args[] = {&part, &count, &chunks, &items, &out, &stride};
        be_.run(be_.dev_.gm_sum, CudaBackend::groups(items), 1, args);
    }

    // w_out = w_in - sum_l h_l V_l with h at h_ + at; then parts of w_out's dot products with V_l,
    // or of its squared norm.
    void subtract(Vectors all, std::uint32_t count, std::size_t at, Vectors w_in, Vectors w_out,
                  std::size_t na, bool norm) {
        CUdeviceptr h = h_.get() + at * sizeof(double), part = part_.get();
        auto stride = static_cast<std::uint32_t>(hstride_), n = static_cast<std::uint32_t>(n_);
        auto last = static_cast<std::uint32_t>(norm);
        void* args[] = {&all, &count, &h, &stride, &w_in, &w_out, &n, &part, &last};
        be_.run(be_.dev_.gm_subtract, chunks_, na, args);
    }

    // v /= the norm in h_.
    void scale(Vectors v, std::size_t na) {
        CUdeviceptr norm2 = h_.get() + kNorm() * sizeof(double);
        auto stride = static_cast<std::uint32_t>(hstride_), n = static_cast<std::uint32_t>(n_);
        void* args[] = {&v, &norm2, &stride, &n};
        be_.run(be_.dev_.gm_scale, CudaBackend::groups(n_), na, args);
    }

    void download(std::size_t na) {
        be_.dev_.check(be_.dev_.api.cuMemcpyDtoH(hh_.data(), h_.get(),
                                                 na * hstride_ * sizeof(double)),
                       "download");
    }

    CudaBackend& be_;
    std::size_t n_, k_, m_, chunks_, hstride_;
    double reach_;
    bool transposed_;
    bool zero_;  // x is zero (no update yet, and no x0)
    bool preconditioned_ = false;
    std::vector<double> bnorm_, hh_;
    DeviceBuffer b_, x_, v_, z_, part_, h_, y_;
};

std::unique_ptr<Krylov> CudaBackend::krylov(const double* b, int k, int restart, double radius) {
    if (k < 1 || k > kMaxK || restart < 1 || restart + 1 > kMaxBasis) {
        return nullptr;
    }
    return std::make_unique<CudaKrylov>(*this, b, nullptr, k, restart, radius, false);
}

std::unique_ptr<Krylov> CudaBackend::krylov_transposed(const double* b, const double* x0, int k,
                                                       int restart, double radius) {
    if (k < 1 || k > kMaxK || restart < 1 || restart + 1 > kMaxBasis) {
        return nullptr;
    }
    return std::make_unique<CudaKrylov>(*this, b, x0, k, restart, radius, true);
}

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
