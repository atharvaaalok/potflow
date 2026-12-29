// The Metal backend: the shared kernels on Apple GPUs, in unified memory (no copies).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/blocks.hpp"
#include "backends/panel_data.hpp"
#include "backends/shape_terms.hpp"
#include "backends/treecode.hpp"
#include "core/backend.hpp"
#include "core/parallel.hpp"

namespace potflow::detail {
namespace {

// The kernel source: the shared headers and kernels.metal, embedded at build time a file per
// string.
const char* const kSourceParts[] = {
#include "metal_source.inc"
};

std::string kernel_source() {
    std::string s;
    for (const char* part : kSourceParts) {
        s += part;
    }
    return s;
}

constexpr int kMaxK = 6;
constexpr std::size_t kGroup = 256; // threads per thread group, as in kernels.metal
constexpr std::size_t kPanelWidth = 16;  // columns the block LU factors at a time, as there

struct Params {
    std::uint32_t n, npad, strips, m;
    float dir[3];
    std::uint32_t nodes, first, out, stride;
    float theta;
    float frame[9];
    std::uint32_t strip_nodes;
    float strip_theta;
    std::uint32_t row, trailing_begin, trailing_end;
};

// The device and compiled pipelines, made once per process: compiling takes a few hundred ms.
// The operator pipelines for each right-hand side count k.
struct Pipelines {
    id<MTLComputePipelineState> apply[kMaxK + 1] = {};
    id<MTLComputePipelineState> source[kMaxK + 1] = {};
    id<MTLComputePipelineState> apply_tree[kMaxK + 1] = {};
    id<MTLComputePipelineState> source_tree[kMaxK + 1] = {};
};
using Kernels = id<MTLComputePipelineState> (Pipelines::*)[kMaxK + 1];  // one operator, each k

// The block preconditioner's: assembly (with Neumann rows compiled in, or not), LU, solve.
struct BlockPipelines {
    id<MTLComputePipelineState> assemble[2] = {}, lu = nil, solve = nil;
};

struct Device {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    Pipelines plain;
    id<MTLComputePipelineState> leaf_moments = nil, shift_moments = nil;
    id<MTLComputePipelineState> velocity = nil, velocity_tree = nil;
    std::string error;

    Device() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                error = "no Metal device";
                return;
            }
            queue = [device newCommandQueue];
            MTLCompileOptions* opts = [MTLCompileOptions new];
            // Metal 3 (macOS 13), the oldest the package supports: left unset, the language is
            // the one the host program was built for (the Python interpreter's, an older one
            // than the library's), so the kernels would compile here but not there.
            opts.languageVersion = MTLLanguageVersion3_0;
            // The kernels' accuracy depends on IEEE float semantics (float-float sums,
            // cancellation-free rewrites).
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            NSError* err = nil;
            lib = [device newLibraryWithSource:@(kernel_source().c_str()) options:opts error:&err];
            if (lib == nil) {
                error = std::string("Metal kernels failed to compile: ") +
                        err.localizedDescription.UTF8String;
                return;
            }
            plain = pipelines(false);
            velocity = pipeline(@"pf_velocity", 1);
            velocity_tree = pipeline(@"pf_velocity_tree", 1);
            leaf_moments = pipeline(@"pf_leaf_moments", 1);
            shift_moments = pipeline(@"pf_shift_moments", 1);
        }
    }

    Pipelines pipelines(bool sheets) {
        Pipelines p;
        for (int k = 1; k <= kMaxK; ++k) {
            const auto kk = static_cast<std::uint32_t>(k);
            p.apply[k] = pipeline(@"pf_apply", kk, sheets);
            p.source[k] = pipeline(@"pf_source", kk, sheets);
            p.apply_tree[k] = pipeline(@"pf_apply_tree", kk, sheets);
            p.source_tree[k] = pipeline(@"pf_source_tree", kk, sheets);
        }
        return p;
    }

    // The block preconditioner's, built on first use.
    const BlockPipelines& block_pipelines() {
        std::call_once(blocks_once_, [this] {
            @autoreleasepool {
                blocks_.assemble[0] = pipeline(@"pf_block_assemble", 1);
                blocks_.assemble[1] = pipeline(@"pf_block_assemble", 1, true);
                blocks_.lu = pipeline(@"pf_block_lu", 1);
                blocks_.solve = pipeline(@"pf_block_solve", 1);
            }
        });
        if (!ok()) {
            throw std::runtime_error("potflow: Metal kernels failed to compile: " + error);
        }
        return blocks_;
    }

    // The pipelines with Neumann rows compiled in, built on first use.
    const Pipelines& sheet_pipelines() {
        std::call_once(sheets_once_, [this] {
            @autoreleasepool {
                sheets_ = pipelines(true);
            }
        });
        if (!ok()) {
            throw std::runtime_error("potflow: Metal kernels failed to compile: " + error);
        }
        return sheets_;
    }

    id<MTLComputePipelineState> pipeline(NSString* name, std::uint32_t k, bool sheets = false) {
        return compile(name, k, sheets, error);
    }

    // Gradients' pipeline `name` (the operators' transposes), compiled on first use.
    id<MTLComputePipelineState> adjoint(NSString* name, std::uint32_t k, bool sheets = false) {
        const std::lock_guard<std::mutex> lock(adjoint_mutex_);
        id<MTLComputePipelineState> __strong& ps =
            adjoint_[std::string(name.UTF8String) + (sheets ? "+" : "-") + std::to_string(k)];
        if (ps == nil) {
            @autoreleasepool {
                std::string why;
                ps = compile(name, k, sheets, why);
                if (ps == nil) {
                    throw std::runtime_error("potflow: Metal kernel failed to compile: " + why);
                }
            }
        }
        return ps;
    }

    [[nodiscard]] bool ok() const { return error.empty(); }

    static Device& get() {
        static Device d;
        return d;
    }

private:
    // Kernel `name` for k vectors, with Neumann rows compiled in or not; nil, and why, if it
    // fails.
    id<MTLComputePipelineState> compile(NSString* name, std::uint32_t k, bool sheets,
                                        std::string& why) {
        MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&k type:MTLDataTypeUInt atIndex:0];
        if (sheets) {
            [cv setConstantValue:&sheets type:MTLDataTypeBool atIndex:1];
        }
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:cv error:&err];
        if (fn == nil) {
            why = err.localizedDescription.UTF8String;
            return nil;
        }
        id<MTLComputePipelineState> ps = [device newComputePipelineStateWithFunction:fn error:&err];
        if (ps == nil) {
            why = err.localizedDescription.UTF8String;
        }
        return ps;
    }

    std::once_flag sheets_once_, blocks_once_;
    Pipelines sheets_;
    BlockPipelines blocks_;
    std::mutex adjoint_mutex_;
    std::map<std::string, id<MTLComputePipelineState>> adjoint_;
};

class MetalBackend final : public Backend {
public:
    // Each group's lists are split over several SIMD-groups, which keeps the GPU full and evens
    // out the groups' unequal work (M4 Max, 129k panels: 8.8 ms unsplit, 5.5 in 8 splits; 12k:
    // 1.2 and 0.5).
    static constexpr std::size_t kTreeSplits = 8;
    static constexpr std::size_t kMaxNeumannSplits = 32;
    static constexpr std::size_t kNoTarget = std::size_t{1} << 31; // past every target

    MetalBackend(const Geometry& g, const BackendOptions& options, Device& dev)
        : dev_(dev), d_(make_panel_data(g, options.far_field_ratio, kGroup)),
          neumann_from_(d_.npad), field_theta_(field_theta(options)) {
        if (const double theta = tree_theta_for(options, d_.n); theta > 0) {
            tree_ = std::make_unique<TreeCode>(make_treecode(d_, theta, kTreeLists));
            const TreeCode& t = *tree_;
            upload_clusters(t);
            far_offset_ = buffer(t.far_offset.data(), t.far_offset.size() * sizeof(std::uint32_t));
            far_ = buffer(t.far.data(), t.far.size() * sizeof(std::uint32_t));
            near_offset_ =
                buffer(t.near_offset.data(), t.near_offset.size() * sizeof(std::uint32_t));
            near_ = buffer(t.near.data(), t.near.size() * sizeof(std::uint32_t));
            params_.nodes = static_cast<std::uint32_t>(t.nodes);
            // The strip lists as one array: far offsets, near offsets, far, near.
            const std::size_t groups = t.strip_far_offset.size() - 1;
            std::vector<std::uint32_t> sl(2 * (groups + 1));
            const auto base_far = static_cast<std::uint32_t>(sl.size());
            const auto base_near = static_cast<std::uint32_t>(base_far + t.strip_far.size());
            for (std::size_t q = 0; q <= groups; ++q) {
                sl[q] = base_far + t.strip_far_offset[q];
                sl[groups + 1 + q] = base_near + t.strip_near_offset[q];
            }
            sl.insert(sl.end(), t.strip_far.begin(), t.strip_far.end());
            sl.insert(sl.end(), t.strip_near.begin(), t.strip_near.end());
            strip_lists_ = buffer(sl.data(), sl.size() * sizeof(std::uint32_t));
            tree_splits_ = kTreeSplits;
        }
        // Small problems split each target's panel sum over several thread groups, so that the
        // GPU has enough threads in flight.
        const std::size_t want = 64 * 1024;
        splits_ =
            std::clamp<std::size_t>(want / d_.npad, 1, std::max<std::size_t>(1, d_.n / kGroup));
        panels_ = buffer(d_.panels.data(), d_.panels.size() * sizeof(PanelRecord));
        // Every panel's target data: the blocks' rows take mirror images' too.
        const std::size_t targets = d_.tx.size();
        tx_ = buffer(d_.tx.data(), targets * sizeof(float));
        ty_ = buffer(d_.ty.data(), targets * sizeof(float));
        tz_ = buffer(d_.tz.data(), targets * sizeof(float));
        tlo_ = buffer(nullptr, targets * 4 * sizeof(float));
        auto* tl = static_cast<float*>(tlo_.contents);
        for (std::size_t s = 0; s < targets; ++s) {
            tl[4 * s] = d_.lx[s];
            tl[4 * s + 1] = d_.ly[s];
            tl[4 * s + 2] = d_.lz[s];
            tl[4 * s + 3] = 0.0f;
        }
        lo_ = buffer(d_.lo.data(), d_.lo.size() * sizeof(PanelLo));
        if (!d_.qx.empty()) {
            q_ = buffer(nullptr, targets * 4 * sizeof(float));
            auto* q = static_cast<float*>(q_.contents);
            for (std::size_t s = 0; s < targets; ++s) {
                q[4 * s] = d_.qx[s];
                q[4 * s + 1] = d_.qy[s];
                q[4 * s + 2] = d_.qz[s];
                q[4 * s + 3] = d_.reach[s];
            }
            // Neumann rows come last (make_panel_data keeps them apart): the targets from the
            // thread group that holds the first take the kernels with them, the others the plain
            // ones, whose registers and paths they do not burden, in concurrent dispatches (M4 Max,
            // 129k-panel wing with 1.9% of its rows Neumann: operators 2% slower than with none,
            // where all targets taking them are 8-11% slower).
            std::size_t first = 0;
            while (first < d_.m && d_.qx[first] == 0.0f && d_.qy[first] == 0.0f &&
                   d_.qz[first] == 0.0f) {
                ++first;
            }
            neumann_from_ = first / kGroup * kGroup;
            sheets_ = &dev.sheet_pipelines();
        } else {
            q_ = buffer(nullptr, 16);  // bound but unread
        }
        strips_ = buffer(d_.strips.data(),
                         std::max<std::size_t>(1, d_.strips.size()) * sizeof(StripRecord));
        params_.n = static_cast<std::uint32_t>(d_.n);
        params_.npad = static_cast<std::uint32_t>(d_.npad);
        params_.strips = static_cast<std::uint32_t>(d_.strips.size());
        params_.m = 0;
        params_.trailing_begin = static_cast<std::uint32_t>(d_.trailing_begin);
        params_.trailing_end = static_cast<std::uint32_t>(d_.trailing_end);
        beside_ = buffer(d_.beside.data(), d_.beside.size() * sizeof(d_.beside[0]));
        std::memcpy(params_.dir, d_.dir, sizeof(params_.dir));
    }

    [[nodiscard]] std::string name() const override {
        return std::string("metal-") + dev_.device.name.UTF8String + (tree_ ? "-tree" : "");
    }

    void apply(const double* mu, double* y, int k) override {
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const auto kz = static_cast<std::size_t>(kk),
                       off = static_cast<std::size_t>(done) * d_.m;
            float* s = floats(s_, kz * d_.n);
            gather_sorted(d_, mu + off, kk, s);
            float* sw = floats(sw_, kz * d_.strips.size() + 1);
            strip_strengths(d_, s, kk, sw);
            if (tree_) {
                ensure(out_, out_floats(kz, tree_splits_) * sizeof(float));
                ensure_moments(kk);
                strip_moments(d_, *tree_, sw, kk,
                              floats(strip_moments_, kz * tree_->strip_nodes * kTreeTerms + 1));
                run_tree(&Pipelines::apply_tree, kk, true,
                         {panels_, tx_, ty_, tz_, s_, strips_, sw_, out_, nil, centre_, far_offset_,
                          far_, near_offset_, near_, moments_, nil, nil, nil, strip_centre_,
                          strip_lists_, strip_moments_});
                scatter(kk, y + off, tree_splits_);
                continue;
            }
            ensure(out_, out_floats(kz, splits_) * sizeof(float));
            run(nil, &Pipelines::apply, kk, splits_, {panels_, tx_, ty_, tz_, s_, strips_, sw_, out_});
            scatter(kk, y + off, splits_);
        }
    }

    void source(const double* sigma, double* b, int k) override {
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const auto kz = static_cast<std::size_t>(kk),
                       off = static_cast<std::size_t>(done) * d_.m;
            float* s = floats(s_, kz * d_.n);
            gather_sorted(d_, sigma + off, kk, s);
            if (tree_) {
                ensure(out_, out_floats(kz, tree_splits_) * sizeof(float));
                ensure_moments(kk);
                run_tree(&Pipelines::source_tree, kk, false,
                         {panels_, tx_, ty_, tz_, s_, area_, nil, out_, nil, centre_, far_offset_,
                          far_, near_offset_, near_, moments_});
                scatter(kk, b + off, tree_splits_);
                continue;
            }
            ensure(out_, out_floats(kz, splits_) * sizeof(float));
            run(nil, &Pipelines::source, kk, splits_, {panels_, tx_, ty_, tz_, s_, nil, nil, out_});
            scatter(kk, b + off, splits_);
        }
    }

    // The block preconditioner (src/backends/blocks.hpp), assembled, factored and applied on the
    // GPU for GMRES on the host; none (the host's ILU) if its factors would take more than half the
    // GPU's working set.
    BlockOperator preconditioner(double radius) override {
        if (blocks(radius) == nullptr) {
            return {};
        }
        return [this](const double* r, double* z, int k) { precondition(r, z, k); };
    }

    void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                  const FieldMap& map, Vec3d* v) override {
        if (m == 0) {
            return;
        }
        float* s = floats(s_, d_.n);
        gather_sorted(d_, mu, 1, s);
        strip_strengths(d_, s, 1, floats(sw_, d_.strips.size() + 1));
        gather_sorted(d_, sigma, 1, floats(sigma_, d_.n));
        ensure(out_, 3 * m * 2 * sizeof(float));
        params_.m = static_cast<std::uint32_t>(m);
        if (const TreeCode* t = field_tree()) {
            velocity_tree(*t, points, m, map);
        } else {
            float* p = floats(points_, 6 * m);
            for (std::size_t i = 0; i < m; ++i) {
                split(map.to_solved(points[i]), &p[6 * i], &p[6 * i + 3]);
            }
            run(dev_.velocity, nullptr, static_cast<int>(m), 1,
                {panels_, points_, s_, sigma_, sw_, strips_, nil, out_});
        }
        const auto* o = static_cast<const float*>(out_.contents);
        parallel_for(m, [&](std::size_t i) {
            const float* g = o + 6 * i;
            v[i] = map.velocity(map.to_solved(points[i]),
                                {double(g[0]) + double(g[1]), double(g[2]) + double(g[3]),
                                 double(g[4]) + double(g[5])});
        });
    }

    // Gradients: the adjoint solve on the GPU, the operators' shape derivatives (shape, below) and
    // the flow field's terms, which walk its tree as pf_velocity_tree does (field.metal). With
    // dense sums asked for, a CPU backend takes the flow field's.
    [[nodiscard]] bool has_gradients() const override { return field_theta_ > 0; }
    void apply_transposed(const double* lambda, double* z, int k) override {
        transposed(lambda, z, k, true);
    }
    void source_transposed(const double* lambda, double* z, int k) override {
        transposed(lambda, z, k, false);
    }
    BlockOperator preconditioner_transposed(double radius) override {
        if (blocks(radius) == nullptr) {
            return {};
        }
        return [this](const double* r, double* z, int k) { precondition_transposed(r, z, k); };
    }
    // The gathers over the walk's lists (field_gather) into the panels and strips and the clusters'
    // adjoint expansions, which the leaves and the strips take as the operators' transposes' do.
    void velocity_transposed(const Vec3d* points, std::size_t m, const Vec3d* w, double* z_mu,
                             double* z_sigma) override {
        if (m == 0) {
            return;
        }
        const TreeCode& t = gradient_field_tree();
        Adjoint& a = adjoint();
        const std::size_t n = d_.n, ns = d_.strips.size();
        const FieldGather f = field_gather(t, points, m, w, nullptr, nil);
        const std::uint32_t stride = f.walk.prm.stride;
        floats(a.ffar, f.far.count * kTreeTerms + 1);
        const float* near = floats(a.fnear, f.near.count * kLeafSize * 2 + 1);
        const float* sn = floats(a.fsn, f.strip_near.count + 1);
        const float* sf = floats(a.fsf, f.strip_far.count * kTreeTerms + 1);
        ensure(a.fL, t.nodes * kTreeTerms * sizeof(float));
        const float* zd = floats(a.fzd, n);
        const float* zsl = floats(a.fzs, n);
        id<MTLBuffer> first =
            buffer(f.far.first.data(), f.far.first.size() * sizeof(std::uint32_t));
        const MomentParams mp{0, static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(t.nodes),
                              1, 0};
        submit([&](id<MTLComputeCommandEncoder> enc) {
            bind_field(enc);
            encode_chunks(enc, @"pf_field_far_t", 1, f.far, centre_, a.ffar, stride);
            encode_chunks(enc, @"pf_field_near_t", 1, f.near, range_, a.fnear, stride);
            encode_chunks(enc, @"pf_field_strips_t", 1, f.strip_near, strips_, a.fsn, stride);
            encode_chunks(enc, @"pf_field_strip_far_t", 1, f.strip_far, strip_centre_, a.fsf,
                          stride);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:dev_.adjoint(@"pf_far_sum_t", 1)];
            [enc setBuffer:first offset:0 atIndex:0];
            [enc setBuffer:a.ffar offset:0 atIndex:1];
            [enc setBuffer:a.fL offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(t.nodes * kTreeTerms, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_push_down(enc, t, a.fL, 1);
            encode_leaves(enc, t, a.fL, a.fzd, 1, true);
            encode_leaves(enc, t, a.fL, a.fzs, 1, false);
        });
        // The slots' sums, in double, in a fixed order.
        std::vector<double> sm(n), ss(n), sw(ns + 1, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            sm[j] = zd[j];
            ss[j] = zsl[j];
        }
        parallel_for(f.near_panels.size(), [&](std::size_t q) {
            const auto [b, e] = f.near_panels[q];
            for (std::uint32_t slot = f.near.first[q]; slot < f.near.first[q + 1]; ++slot) {
                const float* o = near + std::size_t{slot} * kLeafSize * 2;
                for (std::uint32_t j = b; j < e; ++j) {
                    sm[j] += o[2 * (j - b)];
                    ss[j] += o[2 * (j - b) + 1];
                }
            }
        });
        if (ns > 0) {
            add_slots(f.strip_near, sn, 1, sw.data());
            if (t.strip_nodes > 0) {
                std::vector<double> SL(t.strip_nodes * kTreeTerms, 0.0);
                add_slots(f.strip_far, sf, kTreeTerms, SL.data());
                strip_moments_transposed(d_, t, SL.data(), 1, sw.data());
            }
            strip_strengths_transposed(d_, sw.data(), 1, sm.data());
        }
        // Into the unknowns: ss holds w . grad S's terms, the velocity's -sigma's.
        std::vector<double> y(d_.m);
        gather_sorted_transposed(d_, sm.data(), 1, y.data());
        for (std::size_t i = 0; i < d_.m; ++i) {
            z_mu[i] += y[i];
        }
        gather_sorted_transposed(d_, ss.data(), 1, y.data());
        for (std::size_t i = 0; i < d_.m; ++i) {
            z_sigma[i] -= y[i];
        }
    }

private:
    struct Blocks {
        double reach = 0;
        std::size_t count = 0, max_size = 0, entries = 0;
        id<MTLBuffer> offset, panel, matrix, factors, perm, core_size, strip_offset, strip_of;
        id<MTLBuffer> order, in, out;  // the panels' unknowns; M^-1's vectors, as floats
        id<MTLBuffer> out_t;           // M^-T's, a value per block entry
    };

    // Binds the blocks' buffers (18-25) to enc.
    void bind_blocks(id<MTLComputeCommandEncoder> enc, const Blocks& b) {
        NSUInteger index = 18;
        for (id<MTLBuffer> buf : {b.offset, b.panel, b.matrix, b.factors, b.perm, b.strip_offset,
                                  b.strip_of, b.core_size}) {
            [enc setBuffer:buf offset:0 atIndex:index++];
        }
    }

    // Encodes, runs and waits for the commands `encode` writes into a serial encoder.
    template <class Encode>
    void submit(Encode&& encode) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [dev_.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                throw std::runtime_error(std::string("potflow: Metal kernel failed: ") +
                                         cb.error.localizedDescription.UTF8String);
            }
        }
    }

    // The blocks for reach `reach`, assembled and factored; null if they would not fit.
    const Blocks* blocks(double reach) {
        if (blocks_ && blocks_->reach == reach) {
            return blocks_->count > 0 ? blocks_.get() : nullptr;
        }
        const BlockLayout layout = make_blocks(d_, kBlockCore, reach, kBlockCap);
        if (layout.matrix.back() * sizeof(float) > dev_.device.recommendedMaxWorkingSetSize / 2) {
            blocks_ = std::make_unique<Blocks>();  // none, count 0
            blocks_->reach = reach;
            return nullptr;
        }
        const BlockPipelines& ps = dev_.block_pipelines();
        const auto bytes = [](const auto& v) { return v.size() * sizeof(v[0]); };
        auto b = std::make_unique<Blocks>();
        b->reach = reach;
        b->count = layout.blocks();
        b->max_size = layout.max_size;
        b->entries = layout.panel.size();
        b->offset = buffer(layout.offset.data(), bytes(layout.offset));
        b->panel = buffer(layout.panel.data(), bytes(layout.panel));
        b->matrix = buffer(layout.matrix.data(), bytes(layout.matrix));
        b->core_size = buffer(layout.core_size.data(), bytes(layout.core_size));
        b->strip_offset = buffer(layout.strip_offset.data(), bytes(layout.strip_offset));
        b->strip_of = buffer(layout.strip_of.data(), bytes(layout.strip_of));
        b->factors = buffer(nullptr, layout.matrix.back() * sizeof(float));
        b->perm = buffer(nullptr, bytes(layout.panel));
        b->order = buffer(d_.order.data(), bytes(d_.order));
        const auto tiles = (b->max_size * b->max_size / 4 + kGroup) / kGroup;
        submit([&](id<MTLComputeCommandEncoder> enc) {
            NSUInteger index = 0;
            for (id<MTLBuffer> buf : {panels_, tx_, ty_, tz_}) {
                [enc setBuffer:buf offset:0 atIndex:index++];
            }
            [enc setBuffer:strips_ offset:0 atIndex:5];
            [enc setBytes:&params_ length:sizeof(params_) atIndex:8];
            bind_targets(enc);
            bind_blocks(enc, *b);
            [enc setBuffer:beside_ offset:0 atIndex:26];
            [enc setComputePipelineState:ps.assemble[d_.qx.empty() ? 0 : 1]];
            [enc dispatchThreadgroups:MTLSizeMake(tiles, b->count, 1)
                threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
            // The LU's stage: a panel of the block's rows.
            [enc setComputePipelineState:ps.lu];
            const std::size_t stage = (b->max_size + 3) / 4 * 4 * kPanelWidth * sizeof(float);
            [enc setThreadgroupMemoryLength:stage atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(b->count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
        });
        blocks_ = std::move(b);
        return blocks_.get();
    }

    // z = M^-1 r for k vectors (k x m, original order), with the blocks built.
    void precondition(const double* r, double* z, int k) {
        Blocks& b = *blocks_;
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const std::size_t count = static_cast<std::size_t>(kk) * d_.m;
            const std::size_t off = static_cast<std::size_t>(done) * d_.m;
            float* in = floats(b.in, count);
            float* out = floats(b.out, count);
            for (std::size_t i = 0; i < count; ++i) {
                in[i] = static_cast<float>(r[off + i]);
            }
            const auto kv = static_cast<std::uint32_t>(kk);
            Params prm = params_;
            prm.m = static_cast<std::uint32_t>(d_.m);
            submit([&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:b.in offset:0 atIndex:4];
                [enc setBuffer:b.out offset:0 atIndex:7];
                [enc setBytes:&prm length:sizeof(prm) atIndex:8];
                [enc setBytes:&kv length:sizeof(kv) atIndex:9];
                [enc setBuffer:b.order offset:0 atIndex:13];
                bind_blocks(enc, b);
                [enc setComputePipelineState:dev_.block_pipelines().solve];
                [enc setThreadgroupMemoryLength:(kv * b.max_size * sizeof(float) + 15) / 16 * 16
                                        atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(b.count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
            });
            for (std::size_t i = 0; i < count; ++i) {
                z[off + i] = out[i];
            }
        }
    }

    // z = M^-T r (pf_block_solve_t), with the blocks built: each block entry's value from the GPU,
    // added into its unknown here.
    void precondition_transposed(const double* r, double* z, int k) {
        Blocks& b = *blocks_;
        const std::size_t m = d_.m;
        const auto* panel = static_cast<const std::uint32_t*>(b.panel.contents);
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const std::size_t off = static_cast<std::size_t>(done) * m;
            float* in = floats(b.in, static_cast<std::size_t>(kk) * m);
            const float* out = floats(b.out_t, static_cast<std::size_t>(kk) * b.entries);
            for (std::size_t i = 0; i < static_cast<std::size_t>(kk) * m; ++i) {
                in[i] = static_cast<float>(r[off + i]);
            }
            const auto kv = static_cast<std::uint32_t>(kk);
            Params prm = params_;
            prm.m = static_cast<std::uint32_t>(m);
            prm.stride = static_cast<std::uint32_t>(b.entries);
            id<MTLComputePipelineState> ps = dev_.adjoint(@"pf_block_solve_t", 1);
            submit([&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:b.in offset:0 atIndex:4];
                [enc setBuffer:b.out_t offset:0 atIndex:7];
                [enc setBytes:&prm length:sizeof(prm) atIndex:8];
                [enc setBytes:&kv length:sizeof(kv) atIndex:9];
                [enc setBuffer:b.order offset:0 atIndex:13];
                bind_blocks(enc, b);
                [enc setComputePipelineState:ps];
                [enc setThreadgroupMemoryLength:(kv * b.max_size * sizeof(float) + 15) / 16 * 16
                                        atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(b.count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
            });
            std::fill(z + off, z + off + static_cast<std::size_t>(kk) * m, 0.0);
            for (std::size_t c = 0; c < static_cast<std::size_t>(kk); ++c) {
                double* zc = z + off + c * m;
                const float* oc = out + c * b.entries;
                for (std::size_t e = 0; e < b.entries; ++e) {
                    zc[d_.order[panel[e]] % m] += oc[e];
                }
            }
        }
    }

    // ---- Gradients: the operators' transposes (kernels.metal), gathered over the interaction
    // lists turned around, in chunks of at most kChunk groups.
    static constexpr std::uint32_t kChunk = 16;
    static_assert(kLeafSize == 8, "kernels.metal's kLeafSlots");

    // The chunks of one kind of item (clusters, leaves, strips, strip clusters): item a's are
    // first[a] to first[a + 1], on the GPU as kernels.metal's Chunk with the lists they index.
    struct Chunks {
        std::vector<std::uint32_t> first;
        std::size_t count = 0;
        id<MTLBuffer> chunks = nil, list = nil;
    };

    // Cuts each item's groups, entries range(a) of list (increasing), into chunks, the plain
    // targets' groups apart from the Neumann rows' (target neumann_from on), which their own
    // pipelines take, and those with rows of their potentials (target potentials_from on) once
    // more for these; id(a) is the item the kernels see.
    template <class Range, class Id>
    Chunks make_chunks(std::size_t items, const std::vector<std::uint32_t>& list, Range&& range,
                       Id&& id, std::size_t neumann_from, std::size_t potentials_from) {
        const auto gn = static_cast<std::uint32_t>(neumann_from / kTreeGroup);
        const auto gp = static_cast<std::uint32_t>(potentials_from / kTreeGroup);
        std::vector<std::array<std::uint32_t, 4>> out;
        Chunks c;
        c.first.resize(items + 1);
        for (std::size_t a = 0; a < items; ++a) {
            c.first[a] = static_cast<std::uint32_t>(out.size());
            const auto [b, e] = range(a);
            const auto from = [&](std::uint32_t group) {
                return static_cast<std::uint32_t>(
                    std::lower_bound(list.begin() + b, list.begin() + e, group) - list.begin());
            };
            const std::uint32_t mid = from(gn);
            const std::array<std::array<std::uint32_t, 3>, 3> parts{
                {{b, mid, 0}, {mid, e, 1}, {from(gp), e, 2}}};
            for (const auto& [lo, hi, kind] : parts) {
                for (std::uint32_t s = lo; s < hi; s += kChunk) {
                    out.push_back(
                        {static_cast<std::uint32_t>(id(a)), s, std::min(hi, s + kChunk), kind});
                }
            }
        }
        c.first[items] = static_cast<std::uint32_t>(out.size());
        c.count = out.size();
        c.chunks = buffer(out.data(), out.size() * sizeof(out[0]));
        c.list = buffer(list.data(), list.size() * sizeof(std::uint32_t));
        return c;
    }

    // What the transposes need, made on first use: the chunks of the clusters (with the tree),
    // the leaves (without it, runs of kLeafSize panels that every group lists), the strips and
    // the strip clusters; the leaves' panel ranges; the vectors' buffers.
    struct Adjoint {
        Chunks far, near, strip_near, strip_far;
        std::vector<std::array<std::uint32_t, 2>> near_panels; // per near item
        id<MTLBuffer> near_range = nil, far_first = nil;
        id<MTLBuffer> lambda = nil, far_out = nil, near_out = nil, strip_near_out = nil;
        id<MTLBuffer> strip_far_out = nil, L = nil, zf = nil;
        id<MTLBuffer> shape_out = nil, shape_strip_out = nil; // shape's
        // The flow field's (field.metal): per sorted point its weight, own panel and terms; per
        // group its lists' lengths and places, and the lists; the gathers' slots (clusters,
        // leaves, strips, strip clusters); the clusters' expansions and the leaves' terms.
        id<MTLBuffer> fw = nil, fself = nil, fgx = nil, fcount = nil, foffset = nil, flists = nil;
        id<MTLBuffer> ffar = nil, fnear = nil, fsn = nil, fsf = nil, fL = nil, fzd = nil, fzs = nil;
    };

    Adjoint& adjoint() {
        if (adjoint_) {
            return *adjoint_;
        }
        auto a = std::make_unique<Adjoint>();
        const std::size_t groups = d_.npad / kTreeGroup, ns = d_.strips.size();
        const std::size_t pf = d_.target(d_.npad); // the first target with a potential's row
        const auto range = [](const std::vector<std::uint32_t>& offset) {
            return [&offset](std::size_t i) {
                return std::array<std::uint32_t, 2>{offset[i], offset[i + 1]};
            };
        };
        const auto same = [](std::size_t i) { return i; };
        if (tree_) {
            const InverseLists v = invert_lists(d_, *tree_, *tree_, groups);
            a->far = make_chunks(tree_->nodes, v.far, range(v.far_offset), same, neumann_from_, pf);
            a->near = make_chunks(
                v.leaf.size(), v.near, range(v.near_offset),
                [&](std::size_t q) { return v.leaf[q]; }, neumann_from_, pf);
            for (const std::uint32_t node : v.leaf) {
                a->near_panels.push_back({static_cast<std::uint32_t>(d_.tree[node].begin),
                                          static_cast<std::uint32_t>(d_.tree[node].end)});
            }
            a->near_range = range_;
            a->far_first = buffer(a->far.first.data(), a->far.first.size() * sizeof(std::uint32_t));
            if (ns > 0) {
                a->strip_near = make_chunks(ns, v.strip_near, range(v.strip_near_offset), same,
                                            neumann_from_, pf);
                a->strip_far = make_chunks(tree_->strip_nodes, v.strip_far,
                                           range(v.strip_far_offset), same, neumann_from_, pf);
            }
        } else {
            // Every group lists every run of panels and every strip.
            std::vector<std::uint32_t> all(groups);
            for (std::uint32_t g = 0; g < groups; ++g) {
                all[g] = g;
            }
            const auto whole = [&](std::size_t) {
                return std::array<std::uint32_t, 2>{0, static_cast<std::uint32_t>(groups)};
            };
            for (std::size_t j = 0; j < d_.n; j += kLeafSize) {
                a->near_panels.push_back(
                    {static_cast<std::uint32_t>(j),
                     static_cast<std::uint32_t>(std::min(d_.n, j + kLeafSize))});
            }
            a->near = make_chunks(a->near_panels.size(), all, whole, same, neumann_from_, pf);
            a->near_range = buffer(a->near_panels.data(), a->near_panels.size() * 8);
            if (ns > 0) {
                a->strip_near = make_chunks(ns, all, whole, same, neumann_from_, pf);
            }
        }
        adjoint_ = std::move(a);
        return *adjoint_;
    }

    // Encodes kernel `name` (for k vectors) over chunks c, with the items at 2, the outputs at 4
    // and the parameters at 8 (the other buffers bound already): by the plain pipeline and, with
    // Neumann rows, the sheets'. The flow field's chunks (field.metal; field_stride, its points'
    // stride, above 0) are all the sheets' pipeline's.
    void encode_chunks(id<MTLComputeCommandEncoder> enc, NSString* name, std::uint32_t k,
                       const Chunks& c, id<MTLBuffer> items, id<MTLBuffer> out,
                       std::uint32_t field_stride = 0) {
        if (c.count == 0) {
            return;
        }
        struct AdjointParams {
            std::uint32_t count, rows, dense, potentials;
            float frame[9], dir[3];
        } prm{static_cast<std::uint32_t>(c.count),
              field_stride > 0 ? field_stride : static_cast<std::uint32_t>(d_.rows),
              tree_ ? 0u : 1u,
              static_cast<std::uint32_t>(d_.rows - d_.npad),
              {},
              {}};
        std::memcpy(prm.frame, params_.frame, sizeof(prm.frame));
        std::memcpy(prm.dir, params_.dir, sizeof(prm.dir));
        [enc setBuffer:c.chunks offset:0 atIndex:0];
        [enc setBuffer:c.list offset:0 atIndex:1];
        [enc setBuffer:items offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBytes:&prm length:sizeof(prm) atIndex:8];
        for (const bool sheets : {false, true}) {
            if (sheets ? field_stride == 0 && neumann_from_ == d_.npad : field_stride > 0) {
                continue;
            }
            [enc setComputePipelineState:dev_.adjoint(name, k, sheets)];
            [enc dispatchThreadgroups:MTLSizeMake((c.count + kGroup / 32 - 1) / (kGroup / 32), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
        }
    }

    // z = A^T lambda (doublet) or S^T lambda for k vectors (k x m, original order).
    void transposed(const double* lambda, double* z, int k, bool doublet) {
        Adjoint& a = adjoint();
        const std::size_t n = d_.n, ns = d_.strips.size();
        const std::size_t nodes = tree_ ? tree_->nodes : 0;
        const std::size_t strip_nodes = tree_ ? tree_->strip_nodes : 0;
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const auto kv = static_cast<std::uint32_t>(kk);
            const auto kz = static_cast<std::size_t>(kk);
            scatter_sorted_transposed(d_, lambda + static_cast<std::size_t>(done) * d_.m, kk,
                                      floats(a.lambda, kz * d_.rows));
            const bool strips = doublet && ns > 0;
            const bool strip_far = strips && strip_nodes > 0;
            if (tree_) {
                ensure(a.far_out, (a.far.count * kz * kTreeTerms + 1) * sizeof(float));
            }
            const float* near = floats(a.near_out, a.near.count * kz * kLeafSize + 1);
            const float* sn =
                strips ? floats(a.strip_near_out, a.strip_near.count * kz + 1) : nullptr;
            const float* sf = strip_far
                                  ? floats(a.strip_far_out, a.strip_far.count * kz * kTreeTerms + 1)
                                  : nullptr;
            const float* zf = tree_ ? floats(a.zf, kz * n) : nullptr;
            if (tree_) {
                ensure(a.L, kz * nodes * kTreeTerms * sizeof(float));
            }
            const MomentParams mp{0, static_cast<std::uint32_t>(n),
                                  static_cast<std::uint32_t>(nodes), kv, 0};
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [dev_.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [enc setBuffer:a.lambda offset:0 atIndex:3];
                [enc setBuffer:tx_ offset:0 atIndex:5];
                [enc setBuffer:ty_ offset:0 atIndex:6];
                [enc setBuffer:tz_ offset:0 atIndex:7];
                [enc setBuffer:panels_ offset:0 atIndex:9];
                [enc setBuffer:lo_ offset:0 atIndex:10];
                [enc setBuffer:bound(area_) offset:0 atIndex:11];
                bind_targets(enc);
                const auto gather = [&](NSString* name, const Chunks& c, id<MTLBuffer> items,
                                        id<MTLBuffer> out) {
                    encode_chunks(enc, name, kv, c, items, out);
                };
                if (tree_) {
                    gather(@"pf_far_t", a.far, centre_, a.far_out);
                }
                gather(doublet ? @"pf_near_t" : @"pf_near_source_t", a.near, a.near_range,
                       a.near_out);
                if (strips) {
                    gather(@"pf_strip_near_t", a.strip_near, strips_, a.strip_near_out);
                }
                if (strip_far) {
                    gather(@"pf_strip_far_t", a.strip_far, strip_centre_, a.strip_far_out);
                }
                if (tree_) {
                    // The clusters' L from their chunks, pushed down the tree level by level from
                    // the root, and the leaves' panels' shares.
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:dev_.adjoint(@"pf_far_sum_t", 1)];
                    [enc setBuffer:a.far_first offset:0 atIndex:0];
                    [enc setBuffer:a.far_out offset:0 atIndex:1];
                    [enc setBuffer:a.L offset:0 atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(nodes * kz * kTreeTerms, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_push_down(enc, *tree_, a.L, kv);
                    encode_leaves(enc, *tree_, a.L, a.zf, kv, doublet);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) {
                    throw std::runtime_error(std::string("potflow: Metal kernel failed: ") +
                                             cb.error.localizedDescription.UTF8String);
                }
            }
            // The slots' sums, in double, in a fixed order.
            std::vector<double> zs(kz * n, 0.0), zw(kz * ns, 0.0);
            if (zf != nullptr) {
                for (std::size_t i = 0; i < kz * n; ++i) {
                    zs[i] = zf[i];
                }
            }
            parallel_for(a.near_panels.size(), [&](std::size_t q) {
                const auto [b, e] = a.near_panels[q];
                for (std::uint32_t slot = a.near.first[q]; slot < a.near.first[q + 1]; ++slot) {
                    for (std::size_t c = 0; c < kz; ++c) {
                        const float* o = near + (slot * kz + c) * kLeafSize;
                        for (std::uint32_t j = b; j < e; ++j) {
                            zs[c * n + j] += o[j - b];
                        }
                    }
                }
            });
            if (strips) {
                for (std::size_t w = 0; w < ns; ++w) {
                    for (std::uint32_t slot = a.strip_near.first[w];
                         slot < a.strip_near.first[w + 1]; ++slot) {
                        for (std::size_t c = 0; c < kz; ++c) {
                            zw[c * ns + w] += sn[slot * kz + c];
                        }
                    }
                }
                if (strip_far) {
                    std::vector<double> SL(kz * strip_nodes * kTreeTerms, 0.0);
                    for (std::size_t s = 0; s < strip_nodes; ++s) {
                        for (std::uint32_t slot = a.strip_far.first[s];
                             slot < a.strip_far.first[s + 1]; ++slot) {
                            for (std::size_t c = 0; c < kz; ++c) {
                                double* l = &SL[(c * strip_nodes + s) * kTreeTerms];
                                const float* o = sf + (slot * kz + c) * kTreeTerms;
                                for (std::size_t t = 0; t < kTreeTerms; ++t) {
                                    l[t] += o[t];
                                }
                            }
                        }
                    }
                    strip_moments_transposed(d_, *tree_, SL.data(), kk, zw.data());
                }
                strip_strengths_transposed(d_, zw.data(), kk, zs.data());
            }
            gather_sorted_transposed(d_, zs.data(), kk, z + static_cast<std::size_t>(done) * d_.m);
        }
    }

    // The shape derivatives (shape.metal): the targets' side a thread per target in splits, as
    // apply; the sources' side over the transposes' chunks, with the clusters' adjoint expansions L
    // as there; the flow field's terms by its walk (field.metal); then on the host the terms
    // through the moments and each target's own (shape_terms), as the CPU backend's.
    [[nodiscard]] bool has_operator_shapes() const override { return true; }
    void shape(const AdjointSeeds& seeds, ShapeGradient& out) override {
        Adjoint& a = adjoint();
        const std::size_t n = d_.n, m = d_.m, ns = d_.strips.size();
        // The flow field's points: the thin sheets' centroids where g weighs their velocity (their
        // own panels' terms add_target_terms'), and the field points.
        std::vector<Vec3d> sheet_at, sheet_g;
        std::vector<std::int32_t> sheet_self;
        if (seeds.g != nullptr && !d_.reach.empty()) {
            for (std::size_t s = 0; s < m; ++s) {
                const Vec3d& g = seeds.g[d_.order[s]];
                if (d_.reach[s] > 1.0f && dot(g, g) > 0) {
                    sheet_at.push_back({double(d_.tx[s]) + d_.lx[s], double(d_.ty[s]) + d_.ly[s],
                                        double(d_.tz[s]) + d_.lz[s]});
                    sheet_g.push_back(g);
                    sheet_self.push_back(static_cast<std::int32_t>(s));
                }
            }
        }
        const bool field = !sheet_at.empty() || seeds.m > 0;
        const TreeCode* ft = field ? &gradient_field_tree() : nullptr;
        // The tree whose clusters' expansions the moments' terms take: the operators', else the
        // flow field's own.
        const TreeCode* tc = tree_ ? tree_.get() : ft;
        const std::size_t nodes = tc != nullptr ? tc->nodes : 0;
        const std::size_t strip_nodes = tc != nullptr ? tc->strip_nodes : 0;
        scatter_sorted_transposed(d_, seeds.lambda, 1, floats(a.lambda, d_.rows));
        float* mu = floats(s_, n);
        gather_sorted(d_, seeds.mu, 1, mu);
        float* sigma = floats(sigma_, n);
        gather_sorted(d_, seeds.sigma, 1, sigma);
        float* sw = floats(sw_, ns + 1);
        strip_strengths(d_, mu, 1, sw);
        const std::size_t splits = tree_ ? tree_splits_ : splits_;
        ensure(out_, out_floats(9, splits) * sizeof(float));
        const float* gv_out = floats(a.shape_out, a.near.count * kLeafSize * 9 + 1);
        const float* gs_out = floats(a.shape_strip_out, a.strip_near.count * 6 + 1);
        const float* far = nullptr;
        const float* strip_far = nullptr;
        if (tc != nullptr) {
            strip_moments(d_, *tc, sw, 1, floats(strip_moments_, strip_nodes * kTreeTerms + 1));
        }
        if (tree_) {
            ensure_moments(1);
            far = floats(a.far_out, a.far.count * kTreeExt + 1);
            strip_far = floats(a.strip_far_out, a.strip_far.count * kTreeExt + 1);
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [dev_.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            bind_targets(enc);
            if (tree_) {
                encode_moments(enc, *tree_, 1, 2, moments_); // A mu's less S sigma's
            } else if (field) {
                // The flow field's own tree's, which its walk reads: doublets less sources.
                ensure(field_moments_, nodes * kTreeTerms * sizeof(float));
                encode_moments(enc, *ft, 1, 2, field_moments_);
            }
            NSUInteger index = 0;
            for (id<MTLBuffer> b : std::initializer_list<id<MTLBuffer>>{
                     panels_, tx_, ty_, tz_, s_, strips_, sw_, out_, nil, centre_, far_offset_,
                     far_, near_offset_, near_, moments_}) {
                if (index != 8) {
                    [enc setBuffer:bound(b) offset:0 atIndex:index];
                }
                ++index;
            }
            index = 18;
            for (id<MTLBuffer> b :
                 {strip_centre_, strip_lists_, strip_moments_, sigma_, a.lambda, area_}) {
                [enc setBuffer:bound(b) offset:0 atIndex:index++];
            }
            dispatch(
                enc, [&](bool sheets) { return dev_.adjoint(@"pf_shape_targets", 1, sheets); }, 9,
                splits);
            // The chunks' kernels' other buffers.
            [enc setBuffer:a.lambda offset:0 atIndex:3];
            [enc setBuffer:tx_ offset:0 atIndex:5];
            [enc setBuffer:ty_ offset:0 atIndex:6];
            [enc setBuffer:tz_ offset:0 atIndex:7];
            [enc setBuffer:panels_ offset:0 atIndex:9];
            [enc setBuffer:bound(area_) offset:0 atIndex:11];
            [enc setBuffer:s_ offset:0 atIndex:12];
            [enc setBuffer:sigma_ offset:0 atIndex:13];
            encode_chunks(enc, @"pf_shape_sources", 1, a.near, a.near_range, a.shape_out);
            if (tree_) {
                encode_chunks(enc, @"pf_far_ext_t", 1, a.far, centre_, a.far_out);
                encode_chunks(enc, @"pf_strip_far_ext_t", 1, a.strip_far, strip_centre_,
                              a.strip_far_out);
            }
            [enc setBuffer:sw_ offset:0 atIndex:12];
            encode_chunks(enc, @"pf_shape_strips", 1, a.strip_near, strips_, a.shape_strip_out);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                throw std::runtime_error(std::string("potflow: Metal kernel failed: ") +
                                         cb.error.localizedDescription.UTF8String);
            }
        }

        // The flow field's terms over its lists (field_gather): into its expansions to order p + 1
        // (fe, fse) and its sums (fgv, fgs), and per point (in their own order) d/dx and the
        // strips' terms' moments.
        std::vector<double> at_sheets, at_points, fe, fse, fgv, fgs;
        if (field) {
            fe.assign(nodes * kTreeExt, 0.0);
            fse.assign(strip_nodes * kTreeExt, 0.0);
            fgv.assign(9 * n, 0.0);
            fgs.assign(6 * ns + 1, 0.0);
            const auto walk = [&](const Vec3d* points, std::size_t count, const Vec3d* w,
                                  const std::int32_t* self) {
                const FieldGather f =
                    field_gather(*ft, points, count, w, self, tree_ ? moments_ : field_moments_);
                const auto* gx = static_cast<const float*>(a.fgx.contents);
                std::vector<double> at(6 * count);
                for (std::size_t i = 0; i < count; ++i) {
                    for (std::size_t c = 0; c < 6; ++c) {
                        const float* x = gx + 2 * (6 * i + c);
                        at[6 * f.walk.order[i] + c] = double(x[0]) + double(x[1]);
                    }
                }
                const std::uint32_t stride = f.walk.prm.stride;
                const float* fa = floats(a.ffar, f.far.count * kTreeExt + 1);
                const float* fn = floats(a.fnear, f.near.count * kLeafSize * 9 + 1);
                const float* fs = floats(a.fsn, f.strip_near.count * 6 + 1);
                const float* fsf = floats(a.fsf, f.strip_far.count * kTreeExt + 1);
                submit([&](id<MTLComputeCommandEncoder> enc) {
                    bind_field(enc);
                    [enc setBuffer:s_ offset:0 atIndex:12];
                    [enc setBuffer:sigma_ offset:0 atIndex:13];
                    [enc setBuffer:sw_ offset:0 atIndex:14];
                    [enc setBuffer:a.fself offset:0 atIndex:17];
                    encode_chunks(enc, @"pf_field_far_shape", 1, f.far, centre_, a.ffar, stride);
                    encode_chunks(enc, @"pf_field_near_shape", 1, f.near, range_, a.fnear, stride);
                    encode_chunks(enc, @"pf_field_strips_shape", 1, f.strip_near, strips_, a.fsn,
                                  stride);
                    encode_chunks(enc, @"pf_field_strip_far_shape", 1, f.strip_far, strip_centre_,
                                  a.fsf, stride);
                });
                add_slots(f.far, fa, kTreeExt, fe.data());
                add_slots(f.strip_far, fsf, kTreeExt, fse.data());
                add_slots(f.strip_near, fs, 6, fgs.data());
                parallel_for(f.near_panels.size(), [&](std::size_t q) {
                    const auto [b, e] = f.near_panels[q];
                    for (std::uint32_t slot = f.near.first[q]; slot < f.near.first[q + 1]; ++slot) {
                        const float* x = fn + std::size_t{slot} * kLeafSize * 9;
                        for (std::uint32_t j = b; j < e; ++j) {
                            for (std::size_t c = 0; c < 9; ++c) {
                                fgv[9 * j + c] += x[(j - b) * 9 + c];
                            }
                        }
                    }
                });
                return at;
            };
            if (!sheet_at.empty()) {
                at_sheets =
                    walk(sheet_at.data(), sheet_at.size(), sheet_g.data(), sheet_self.data());
            }
            if (seeds.m > 0) {
                at_points = walk(seeds.points, seeds.m, seeds.points_g, nullptr);
            }
        }

        // The targets' sums over their splits, as scatter's: d/dt, d/dq, and the strips' terms'
        // moments.
        std::vector<double> gt(3 * m, 0.0), gq(3 * m, 0.0), tq(3 * m, 0.0);
        for (const Range& r : ranges(9, splits)) {
            const float* o = static_cast<const float*>(out_.contents) + 2 * r.out;
            const std::size_t stride = r.end - r.first;
            parallel_for(std::min(r.end, m) - std::min(r.first, m), [&](std::size_t q) {
                const std::size_t s = r.first + q;
                double v[9] = {};
                for (std::size_t p = 0; p < r.splits; ++p) {
                    for (std::size_t c = 0; c < 9; ++c) {
                        const float* x = o + 2 * ((p * 9 + c) * stride + q);
                        v[c] += double(x[0]) + double(x[1]);
                    }
                }
                for (std::size_t c = 0; c < 3; ++c) {
                    gt[3 * s + c] += v[c], gq[3 * s + c] += v[3 + c], tq[3 * s + c] += v[6 + c];
                }
            });
        }
        Vec3d moment{};
        for (std::size_t s = 0; s < m; ++s) {
            moment += Vec3d{tq[3 * s], tq[3 * s + 1], tq[3 * s + 2]};
        }
        for (std::size_t k = 0; k < sheet_self.size(); ++k) {
            const auto s = static_cast<std::size_t>(sheet_self[k]);
            for (std::size_t c = 0; c < 3; ++c) {
                gt[3 * s + c] += at_sheets[6 * k + c];
            }
            moment += Vec3d{at_sheets[6 * k + 3], at_sheets[6 * k + 4], at_sheets[6 * k + 5]};
        }
        for (std::size_t p = 0; p < seeds.m; ++p) {
            moment += Vec3d{at_points[6 * p + 3], at_points[6 * p + 4], at_points[6 * p + 5]};
        }

        // The sources' chunks' slots, in a fixed order.
        std::vector<double> gv(9 * n, 0.0), gs(6 * ns + 1, 0.0);
        parallel_for(a.near_panels.size(), [&](std::size_t q) {
            const auto [b, e] = a.near_panels[q];
            for (std::uint32_t slot = a.near.first[q]; slot < a.near.first[q + 1]; ++slot) {
                const float* x = gv_out + std::size_t{slot} * kLeafSize * 9;
                for (std::uint32_t j = b; j < e; ++j) {
                    for (std::size_t c = 0; c < 9; ++c) {
                        gv[9 * j + c] += x[(j - b) * 9 + c];
                    }
                }
            }
        });
        if (field) {
            for (std::size_t j = 0; j < 9 * n; ++j) {
                gv[j] += fgv[j];
            }
            for (std::size_t k = 0; k < 6 * ns; ++k) {
                gs[k] += fgs[k];
            }
        }
        for (std::size_t w = 0; w < ns; ++w) {
            for (std::uint32_t slot = a.strip_near.first[w]; slot < a.strip_near.first[w + 1];
                 ++slot) {
                for (std::size_t c = 0; c < 6; ++c) {
                    gs[6 * w + c] += gs_out[std::size_t{slot} * 6 + c];
                }
            }
            // The strip's pairs' part's moment about a: (b - a) x d/db.
            const StripRecord& r = d_.strips[w];
            const Vec3d l{r.l[0] + double(r.l_lo[0]), r.l[1] + double(r.l_lo[1]),
                          r.l[2] + double(r.l_lo[2])};
            moment += cross(l, Vec3d{gs[6 * w + 3], gs[6 * w + 4], gs[6 * w + 5]});
        }

        // The far field, through the moments and the clusters' centres: the operators' expansions
        // and the flow field's, L to order p and T of order p + 1.
        if (tc != nullptr) {
            const auto expansions = [&](const Chunks* c, const float* x,
                                        const std::vector<double>& f, std::size_t items,
                                        std::vector<double>& L, std::vector<double>& T) {
                L.assign(items * kTreeTerms, 0.0);
                T.assign(items * kTreeTop, 0.0);
                if (c != nullptr) {
                    parallel_for(items, [&](std::size_t q) {
                        for (std::uint32_t slot = c->first[q]; slot < c->first[q + 1]; ++slot) {
                            const float* xs = x + std::size_t{slot} * kTreeExt;
                            for (std::size_t t = 0; t < kTreeTerms; ++t) {
                                L[q * kTreeTerms + t] += xs[t];
                            }
                            for (std::size_t t = 0; t < kTreeTop; ++t) {
                                T[q * kTreeTop + t] += xs[kTreeTerms + t];
                            }
                        }
                    });
                }
                if (field) { // the flow field's, kTreeExt an item
                    for (std::size_t q = 0; q < items; ++q) {
                        for (std::size_t t = 0; t < kTreeTerms; ++t) {
                            L[q * kTreeTerms + t] += f[q * kTreeExt + t];
                        }
                        for (std::size_t t = 0; t < kTreeTop; ++t) {
                            T[q * kTreeTop + t] += f[q * kTreeExt + kTreeTerms + t];
                        }
                    }
                }
            };
            std::vector<double> L, T;
            expansions(tree_ ? &a.far : nullptr, far, fe, nodes, L, T);
            tree_moments_shape(d_, *tc, L.data(), mu, sigma, gv.data());
            // The moments here are A mu's less S sigma's, tree_centres_shape's the reverse.
            for (double& x : T) {
                x = -x;
            }
            tree_centres_shape(
                *tc, T.data(),
                static_cast<const float*>((tree_ ? moments_ : field_moments_).contents), gv.data());
            if (strip_nodes > 0) {
                std::vector<double> SL, ST;
                expansions(tree_ ? &a.strip_far : nullptr, strip_far, fse, strip_nodes, SL, ST);
                moment += strip_moments_shape(d_, *tc, SL.data(), sw, gs.data());
                strip_centres_shape(*tc, ST.data(),
                                    static_cast<const float*>(strip_moments_.contents), gs.data());
            }
        }

        std::vector<Vec3d> grad(3 * n);
        for (std::size_t j = 0; j < 3 * n; ++j) {
            grad[j] = {gv[3 * j], gv[3 * j + 1], gv[3 * j + 2]};
        }
        add_target_terms(d_, seeds, gt.data(), d_.qx.empty() ? nullptr : gq.data(), grad);
        store_shape(d_, seeds, grad, gs.data(), moment, out);
        for (std::size_t p = 0; p < seeds.m; ++p) {
            out.points[p] += Vec3d{at_points[6 * p], at_points[6 * p + 1], at_points[6 * p + 2]};
        }
    }

    // adjoint.metal's moment passes' parameters (and encode_moments').
    struct MomentParams {
        std::uint32_t count, n, nodes, k, doublet;
    };

    // Encodes the push of the clusters' adjoint expansions L (k vectors) down tree t's levels to
    // its leaves (pf_push_t), barriers after.
    void encode_push_down(id<MTLComputeCommandEncoder> enc, const TreeCode& t, id<MTLBuffer> L,
                          std::uint32_t k) {
        MomentParams mp{0, static_cast<std::uint32_t>(d_.n), static_cast<std::uint32_t>(t.nodes), k,
                        0};
        [enc setComputePipelineState:dev_.adjoint(@"pf_push_t", 1)];
        [enc setBuffer:level_ offset:0 atIndex:0];
        [enc setBuffer:left_ offset:0 atIndex:1];
        [enc setBuffer:right_ offset:0 atIndex:2];
        [enc setBuffer:centre_ offset:0 atIndex:3];
        [enc setBuffer:L offset:0 atIndex:4];
        for (std::size_t lv = t.level_offset.size() - 1; lv-- > 0;) {
            mp.count = t.level_offset[lv + 1] - t.level_offset[lv];
            if (mp.count == 0) {
                continue;
            }
            [enc setBufferOffset:t.level_offset[lv] * sizeof(std::uint32_t) atIndex:0];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(std::size_t{mp.count} * k, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

    // Encodes z (k vectors, per panel) = tree t's leaves' panels' shares of L, pushed down to the
    // leaves: of their doublet layers (doublet) or their source layers (pf_leaf_t).
    void encode_leaves(id<MTLComputeCommandEncoder> enc, const TreeCode& t, id<MTLBuffer> L,
                       id<MTLBuffer> z, std::uint32_t k, bool doublet) {
        const MomentParams mp{static_cast<std::uint32_t>(t.leaves.size()),
                              static_cast<std::uint32_t>(d_.n), static_cast<std::uint32_t>(t.nodes),
                              k, doublet ? 1u : 0u};
        [enc setComputePipelineState:dev_.adjoint(@"pf_leaf_t", 1)];
        NSUInteger index = 0;
        for (id<MTLBuffer> b : {leaves_, leaf_range_, centre_, panels_, area_, L, z}) {
            [enc setBuffer:b offset:0 atIndex:index++];
        }
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(std::size_t{mp.count} * k, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // count floats of b, zeroed.
    float* zeroed(id<MTLBuffer> __strong& b, std::size_t count) {
        float* x = floats(b, count);
        std::fill_n(x, count, 0.0f);
        return x;
    }

    // The flow field's tree, which its gradients' terms walk (has_gradients).
    const TreeCode& gradient_field_tree() {
        const TreeCode* t = field_tree();
        if (t == nullptr) {
            throw std::logic_error("potflow: the Metal backend's flow field has no tree");
        }
        return *t;
    }

    // field.metal's walk over count points (the problem solved's frame), sorted as velocity_tree
    // sorts them into points_ and field_part_, with weights w (in the points' order) and own
    // panels self (sorted panels; null: none) in the adjoint's fw and fself: the points' sorted
    // order and the walk's parameters, tree t's.
    struct FieldWalk {
        std::vector<std::uint32_t> order;
        Params prm;
    };
    FieldWalk field_points(const TreeCode& t, const Vec3d* points, std::size_t count,
                           const Vec3d* w, const std::int32_t* self) {
        Adjoint& a = adjoint();
        FieldPoints fp =
            sort_points(points, count, FieldMap{}, floats(points_, 6 * field_padded(count)));
        ensure(field_part_, fp.mpad);
        std::memcpy(field_part_.contents, fp.part.data(), fp.mpad);
        float* wf = zeroed(a.fw, 4 * fp.mpad);
        ensure(a.fself, fp.mpad * sizeof(std::int32_t));
        auto* sf = static_cast<std::int32_t*>(a.fself.contents);
        std::fill_n(sf, fp.mpad, -1);
        for (std::size_t i = 0; i < count; ++i) {
            const Vec3d& x = w[fp.order[i]];
            wf[4 * i] = static_cast<float>(x.x);
            wf[4 * i + 1] = static_cast<float>(x.y);
            wf[4 * i + 2] = static_cast<float>(x.z);
            if (self != nullptr) {
                sf[i] = self[fp.order[i]];
            }
        }
        FieldWalk walk{std::move(fp.order), params_};
        walk.prm.nodes = static_cast<std::uint32_t>(t.nodes);
        walk.prm.strip_nodes = static_cast<std::uint32_t>(t.strip_nodes);
        walk.prm.m = static_cast<std::uint32_t>(count);
        walk.prm.stride = static_cast<std::uint32_t>(fp.mpad);
        walk.prm.theta = static_cast<float>(t.theta);
        walk.prm.strip_theta = static_cast<float>(t.theta * kStripTheta);
        return walk;
    }

    // The flow field's lists over count points (field_points'), from its walk and with its
    // decisions, turned around and cut into chunks as the operators' are (Adjoint), all for the
    // Neumann rows' pipelines; the leaves' panel ranges. The walk counts each group's lists
    // (pf_field_count), then writes them (pf_field_lists) or, given the tree's moments, writes
    // them and the points' own terms into the adjoint's fgx (pf_field_targets).
    struct FieldGather {
        FieldWalk walk;
        Chunks far, near, strip_near, strip_far;
        std::vector<std::array<std::uint32_t, 2>> near_panels; // per leaf
    };
    FieldGather field_gather(const TreeCode& t, const Vec3d* points, std::size_t count,
                             const Vec3d* w, const std::int32_t* self, id<MTLBuffer> moments) {
        Adjoint& a = adjoint();
        FieldGather f;
        f.walk = field_points(t, points, count, w, self);
        const std::size_t groups = f.walk.prm.stride / kTreeGroup;
        ensure(a.fcount, 4 * groups * sizeof(std::uint32_t));
        auto* counts = static_cast<std::uint32_t*>(a.fcount.contents);
        std::fill_n(counts, 4 * groups, 0u);
        submit([&](id<MTLComputeCommandEncoder> enc) {
            encode_field(enc, @"pf_field_count", f.walk.prm, nil, {a.fcount, nil, nil, nil});
        });
        // Each kind's lists in the groups' order, the kinds one after another.
        const std::vector<std::uint32_t> n(counts, counts + 4 * groups);
        std::array<std::vector<std::uint32_t>, 4> offset;
        std::array<std::size_t, 4> start{};
        std::size_t total = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            start[k] = total;
            offset[k].assign(groups + 1, 0);
            for (std::size_t g = 0; g < groups; ++g) {
                offset[k][g + 1] = offset[k][g] + n[4 * g + k];
            }
            total += offset[k][groups];
        }
        ensure(a.foffset, 4 * groups * sizeof(std::uint32_t));
        auto* at = static_cast<std::uint32_t*>(a.foffset.contents);
        for (std::size_t g = 0; g < groups; ++g) {
            for (std::size_t k = 0; k < 4; ++k) {
                at[4 * g + k] = static_cast<std::uint32_t>(start[k] + offset[k][g]);
            }
        }
        ensure(a.flists, total * sizeof(std::uint32_t));
        if (moments != nil) {
            zeroed(a.fgx, 12 * std::size_t{f.walk.prm.stride});
        }
        submit([&](id<MTLComputeCommandEncoder> enc) {
            encode_field(enc, moments != nil ? @"pf_field_targets" : @"pf_field_lists", f.walk.prm,
                         moments, {a.fcount, a.foffset, a.flists, moments != nil ? a.fgx : nil});
        });
        if (!std::equal(n.begin(), n.end(), counts)) {
            throw std::logic_error("potflow: the Metal flow field's walk listed differently twice");
        }
        const auto* lists = static_cast<const std::uint32_t*>(a.flists.contents);
        FieldLists l;
        const auto take = [&](std::size_t k, std::vector<std::uint32_t>& o,
                              std::vector<std::uint32_t>& list) {
            o = std::move(offset[k]);
            list.assign(lists + start[k], lists + start[k] + o.back());
        };
        take(0, l.far_offset, l.far);
        take(1, l.near_offset, l.near);
        take(2, l.strip_far_offset, l.strip_far);
        take(3, l.strip_near_offset, l.strip_near);
        const InverseLists v = invert_lists(d_, t, l, groups);
        const auto range = [](const std::vector<std::uint32_t>& o) {
            return [&o](std::size_t i) { return std::array<std::uint32_t, 2>{o[i], o[i + 1]}; };
        };
        const auto same = [](std::size_t i) { return i; };
        f.far = make_chunks(t.nodes, v.far, range(v.far_offset), same, 0, kNoTarget);
        f.near = make_chunks(
            v.leaf.size(), v.near, range(v.near_offset), [&](std::size_t q) { return v.leaf[q]; },
            0, kNoTarget);
        for (const std::uint32_t node : v.leaf) {
            f.near_panels.push_back({static_cast<std::uint32_t>(d_.tree[node].begin),
                                     static_cast<std::uint32_t>(d_.tree[node].end)});
        }
        if (t.strip_nodes > 0) {
            f.strip_near = make_chunks(d_.strips.size(), v.strip_near, range(v.strip_near_offset),
                                       same, 0, kNoTarget);
            f.strip_far = make_chunks(t.strip_nodes, v.strip_far, range(v.strip_far_offset), same,
                                      0, kNoTarget);
        }
        return f;
    }

    // Binds the buffers field.metal's gathers read besides their chunks': the points (5), their
    // weights (6), the panels (9) and their areas (11).
    void bind_field(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:points_ offset:0 atIndex:5];
        [enc setBuffer:adjoint().fw offset:0 atIndex:6];
        [enc setBuffer:panels_ offset:0 atIndex:9];
        [enc setBuffer:bound(area_) offset:0 atIndex:11];
    }

    // Adds chunks c's slots (width floats each, x) into their items' sums (width each, out), in
    // a fixed order.
    static void add_slots(const Chunks& c, const float* x, std::size_t width, double* out) {
        if (c.count == 0) {
            return;
        }
        parallel_for(c.first.size() - 1, [&](std::size_t q) {
            for (std::uint32_t slot = c.first[q]; slot < c.first[q + 1]; ++slot) {
                for (std::size_t k = 0; k < width; ++k) {
                    out[q * width + k] += x[slot * width + k];
                }
            }
        });
    }

    // Encodes field.metal's walk `name` over the points field_points set (parameters prm), with
    // the tree's moments in `moments`, into out: counts, offsets, lists, gx (nil: none).
    void encode_field(id<MTLComputeCommandEncoder> enc, NSString* name, const Params& prm,
                      id<MTLBuffer> moments, std::initializer_list<id<MTLBuffer>> out) {
        Adjoint& a = adjoint();
        [enc setComputePipelineState:dev_.adjoint(name, 1, true)];
        NSUInteger index = 0;
        for (id<MTLBuffer> b : {panels_, points_, s_, sigma_, sw_, strips_, area_}) {
            [enc setBuffer:bound(b) offset:0 atIndex:index++];
        }
        [enc setBytes:&prm length:sizeof(prm) atIndex:8];
        index = 9;
        for (id<MTLBuffer> b : {centre_, left_, right_, range_}) {
            [enc setBuffer:b offset:0 atIndex:index++];
        }
        [enc setBuffer:bound(moments) offset:0 atIndex:14];
        index = 18;
        for (id<MTLBuffer> b : {field_part_, strip_centre_, strip_child_, strip_range_,
                                strip_moments_, a.fw, a.fself}) {
            [enc setBuffer:bound(b) offset:0 atIndex:index++];
        }
        for (id<MTLBuffer> b : out) {
            [enc setBuffer:bound(b) offset:0 atIndex:index++];
        }
        const std::size_t whole = (std::size_t{prm.stride} + kGroup - 1) / kGroup * kGroup;
        [enc dispatchThreads:MTLSizeMake(whole, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
    }

    // The velocity at m field points by the treecode (pf_velocity_tree), for mu and sigma in s_ and
    // sigma_, into out_ in the points' order: the points sorted in Morton order, as six arrays.
    void velocity_tree(const TreeCode& t, const Vec3d* points, std::size_t m, const FieldMap& map) {
        const FieldPoints fp = sort_points(points, m, map, floats(points_, 6 * field_padded(m)));
        ensure(field_moments_, t.nodes * kTreeTerms * sizeof(float));
        ensure(field_order_, fp.m * sizeof(std::uint32_t));
        std::memcpy(field_order_.contents, fp.order.data(), fp.m * sizeof(std::uint32_t));
        ensure(field_part_, fp.mpad);
        std::memcpy(field_part_.contents, fp.part.data(), fp.mpad);
        strip_moments(d_, t, static_cast<const float*>(sw_.contents), 1,
                      floats(strip_moments_, t.strip_nodes * kTreeTerms + 1));
        params_.stride = static_cast<std::uint32_t>(fp.mpad);
        params_.theta = static_cast<float>(t.theta);
        params_.strip_theta = static_cast<float>(t.theta * kStripTheta);
        const std::size_t whole = (fp.mpad + kGroup - 1) / kGroup * kGroup;  // thread groups
        run(dev_.velocity_tree, nullptr, static_cast<int>(whole), 1,
            {panels_, points_, s_, sigma_, sw_, strips_, area_, out_, nil, centre_, left_, right_,
             range_, field_order_, field_moments_, nil, nil, nil, field_part_, strip_centre_,
             strip_child_, strip_range_, strip_moments_},  // 15-17: the targets' (run)
            [&](id<MTLComputeCommandEncoder> enc) {
                encode_moments(enc, t, 1, 2, field_moments_);  // doublets less sources
            });
    }

    // The clusters on the GPU, for the operators' kernels, the upward pass and the flow field's
    // tree walk: centres and radii, children, panel ranges, leaves and levels; and the panels'
    // areas.
    void upload_clusters(const TreeCode& t) {
        centre_ = buffer(t.center.data(), t.center.size() * sizeof(float));
        leaves_ = buffer(t.leaves.data(), t.leaves.size() * sizeof(std::uint32_t));
        leaf_range_ = buffer(t.leaf_range.data(), t.leaf_range.size() * sizeof(std::uint32_t));
        level_ = buffer(t.level.data(), t.level.size() * sizeof(std::uint32_t));
        left_ = buffer(t.left.data(), t.left.size() * sizeof(std::int32_t));
        right_ = buffer(t.right.data(), t.right.size() * sizeof(std::int32_t));
        std::vector<std::uint32_t> range(2 * t.nodes);
        for (std::size_t a = 0; a < t.nodes; ++a) {
            range[2 * a] = d_.tree[a].begin;
            range[2 * a + 1] = d_.tree[a].end;
        }
        range_ = buffer(range.data(), range.size() * sizeof(std::uint32_t));
        area_ = buffer(d_.area.data(), d_.area.size() * sizeof(float));
        // The strips' clusters (one bound but unread without strips) and their frame.
        const std::size_t sn = std::max<std::size_t>(1, t.strip_nodes);
        std::vector<float> sc(t.strip_center);
        std::vector<std::int32_t> child(2 * sn, -1);
        std::vector<std::uint32_t> srange(t.strip_range);
        sc.resize(4 * sn), srange.resize(2 * sn);
        for (std::size_t a = 0; a < t.strip_nodes; ++a) {
            child[2 * a] = t.strip_left[a];
            child[2 * a + 1] = t.strip_right[a];
        }
        strip_centre_ = buffer(sc.data(), sc.size() * sizeof(float));
        strip_child_ = buffer(child.data(), child.size() * sizeof(std::int32_t));
        strip_range_ = buffer(srange.data(), srange.size() * sizeof(std::uint32_t));
        std::memcpy(params_.frame, t.frame, sizeof(params_.frame));
        params_.strip_nodes = static_cast<std::uint32_t>(t.strip_nodes);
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

    id<MTLBuffer> buffer(const void* data, std::size_t bytes) {
        id<MTLBuffer> b = [dev_.device newBufferWithLength:std::max<std::size_t>(bytes, 16)
                                                   options:MTLResourceStorageModeShared];
        if (b == nil) {
            throw std::runtime_error("potflow: out of GPU memory");
        }
        if (data != nullptr && bytes > 0) {
            std::memcpy(b.contents, data, bytes);
        }
        return b;
    }

    // Grows a shared buffer to at least `bytes`.
    void ensure(id<MTLBuffer> __strong& b, std::size_t bytes) {
        if (b == nil || b.length < bytes) {
            b = buffer(nullptr, bytes);
        }
    }
    float* floats(id<MTLBuffer> __strong& b, std::size_t count) {
        ensure(b, count * sizeof(float));
        return static_cast<float*>(b.contents);
    }

    // b, or for an argument a kernel does not read without it (the dense operators have no tree),
    // a placeholder: Metal wants every argument bound.
    id<MTLBuffer> bound(id<MTLBuffer> b) const { return b != nil ? b : panels_; }

    // The buffers every target kernel may read: Neumann vectors (15), the targets' rounding errors
    // (16) and the panels' (17).
    void bind_targets(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:q_ offset:0 atIndex:15];
        [enc setBuffer:tlo_ offset:0 atIndex:16];
        [enc setBuffer:lo_ offset:0 atIndex:17];
    }

    // The dispatches of an operator for k vectors: the plain pipeline's over the targets before
    // neumann_from_ in `splits`, the sheets' over the others, and the plain one's again over those
    // whose potentials have rows (PanelData::rows). The last two take more splits, as they are
    // few, so that they fill the GPU too and do not trail the first (M4 Max, direct sums with as
    // many and with more: 4,956-panel wing 0.70 and 0.54 ms, 128,636-panel wing 63 and 59 ms).
    // Targets [first, end), whose rows are `row` further, write splits x k x (end - first)
    // float-floats from out on in out_.
    struct Range {
        bool sheets;
        std::size_t first, end, row, splits, out;
    };
    [[nodiscard]] std::vector<Range> ranges(std::size_t k, std::size_t splits) const {
        std::vector<Range> all;
        std::size_t out = 0;
        const auto add = [&](bool sheets, std::size_t first, std::size_t end, std::size_t row,
                             std::size_t most) {
            if (first < end) {
                const std::size_t sp =
                    std::clamp<std::size_t>(splits * d_.npad / (end - first), splits, most);
                all.push_back({sheets, first, end, row, sp, out});
                out += sp * k * (end - first);
            }
        };
        const std::size_t few = std::max(splits, kMaxNeumannSplits);
        add(false, 0, neumann_from_, 0, splits);
        add(true, neumann_from_, d_.npad, 0, few);
        add(false, d_.target(d_.npad), d_.npad, d_.rows - d_.npad, few);
        return all;
    }
    // out_'s size for them, in floats.
    [[nodiscard]] std::size_t out_floats(std::size_t k, std::size_t splits) const {
        const Range last = ranges(k, splits).back();
        return 2 * (last.out + last.splits * k * (last.end - last.first));
    }

    // Dispatches operator kernel `which` for k vectors over their ranges, into out_.
    void dispatch(id<MTLComputeCommandEncoder> enc, Kernels which, int k, std::size_t splits) {
        dispatch(
            enc, [&](bool sheets) { return ((sheets ? *sheets_ : dev_.plain).*which)[k]; }, k,
            splits);
    }
    // Likewise with pipeline(sheets), for k outputs per target.
    template <class Pipeline>
    void dispatch(id<MTLComputeCommandEncoder> enc, Pipeline&& pipeline, int k,
                  std::size_t splits) {
        for (const Range& r : ranges(static_cast<std::size_t>(k), splits)) {
            Params prm = params_;
            prm.first = static_cast<std::uint32_t>(r.first);
            prm.stride = static_cast<std::uint32_t>(r.end - r.first);
            prm.row = static_cast<std::uint32_t>(r.row);
            prm.out = static_cast<std::uint32_t>(r.out);
            [enc setComputePipelineState:pipeline(r.sheets)];
            [enc setBytes:&prm length:sizeof(prm) atIndex:8];
            [enc dispatchThreads:MTLSizeMake(r.end - r.first, r.splits, 1)
                threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
        }
    }

    // Encodes kernel ps over n x splits threads, or with ps nil operator kernel `which` for n
    // vectors (dispatch), with the buffers at their indices in the list (nil: none) and the
    // parameters at 8, and waits for it.
    template <class Before>
    void run(id<MTLComputePipelineState> ps, Kernels which, int n, std::size_t splits,
             std::initializer_list<id<MTLBuffer>> buffers, Before&& before) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [dev_.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            before(enc);
            NSUInteger index = 0;
            for (id<MTLBuffer> b : buffers) {
                if (b != nil) {
                    [enc setBuffer:b offset:0 atIndex:index];
                }
                ++index;
            }
            bind_targets(enc);
            if (ps == nil) {
                dispatch(enc, which, n, splits);
            } else {
                [enc setComputePipelineState:ps];
                [enc setBytes:&params_ length:sizeof(params_) atIndex:8];
                [enc dispatchThreads:MTLSizeMake(static_cast<std::size_t>(n), splits, 1)
                    threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                throw std::runtime_error(std::string("potflow: Metal kernel failed: ") +
                                         cb.error.localizedDescription.UTF8String);
            }
        }
    }
    void run(id<MTLComputePipelineState> ps, Kernels which, int n, std::size_t splits,
             std::initializer_list<id<MTLBuffer>> buffers) {
        run(ps, which, n, splits, buffers, [](id<MTLComputeCommandEncoder>) {});
    }

    // Encodes the treecode's upward pass for tree t (the clusters upload_clusters put on the GPU)
    // into moments (vector, node, term): for the k strength vectors in s_, sources (mode 0) or
    // doublets (1), or for the flow field doublets of s_ less sources of sigma_ (2, k = 1); the
    // leaves', then the other nodes' a level at a time from the deepest.
    void encode_moments(id<MTLComputeCommandEncoder> enc, const TreeCode& t, int k,
                        std::uint32_t mode, id<MTLBuffer> moments) {
        MomentParams mp{static_cast<std::uint32_t>(t.leaves.size()),
                        static_cast<std::uint32_t>(d_.n), static_cast<std::uint32_t>(t.nodes),
                        static_cast<std::uint32_t>(k), mode};
        [enc setComputePipelineState:dev_.leaf_moments];
        NSUInteger index = 0;
        for (id<MTLBuffer> b : {leaves_, leaf_range_, centre_, panels_, area_, s_, moments}) {
            [enc setBuffer:b offset:0 atIndex:index++];
        }
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc setBuffer:(mode == 2 ? sigma_ : s_) offset:0 atIndex:8];
        [enc dispatchThreads:MTLSizeMake(mp.count * mp.k, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:dev_.shift_moments];
        index = 0;
        for (id<MTLBuffer> b : {level_, left_, right_, centre_, moments}) {
            [enc setBuffer:b offset:0 atIndex:index++];
        }
        for (std::size_t lv = 0; lv + 1 < t.level_offset.size(); ++lv) {
            mp.count = t.level_offset[lv + 1] - t.level_offset[lv];
            [enc setBufferOffset:t.level_offset[lv] * sizeof(std::uint32_t) atIndex:0];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(mp.count * mp.k, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

    // Runs, in one command buffer, the upward pass for the k strength vectors in s_ into moments_
    // and then tree kernel `which` (dispatch), with the buffers at their indices in the list.
    // The moments buffer must be large enough already (ensure_moments): the list holds it.
    void ensure_moments(int k) {
        ensure(moments_, static_cast<std::size_t>(k) * tree_->nodes * kTreeTerms * sizeof(float));
    }
    void run_tree(Kernels which, int k, bool doublet,
                  std::initializer_list<id<MTLBuffer>> buffers) {
        run(nil, which, k, tree_splits_, buffers, [&](id<MTLComputeCommandEncoder> enc) {
            encode_moments(enc, *tree_, k, doublet ? 1 : 0, moments_);
        });
    }

    // y (k x m, original order) <- the sums over splits of the float-float results (laid out as
    // ranges says).
    void scatter(int k, double* y, std::size_t splits) {
        const auto kk = static_cast<std::size_t>(k);
        rows_.resize(kk * d_.rows);
        for (const Range& r : ranges(kk, splits)) {
            const float* o = static_cast<const float*>(out_.contents) + 2 * r.out;
            const std::size_t stride = r.end - r.first;
            for (std::size_t c = 0; c < kk; ++c) {
                double* row = &rows_[c * d_.rows + r.first + r.row];
                for (std::size_t s = 0; s < stride; ++s) {
                    double sum = 0;
                    for (std::size_t p = 0; p < r.splits; ++p) {
                        const float* q = o + 2 * ((p * kk + c) * stride + s);
                        sum += double(q[0]) + double(q[1]);
                    }
                    row[s] = sum;
                }
            }
        }
        scatter_sorted(d_, rows_.data(), k, y);
    }

    Device& dev_;
    PanelData d_;
    const Pipelines* sheets_ = nullptr;  // with Neumann rows, if there are any
    std::size_t neumann_from_;            // the first target of the sheets' kernels
    std::size_t splits_ = 1, tree_splits_ = 1;
    Params params_{};
    id<MTLBuffer> panels_ = nil, tx_ = nil, ty_ = nil, tz_ = nil, q_ = nil, strips_ = nil;
    id<MTLBuffer> tlo_ = nil, lo_ = nil, beside_ = nil;
    std::vector<double> rows_; // scatter's
    id<MTLBuffer> s_ = nil, sw_ = nil, sigma_ = nil, points_ = nil, out_ = nil;
    double field_theta_;
    std::unique_ptr<TreeCode> tree_, field_tree_;
    id<MTLBuffer> centre_ = nil, far_offset_ = nil, far_ = nil, near_offset_ = nil, near_ = nil;
    id<MTLBuffer> area_ = nil, moments_ = nil;
    id<MTLBuffer> leaves_ = nil, leaf_range_ = nil, left_ = nil, right_ = nil, level_ = nil;
    id<MTLBuffer> range_ = nil, field_order_ = nil, field_moments_ = nil, field_part_ = nil;
    id<MTLBuffer> strip_centre_ = nil, strip_child_ = nil, strip_range_ = nil, strip_lists_ = nil;
    id<MTLBuffer> strip_moments_ = nil;
    std::unique_ptr<Blocks> blocks_;
    std::unique_ptr<Adjoint> adjoint_;
};

} // namespace

std::unique_ptr<Backend> make_metal_backend(const Geometry& geometry, const BackendOptions& options,
                                            std::string* why_not) {
    Device& dev = Device::get(); // initialised once, thread-safely
    if (!dev.ok()) {
        if (why_not != nullptr) {
            *why_not = dev.error;
        }
        return nullptr;
    }
    return std::make_unique<MetalBackend>(geometry, options, dev);
}

} // namespace potflow::detail
