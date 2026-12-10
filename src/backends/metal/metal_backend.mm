// The Metal backend: the shared kernels on Apple GPUs, in unified memory (no copies).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#include "backends/blocks.hpp"
#include "backends/panel_data.hpp"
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
        MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&k type:MTLDataTypeUInt atIndex:0];
        if (sheets) {
            [cv setConstantValue:&sheets type:MTLDataTypeBool atIndex:1];
        }
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:cv error:&err];
        if (fn == nil) {
            error = err.localizedDescription.UTF8String;
            return nil;
        }
        id<MTLComputePipelineState> ps = [device newComputePipelineStateWithFunction:fn error:&err];
        if (ps == nil) {
            error = err.localizedDescription.UTF8String;
        }
        return ps;
    }

    [[nodiscard]] bool ok() const { return error.empty(); }

    static Device& get() {
        static Device d;
        return d;
    }

private:
    std::once_flag sheets_once_, blocks_once_;
    Pipelines sheets_;
    BlockPipelines blocks_;
};

class MetalBackend final : public Backend {
public:
    // Each group's lists are split over several SIMD-groups, which keeps the GPU full and evens
    // out the groups' unequal work (M4 Max, 129k panels: 8.8 ms unsplit, 5.5 in 8 splits; 12k:
    // 1.2 and 0.5).
    static constexpr std::size_t kTreeSplits = 8;
    static constexpr std::size_t kMaxNeumannSplits = 32;

    // The treecode pays off from about this many panels (M4 Max, solves: 1.4 times as fast at 12k
    // panels, 2.2 at 37k, 4.3 at 129k, 8.2 at 329k; slightly faster even at 5k).
    static constexpr std::size_t kTreeMinPanels = 5000;

    MetalBackend(const Geometry& g, const BackendOptions& options, Device& dev)
        : dev_(dev), d_(make_panel_data(g, options.far_field_ratio, kGroup)),
          neumann_from_(d_.npad), field_theta_(field_theta(options)) {
        if (const double theta = tree_theta_for(options, d_.n, kTreeMinPanels); theta > 0) {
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
        std::memcpy(params_.dir, d_.dir, sizeof(params_.dir));
    }

    [[nodiscard]] std::string name() const override {
        return std::string("metal-") + dev_.device.name.UTF8String + (tree_ ? "-tree" : "");
    }

    void apply(const double* mu, double* y, int k) override {
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const auto off = static_cast<std::size_t>(done) * d_.m;
            float* s = floats(s_, static_cast<std::size_t>(kk) * d_.n);
            gather_sorted(d_, mu + off, kk, s);
            float* sw = floats(sw_, static_cast<std::size_t>(kk) * d_.strips.size() + 1);
            strip_strengths(d_, s, kk, sw);
            if (tree_) {
                ensure(out_, out_floats(kk, tree_splits_) * sizeof(float));
                ensure_moments(kk);
                strip_moments(d_, *tree_, sw, kk,
                              floats(strip_moments_, static_cast<std::size_t>(kk) *
                                                         tree_->strip_nodes * kTreeTerms + 1));
                run_tree(&Pipelines::apply_tree, kk, true,
                         {panels_, tx_, ty_, tz_, s_, strips_, sw_, out_, nil, centre_, far_offset_,
                          far_, near_offset_, near_, moments_, nil, nil, nil, strip_centre_,
                          strip_lists_, strip_moments_});
                scatter(kk, y + off, tree_splits_);
                continue;
            }
            ensure(out_, out_floats(kk, splits_) * sizeof(float));
            run(nil, &Pipelines::apply, kk, splits_, {panels_, tx_, ty_, tz_, s_, strips_, sw_, out_});
            scatter(kk, y + off, splits_);
        }
    }

    void source(const double* sigma, double* b, int k) override {
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const auto off = static_cast<std::size_t>(done) * d_.m;
            float* s = floats(s_, static_cast<std::size_t>(kk) * d_.n);
            gather_sorted(d_, sigma + off, kk, s);
            if (tree_) {
                ensure(out_, out_floats(kk, tree_splits_) * sizeof(float));
                ensure_moments(kk);
                run_tree(&Pipelines::source_tree, kk, false,
                         {panels_, tx_, ty_, tz_, s_, area_, nil, out_, nil, centre_, far_offset_,
                          far_, near_offset_, near_, moments_});
                scatter(kk, b + off, tree_splits_);
                continue;
            }
            ensure(out_, out_floats(kk, splits_) * sizeof(float));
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

private:
    struct Blocks {
        double reach = 0;
        std::size_t count = 0, max_size = 0;
        id<MTLBuffer> offset, panel, matrix, factors, perm, core_size, strip_offset, strip_of;
        id<MTLBuffer> order, in, out;  // the panels' unknowns; M^-1's vectors, as floats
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


    // The buffers every target kernel may read: Neumann vectors (15), the targets' rounding errors
    // (16) and the panels' (17).
    void bind_targets(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:q_ offset:0 atIndex:15];
        [enc setBuffer:tlo_ offset:0 atIndex:16];
        [enc setBuffer:lo_ offset:0 atIndex:17];
    }

    // The splits of the Neumann targets' dispatch, where the others' take `splits`: more, as they
    // are few, so that it fills the GPU too and does not trail the other (M4 Max, direct sums with
    // as many and with more: 4,956-panel wing 0.70 and 0.54 ms, 128,636-panel wing 63 and 59 ms).
    [[nodiscard]] std::size_t neumann_splits(std::size_t splits) const {
        const std::size_t tail = d_.npad - neumann_from_;
        return tail == 0 ? splits
                         : std::clamp<std::size_t>(splits * d_.npad / tail, splits, kMaxNeumannSplits);
    }

    // out_'s size for k vectors in `splits` (floats): the plain targets' outputs, splits x k x
    // neumann_from_ float-floats, then the Neumann targets', neumann_splits x k x the rest.
    [[nodiscard]] std::size_t out_floats(int k, std::size_t splits) const {
        return 2 * static_cast<std::size_t>(k) *
               (splits * neumann_from_ + neumann_splits(splits) * (d_.npad - neumann_from_));
    }

    // Dispatches operator kernel `which` for k vectors: the plain pipeline's over the targets
    // before neumann_from_ in `splits`, the sheets' over the others in neumann_splits, into out_.
    void dispatch(id<MTLComputeCommandEncoder> enc, Kernels which, int k, std::size_t splits) {
        const auto go = [&](const Pipelines& p, std::size_t first, std::size_t end,
                            std::size_t sp, std::size_t out) {
            Params prm = params_;
            prm.first = static_cast<std::uint32_t>(first);
            prm.stride = static_cast<std::uint32_t>(end - first);
            prm.out = static_cast<std::uint32_t>(out);
            [enc setComputePipelineState:(p.*which)[k]];
            [enc setBytes:&prm length:sizeof(prm) atIndex:8];
            [enc dispatchThreads:MTLSizeMake(end - first, sp, 1)
                threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
        };
        if (neumann_from_ > 0) {
            go(dev_.plain, 0, neumann_from_, splits, 0);
        }
        if (neumann_from_ < d_.npad) {
            go(*sheets_, neumann_from_, d_.npad, neumann_splits(splits),
               splits * static_cast<std::size_t>(k) * neumann_from_);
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
        struct MomentParams {
            std::uint32_t count, n, nodes, k, doublet;
        } mp{static_cast<std::uint32_t>(t.leaves.size()), static_cast<std::uint32_t>(d_.n),
             static_cast<std::uint32_t>(t.nodes), static_cast<std::uint32_t>(k), mode};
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

    // y (k x m, original order) <- the sums over splits of the float-float results (sorted, laid
    // out as out_floats says).
    void scatter(int k, double* y, std::size_t splits) const {
        const auto kk = static_cast<std::size_t>(k);
        const auto range = [&](const float* o, std::size_t first, std::size_t end,
                               std::size_t sp) {
            const std::size_t stride = end - first;
            end = std::min(end, d_.m);
            for (std::size_t c = 0; c < kk; ++c) {
                double* yc = y + c * d_.m;
                for (std::size_t s = first; s < end; ++s) {
                    double sum = 0;
                    for (std::size_t p = 0; p < sp; ++p) {
                        const float* q = o + 2 * ((p * kk + c) * stride + s - first);
                        sum += double(q[0]) + double(q[1]);
                    }
                    yc[d_.order[s]] = sum;
                }
            }
        };
        const auto* o = static_cast<const float*>(out_.contents);
        range(o, 0, neumann_from_, splits);
        range(o + 2 * splits * kk * neumann_from_, neumann_from_, d_.npad, neumann_splits(splits));
    }

    Device& dev_;
    PanelData d_;
    const Pipelines* sheets_ = nullptr;  // with Neumann rows, if there are any
    std::size_t neumann_from_;            // the first target of the sheets' kernels
    std::size_t splits_ = 1, tree_splits_ = 1;
    Params params_{};
    id<MTLBuffer> panels_ = nil, tx_ = nil, ty_ = nil, tz_ = nil, q_ = nil, strips_ = nil;
    id<MTLBuffer> tlo_ = nil, lo_ = nil;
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
