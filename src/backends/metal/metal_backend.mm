// The Metal backend: the shared kernels on Apple GPUs, in unified memory (no copies).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/panel_data.hpp"
#include "backends/treecode.hpp"
#include "core/backend.hpp"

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

struct Params {
    std::uint32_t n, npad, strips, m;
    float dir[3];
    std::uint32_t nodes;
};

// The device and compiled pipelines, made once per process: compiling takes a few hundred ms.
// The operator pipelines for each right-hand side count k.
struct Pipelines {
    id<MTLComputePipelineState> apply[kMaxK + 1] = {};
    id<MTLComputePipelineState> source[kMaxK + 1] = {};
    id<MTLComputePipelineState> apply_tree[kMaxK + 1] = {};
    id<MTLComputePipelineState> source_tree[kMaxK + 1] = {};
};

struct Device {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    Pipelines plain;
    id<MTLComputePipelineState> leaf_moments = nil, shift_moments = nil;
    id<MTLComputePipelineState> velocity = nil;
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
            plain = pipelines(false, false);
            velocity = pipeline(@"pf_velocity", 1);
            leaf_moments = pipeline(@"pf_leaf_moments", 1);
            shift_moments = pipeline(@"pf_shift_moments", 1);
        }
    }

    // The pipelines with Neumann rows compiled in (sheets), or over listed target groups (listed:
    // the tree kernels only).
    Pipelines pipelines(bool sheets, bool listed) {
        Pipelines p;
        for (int k = 1; k <= kMaxK; ++k) {
            const auto kk = static_cast<std::uint32_t>(k);
            if (!listed) {
                p.apply[k] = pipeline(@"pf_apply", kk, sheets);
                p.source[k] = pipeline(@"pf_source", kk, sheets);
            }
            p.apply_tree[k] = pipeline(@"pf_apply_tree", kk, sheets, listed);
            p.source_tree[k] = pipeline(@"pf_source_tree", kk, sheets, listed);
        }
        return p;
    }

    // The other pipelines, built on first use.
    const Pipelines& variant(bool sheets, bool listed) {
        const int v = int(sheets) + 2 * int(listed) - 1;
        std::call_once(variants_once_[v], [&] {
            @autoreleasepool {
                variants_[v] = pipelines(sheets, listed);
            }
        });
        if (!ok()) {
            throw std::runtime_error("potflow: Metal kernels failed to compile: " + error);
        }
        return variants_[v];
    }

    id<MTLComputePipelineState> pipeline(NSString* name, std::uint32_t k, bool sheets = false,
                                         bool listed = false) {
        MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&k type:MTLDataTypeUInt atIndex:0];
        if (sheets) {
            [cv setConstantValue:&sheets type:MTLDataTypeBool atIndex:1];
        }
        if (listed) {
            [cv setConstantValue:&listed type:MTLDataTypeBool atIndex:2];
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
    std::once_flag variants_once_[3];
    Pipelines variants_[3];
};

class MetalBackend final : public Backend {
public:
    // Each group's lists are split over several SIMD-groups, which keeps the GPU full and evens
    // out the groups' unequal work (M4 Max, 129k panels: 8.8 ms unsplit, 5.5 in 8 splits; 12k:
    // 1.2 and 0.5).
    static constexpr std::size_t kTreeSplits = 8;

    // The treecode pays off from about this many panels (M4 Max, solves: 1.4 times as fast at 12k
    // panels, 2.2 at 37k, 4.3 at 129k, 8.2 at 329k; slightly faster even at 5k).
    static constexpr std::size_t kTreeMinPanels = 5000;

    MetalBackend(const Geometry& g, const BackendOptions& options, Device& dev)
        : dev_(dev), d_(make_panel_data(g, options.far_field_ratio, kGroup)), pipes_(&dev.plain) {
        if (const double theta = tree_theta_for(options, d_.n, kTreeMinPanels); theta > 0) {
            tree_ = std::make_unique<TreeCode>(make_treecode(d_, theta));
            const TreeCode& t = *tree_;
            centre_ = buffer(t.center.data(), t.center.size() * sizeof(float));
            far_offset_ = buffer(t.far_offset.data(), t.far_offset.size() * sizeof(std::uint32_t));
            far_ = buffer(t.far.data(), t.far.size() * sizeof(std::uint32_t));
            near_offset_ =
                buffer(t.near_offset.data(), t.near_offset.size() * sizeof(std::uint32_t));
            near_ = buffer(t.near.data(), t.near.size() * sizeof(std::uint32_t));
            area_ = buffer(d_.area.data(), d_.area.size() * sizeof(float));
            basis_ = buffer(t.basis.data(), t.basis.size() * sizeof(float));
            leaves_ = buffer(t.leaves.data(), t.leaves.size() * sizeof(std::uint32_t));
            leaf_range_ = buffer(t.leaf_range.data(), t.leaf_range.size() * sizeof(std::uint32_t));
            left_ = buffer(t.left.data(), t.left.size() * sizeof(std::int32_t));
            right_ = buffer(t.right.data(), t.right.size() * sizeof(std::int32_t));
            level_ = buffer(t.level.data(), t.level.size() * sizeof(std::uint32_t));
            params_.nodes = static_cast<std::uint32_t>(t.nodes);
            tree_splits_ = kTreeSplits;
        }
        if (!d_.qx.empty()) {
            list_neumann_groups();
        }
        // Small problems split each target's panel sum over several thread groups, so that the
        // GPU has enough threads in flight.
        const std::size_t want = 64 * 1024;
        splits_ =
            std::clamp<std::size_t>(want / d_.npad, 1, std::max<std::size_t>(1, d_.n / kGroup));
        panels_ = buffer(d_.panels.data(), d_.panels.size() * sizeof(PanelRecord));
        tx_ = buffer(d_.tx.data(), d_.npad * sizeof(float));
        ty_ = buffer(d_.ty.data(), d_.npad * sizeof(float));
        tz_ = buffer(d_.tz.data(), d_.npad * sizeof(float));
        tlo_ = buffer(nullptr, d_.npad * 4 * sizeof(float));
        auto* tl = static_cast<float*>(tlo_.contents);
        for (std::size_t s = 0; s < d_.npad; ++s) {
            tl[4 * s] = d_.lx[s];
            tl[4 * s + 1] = d_.ly[s];
            tl[4 * s + 2] = d_.lz[s];
            tl[4 * s + 3] = 0.0f;
        }
        lo_ = buffer(d_.lo.data(), d_.lo.size() * sizeof(PanelLo));
        if (!d_.qx.empty()) {
            q_ = buffer(nullptr, d_.npad * 4 * sizeof(float));
            auto* q = static_cast<float*>(q_.contents);
            for (std::size_t s = 0; s < d_.npad; ++s) {
                q[4 * s] = d_.qx[s];
                q[4 * s + 1] = d_.qy[s];
                q[4 * s + 2] = d_.qz[s];
                q[4 * s + 3] = d_.reach[s];
            }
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
            const auto off = static_cast<std::size_t>(done) * d_.n;
            float* s = floats(s_, static_cast<std::size_t>(kk) * d_.n);
            gather_sorted(d_, mu + off, kk, s);
            float* sw = floats(sw_, static_cast<std::size_t>(kk) * d_.strips.size() + 1);
            strip_strengths(d_, s, kk, sw);
            if (tree_) {
                ensure(out_, tree_splits_ * static_cast<std::size_t>(kk) * d_.npad * 2 *
                                 sizeof(float));
                ensure_moments(kk);
                run_tree(pipes_->apply_tree[kk], neumann_ ? neumann_->apply_tree[kk] : nil, kk,
                         true,
                         {panels_, tx_, ty_, tz_, s_, strips_, sw_, out_, nil, centre_, far_offset_,
                          far_, near_offset_, near_, moments_});
                scatter(kk, y + off, tree_splits_);
                continue;
            }
            ensure(out_, splits_ * static_cast<std::size_t>(kk) * d_.npad * 2 * sizeof(float));
            run(pipes_->apply[kk], d_.npad, splits_, {panels_, tx_, ty_, tz_, s_, strips_, sw_, out_});
            scatter(kk, y + off, splits_);
        }
    }

    void source(const double* sigma, double* b, int k) override {
        for (int done = 0; done < k; done += kMaxK) {
            const int kk = std::min(kMaxK, k - done);
            const auto off = static_cast<std::size_t>(done) * d_.n;
            float* s = floats(s_, static_cast<std::size_t>(kk) * d_.n);
            gather_sorted(d_, sigma + off, kk, s);
            if (tree_) {
                ensure(out_, tree_splits_ * static_cast<std::size_t>(kk) * d_.npad * 2 *
                                 sizeof(float));
                ensure_moments(kk);
                run_tree(pipes_->source_tree[kk], neumann_ ? neumann_->source_tree[kk] : nil, kk,
                         false,
                         {panels_, tx_, ty_, tz_, s_, area_, nil, out_, nil, centre_, far_offset_,
                          far_, near_offset_, near_, moments_});
                scatter(kk, b + off, tree_splits_);
                continue;
            }
            ensure(out_, splits_ * static_cast<std::size_t>(kk) * d_.npad * 2 * sizeof(float));
            run(pipes_->source[kk], d_.npad, splits_, {panels_, tx_, ty_, tz_, s_, nil, nil, out_});
            scatter(kk, b + off, splits_);
        }
    }

    void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                  Vec3d* grad) override {
        if (m == 0) {
            return;
        }
        float* p = floats(points_, 6 * m);
        for (std::size_t i = 0; i < m; ++i) {
            split(points[i], &p[6 * i], &p[6 * i + 3]);
        }
        float* s = floats(s_, d_.n);
        gather_sorted(d_, mu, 1, s);
        strip_strengths(d_, s, 1, floats(sw_, d_.strips.size() + 1));
        gather_sorted(d_, sigma, 1, floats(sigma_, d_.n));
        ensure(out_, 3 * m * 2 * sizeof(float));
        params_.m = static_cast<std::uint32_t>(m);
        run(dev_.velocity, m, 1, {panels_, points_, s_, sigma_, sw_, strips_, nil, out_});
        const auto* o = static_cast<const float*>(out_.contents);
        for (std::size_t i = 0; i < m; ++i) {
            const float* q = o + 6 * i;
            grad[i] = {double(q[0]) + double(q[1]), double(q[2]) + double(q[3]),
                       double(q[4]) + double(q[5])};
        }
    }

private:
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

    // Encodes one kernel over threads x splits threads with the buffers at their indices in the
    // list (nil: none) and the parameters at 8, and waits for it.
    void run(id<MTLComputePipelineState> ps, std::size_t threads, std::size_t splits,
             std::initializer_list<id<MTLBuffer>> buffers) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [dev_.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps];
            NSUInteger index = 0;
            for (id<MTLBuffer> b : buffers) {
                if (b != nil) {
                    [enc setBuffer:b offset:0 atIndex:index];
                }
                ++index;
            }
            [enc setBytes:&params_ length:sizeof(params_) atIndex:8];
            bind_targets(enc);
            [enc dispatchThreads:MTLSizeMake(threads, splits, 1)
                threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                throw std::runtime_error(std::string("potflow: Metal kernel failed: ") +
                                         cb.error.localizedDescription.UTF8String);
            }
        }
    }

    // Encodes in one command buffer the treecode's upward pass for the k strength vectors in s_
    // (the leaves' moments, then the other nodes a level at a time from the deepest) and then the
    // tree kernel ps over all targets, or, with neumann_ps, ps over the plain groups and neumann_ps
    // over the others, with the buffers at their indices in the list; and waits.
    // The moments buffer must be large enough already (ensure_moments): the list holds it.
    void ensure_moments(int k) {
        ensure(moments_, static_cast<std::size_t>(k) * tree_->nodes * kTreeTerms * sizeof(float));
    }
    void run_tree(id<MTLComputePipelineState> ps, id<MTLComputePipelineState> neumann_ps, int k,
                  bool doublet, std::initializer_list<id<MTLBuffer>> buffers) {
        const TreeCode& t = *tree_;
        struct MomentParams {
            std::uint32_t count, n, nodes, k, doublet;
        } mp{static_cast<std::uint32_t>(t.leaves.size()), static_cast<std::uint32_t>(d_.n),
             static_cast<std::uint32_t>(t.nodes), static_cast<std::uint32_t>(k),
             static_cast<std::uint32_t>(doublet)};
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [dev_.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [enc setComputePipelineState:dev_.leaf_moments];
            NSUInteger index = 0;
            for (id<MTLBuffer> b : {leaves_, leaf_range_, basis_, panels_, area_, s_, moments_}) {
                [enc setBuffer:b offset:0 atIndex:index++];
            }
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(mp.count * mp.k, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:dev_.shift_moments];
            index = 0;
            for (id<MTLBuffer> b : {level_, left_, right_, centre_, moments_}) {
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
            [enc setComputePipelineState:ps];
            index = 0;
            for (id<MTLBuffer> b : buffers) {
                if (b != nil) {
                    [enc setBuffer:b offset:0 atIndex:index];
                }
                ++index;
            }
            [enc setBytes:&params_ length:sizeof(params_) atIndex:8];
            bind_targets(enc);
            if (neumann_ps == nil) {
                [enc dispatchThreads:MTLSizeMake(d_.npad, tree_splits_, 1)
                    threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
            } else {
                const auto listed = [&](id<MTLComputePipelineState> p, id<MTLBuffer> list,
                                        std::size_t groups) {
                    [enc setComputePipelineState:p];
                    [enc setBuffer:list offset:0 atIndex:18];
                    [enc dispatchThreads:MTLSizeMake(groups * kTreeGroup, tree_splits_, 1)
                        threadsPerThreadgroup:MTLSizeMake(kGroup, 1, 1)];
                };
                listed(neumann_ps, neumann_groups_, neumann_count_);
                listed(ps, plain_groups_, plain_count_);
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

    // Neumann rows' kernels cost every target registers and, where a SIMD group holds both kinds of
    // row, both paths. With the treecode, the target groups with Neumann rows (few: they have a
    // subtree of their own) take them and the others the plain kernels, each over a list of groups,
    // concurrently (M4 Max, 129k-panel wing with 1.9% of its rows Neumann: operators 2% slower
    // than with none, where all targets taking them are 8-11% slower). Without the treecode, or
    // with Neumann rows in every group, all targets take them.
    void list_neumann_groups() {
        std::vector<std::uint32_t> plain, neumann;
        for (std::size_t g = 0; tree_ != nullptr && g * kTreeGroup < d_.n; ++g) {
            bool any = false;
            for (std::size_t s = g * kTreeGroup; s < std::min(d_.n, (g + 1) * kTreeGroup); ++s) {
                any = any || d_.qx[s] != 0.0f || d_.qy[s] != 0.0f || d_.qz[s] != 0.0f;
            }
            (any ? neumann : plain).push_back(static_cast<std::uint32_t>(g));
        }
        if (plain.empty()) {
            pipes_ = &dev_.variant(true, false);
            return;
        }
        pipes_ = &dev_.variant(false, true);
        neumann_ = &dev_.variant(true, true);
        plain_groups_ = buffer(plain.data(), plain.size() * sizeof(std::uint32_t));
        neumann_groups_ = buffer(neumann.data(), neumann.size() * sizeof(std::uint32_t));
        plain_count_ = plain.size();
        neumann_count_ = neumann.size();
    }

    // y (k x n, original order) <- the sums over splits of the float-float results
    // (splits x k x npad, sorted).
    void scatter(int k, double* y, std::size_t splits) const {
        const auto* o = static_cast<const float*>(out_.contents);
        const auto kk = static_cast<std::size_t>(k);
        for (std::size_t c = 0; c < kk; ++c) {
            double* yc = y + c * d_.n;
            for (std::size_t s = 0; s < d_.n; ++s) {
                double sum = 0;
                for (std::size_t p = 0; p < splits; ++p) {
                    const float* q = o + 2 * ((p * kk + c) * d_.npad + s);
                    sum += double(q[0]) + double(q[1]);
                }
                yc[d_.order[s]] = sum;
            }
        }
    }

    Device& dev_;
    PanelData d_;
    const Pipelines* pipes_;              // all targets', or with neumann_ the plain groups'
    const Pipelines* neumann_ = nullptr;  // the target groups with Neumann rows
    id<MTLBuffer> plain_groups_ = nil, neumann_groups_ = nil;
    std::size_t plain_count_ = 0, neumann_count_ = 0;
    std::size_t splits_ = 1, tree_splits_ = 1;
    Params params_{};
    id<MTLBuffer> panels_ = nil, tx_ = nil, ty_ = nil, tz_ = nil, q_ = nil, strips_ = nil;
    id<MTLBuffer> tlo_ = nil, lo_ = nil;
    id<MTLBuffer> s_ = nil, sw_ = nil, sigma_ = nil, points_ = nil, out_ = nil;
    std::unique_ptr<TreeCode> tree_;
    id<MTLBuffer> centre_ = nil, far_offset_ = nil, far_ = nil, near_offset_ = nil, near_ = nil;
    id<MTLBuffer> area_ = nil, moments_ = nil;
    id<MTLBuffer> basis_ = nil, leaves_ = nil, leaf_range_ = nil, left_ = nil, right_ = nil;
    id<MTLBuffer> level_ = nil;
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
