// The host parts of the fast backends' shape derivatives (Backend::shape), which the CPU and GPU
// backends share: the terms their kernels leave out, and the results in the geometry's order.
#pragma once

#include <cstddef>
#include <vector>

#include "backends/panel_data.hpp"
#include "core/backend.hpp"

namespace potflow::detail {

// Sorted panel s's vertex k, to about 48 bits.
[[nodiscard]] Vec3d panel_vertex(const PanelData& d, std::size_t s, int k);

// grad (3 per sorted panel, d/dv_k) gains each target's terms the kernels leave out: the target
// moving with its panel (its centroid: a third of gt, 3 per target, to each vertex), a Neumann
// row's scale q (row_scale) moving with it (its cotangent gq, 3 per target, null without Neumann
// rows, plus seeds.q), and its own panel's terms, its source at its centroid (at a Neumann row
// its limit, 2 pi q.n, and trailing edges' potentials' as well; none without seeds.lambda) and at
// thin sheets its doublet's velocity there weighted by seeds.g.
void add_target_terms(const PanelData& d, const AdjointSeeds& seeds, const double* gt,
                      const double* gq, std::vector<Vec3d>& grad);

// out gains grad (3 per sorted panel) and gs (6 per sorted strip: d/da, d/db) in the geometry's
// order, and if seeds.direction the wake direction's derivative from `moment`, the strips' terms'
// derivatives' moments: e x moment.
void store_shape(const PanelData& d, const AdjointSeeds& seeds, const std::vector<Vec3d>& grad,
                 const double* gs, const Vec3d& moment, ShapeGradient& out);

}  // namespace potflow::detail
