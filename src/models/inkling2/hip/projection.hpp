// Runtime attention-writer projection kernel for Inkling 2 Mini. MIT.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::models::inkling2::hip {

inline constexpr int kProjectRankMax = 4;

/// Scales of one layer's directions (unused ranks zero).
struct ProjectScales {
  float s[kProjectRankMax] = {};
  int rank = 0;
};

/// For each of `rows` rows of `y` (stride `hidden`): with `c` the row's
/// lambda (`row_lambda[row]`, or `lambda` when that is null), replaces the row
/// by `y - c * sum_k s_k (y . v_k) v_k`. The dots are all taken on the
/// incoming row, in a fixed reduction order. `dirs` holds `scales.rank` unit
/// directions of `hidden` floats. A row whose lambda is zero is not touched.
/// Launches nothing when the scalar lambda is zero and no per-row array is
/// given.
void ProjectRows(hipStream_t stream, float* y, int rows, int hidden,
                 const float* dirs, const ProjectScales& scales, float lambda,
                 const float* row_lambda);

}  // namespace gufo::models::inkling2::hip
