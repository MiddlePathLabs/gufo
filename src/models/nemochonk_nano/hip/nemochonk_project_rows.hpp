// Runtime branch-output projection kernel for NemoChonk Nano. MIT.
#pragma once

#include <hip/hip_runtime.h>

namespace gufo::models::nemochonk::hipk {

inline constexpr int kProjectRankMax = 4;
/// Rows a per-row lambda table covers (Engine::kMaxBatchRows).
inline constexpr int kProjectRowsMax = 16;

/// Scales of one branch's directions (unused ranks zero).
struct ProjectScales {
  float s[kProjectRankMax] = {};
  int rank = 0;
};

/// Per-row strengths of a batched pass, passed by value (no device copy).
struct ProjectRowLambdas {
  float v[kProjectRowsMax] = {};
};

/// For each of `rows` rows of `y` (stride `ld`, `hidden` columns): with `c`
/// the row's lambda (`row_lambda->v[row]`, or `lambda` when that is null),
/// replaces the row by `y - c * sum_k s_k (y . v_k) v_k`. The dots are all
/// taken on the incoming row, in a fixed reduction order, so a row's result
/// does not depend on the rows sharing its launch. `dirs` holds `scales.rank`
/// unit directions of `hidden` floats. A row whose lambda is zero is not
/// touched. Launches nothing when the scalar lambda is zero and no per-row
/// table is given.
void ProjectRows(hipStream_t stream, float* y, int rows, int ld, int hidden,
                 const float* dirs, const ProjectScales& scales, float lambda,
                 const ProjectRowLambdas* row_lambda);

}  // namespace gufo::models::nemochonk::hipk
