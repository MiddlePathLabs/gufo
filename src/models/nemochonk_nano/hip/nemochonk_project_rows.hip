// Runtime branch-output projection kernel for NemoChonk Nano. MIT.
#include "src/models/nemochonk_nano/hip/nemochonk_project_rows.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::models::nemochonk::hipk {
namespace {

constexpr unsigned kThreads = 256;

// One block per row. Each thread keeps strided partial dots for every rank,
// then a shared-memory tree reduces them in a fixed order. A zero lambda
// returns before touching the row: an unsteered row keeps its exact bits.
__global__ void __launch_bounds__(kThreads)
    ProjectRowsKernel(float* __restrict__ y, int ld, int hidden,
                      const float* __restrict__ dirs, ProjectScales scales,
                      float lambda, ProjectRowLambdas row_lambda,
                      bool per_row) {
  const int row = static_cast<int>(blockIdx.x);
  const float c = per_row ? row_lambda.v[row] : lambda;
  if (c == 0.0F)
    return;
  float* const out = y + static_cast<std::size_t>(row) * ld;
  const int rank = scales.rank;
  float partial[kProjectRankMax] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (int i = static_cast<int>(threadIdx.x); i < hidden;
       i += static_cast<int>(kThreads)) {
    const float x = out[i];
#pragma unroll
    for (int k = 0; k < kProjectRankMax; ++k)
      if (k < rank)
        partial[k] = __fmaf_rn(
            x, dirs[static_cast<std::size_t>(k) * hidden + i], partial[k]);
  }
  __shared__ float sums[kProjectRankMax][kThreads];
#pragma unroll
  for (int k = 0; k < kProjectRankMax; ++k)
    sums[k][threadIdx.x] = partial[k];
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
#pragma unroll
      for (int k = 0; k < kProjectRankMax; ++k)
        sums[k][threadIdx.x] =
            __fadd_rn(sums[k][threadIdx.x], sums[k][threadIdx.x + stride]);
    __syncthreads();
  }
  float amount[kProjectRankMax];
#pragma unroll
  for (int k = 0; k < kProjectRankMax; ++k)
    amount[k] = k < rank ? c * scales.s[k] * sums[k][0] : 0.0F;
  for (int i = static_cast<int>(threadIdx.x); i < hidden;
       i += static_cast<int>(kThreads)) {
    float v = out[i];
#pragma unroll
    for (int k = 0; k < kProjectRankMax; ++k)
      if (k < rank)
        v = __fmaf_rn(-amount[k],
                      dirs[static_cast<std::size_t>(k) * hidden + i], v);
    out[i] = v;
  }
}

}  // namespace

void ProjectRows(hipStream_t stream, float* y, int rows, int ld, int hidden,
                 const float* dirs, const ProjectScales& scales, float lambda,
                 const ProjectRowLambdas* row_lambda) {
  if (rows <= 0 || dirs == nullptr || scales.rank <= 0 ||
      (row_lambda == nullptr && lambda == 0.0F))
    return;
  if (row_lambda != nullptr && rows > kProjectRowsMax)
    return;  // the caller checks; never read past the table
  ProjectRowLambdas table{};
  if (row_lambda != nullptr)
    table = *row_lambda;
  ProjectRowsKernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      y, ld, hidden, dirs, scales, lambda, table, row_lambda != nullptr);
}

}  // namespace gufo::models::nemochonk::hipk
