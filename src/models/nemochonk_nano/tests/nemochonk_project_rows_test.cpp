// GPU test of the NemoChonk branch-output projection kernel (ProjectRows):
// against a float64 reference, with padded rows, a scalar and a per-row
// lambda, and unsteered rows that must keep their exact bits. Also checks
// that a row's result does not depend on the rows sharing its launch.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_project_rows.hpp"

namespace {

namespace hipk = gufo::models::nemochonk::hipk;
constexpr int kHidden = 3072;
constexpr int kLd = 3072 + 64;
constexpr int kRows = 16;
constexpr int kRank = 3;

bool Ok(hipError_t e, const char* what) {
  if (e == hipSuccess)
    return true;
  std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
  return false;
}

}  // namespace

int main() {
  std::mt19937 rng(7);
  std::normal_distribution<double> normal;
  // Orthonormal directions by Gram-Schmidt in float64.
  std::vector<double> q(static_cast<std::size_t>(kRank) * kHidden);
  for (int k = 0; k < kRank; ++k) {
    double* v = q.data() + static_cast<std::size_t>(k) * kHidden;
    for (int i = 0; i < kHidden; ++i)
      v[i] = normal(rng);
    for (int j = 0; j < k; ++j) {
      const double* u = q.data() + static_cast<std::size_t>(j) * kHidden;
      double d = 0;
      for (int i = 0; i < kHidden; ++i)
        d += v[i] * u[i];
      for (int i = 0; i < kHidden; ++i)
        v[i] -= d * u[i];
    }
    double n = 0;
    for (int i = 0; i < kHidden; ++i)
      n += v[i] * v[i];
    n = std::sqrt(n);
    for (int i = 0; i < kHidden; ++i)
      v[i] /= n;
  }
  std::vector<float> dirs(q.begin(), q.end());
  hipk::ProjectScales scales{};
  scales.rank = kRank;
  scales.s[0] = 1.15F;
  scales.s[1] = 1.15F;
  scales.s[2] = 0.5F;
  // Rows: random, with a large component along the directions; the pad
  // columns hold a sentinel that must survive.
  std::vector<float> y(static_cast<std::size_t>(kRows) * kLd, 12345.0F);
  for (int r = 0; r < kRows; ++r)
    for (int i = 0; i < kHidden; ++i) {
      double v = normal(rng);
      for (int k = 0; k < kRank; ++k)
        v += 3.0 * (k + 1) * q[static_cast<std::size_t>(k) * kHidden + i];
      y[static_cast<std::size_t>(r) * kLd + i] = static_cast<float>(v);
    }
  hipk::ProjectRowLambdas table{};
  for (int r = 0; r < kRows; ++r)
    table.v[r] = r % 3 == 0 ? 0.0F : (r % 3 == 1 ? 1.0F : 0.5F);

  float *d_y = nullptr, *d_dirs = nullptr;
  if (!Ok(hipMalloc(&d_y, y.size() * 4), "malloc") ||
      !Ok(hipMalloc(&d_dirs, dirs.size() * 4), "malloc") ||
      !Ok(hipMemcpy(d_dirs, dirs.data(), dirs.size() * 4,
                    hipMemcpyHostToDevice),
          "copy"))
    return 1;
  const auto run = [&](int rows, float lambda,
                       const hipk::ProjectRowLambdas* t,
                       std::vector<float>* out) {
    (void)hipMemcpy(d_y, y.data(), y.size() * 4, hipMemcpyHostToDevice);
    hipk::ProjectRows(nullptr, d_y, rows, kLd, kHidden, d_dirs, scales, lambda,
                      t);
    (void)hipDeviceSynchronize();
    out->resize(y.size());
    return Ok(hipMemcpy(out->data(), d_y, y.size() * 4, hipMemcpyDeviceToHost),
              "copy back");
  };
  std::vector<float> per_row, scalar, single, zero;
  if (!run(kRows, 0.0F, &table, &per_row) ||
      !run(kRows, 1.0F, nullptr, &scalar) ||
      !run(1, 1.0F, nullptr, &single) || !run(kRows, 0.0F, nullptr, &zero))
    return 1;

  bool ok = true;
  double worst = 0;
  const auto dir = [&](int k, int i) {
    return static_cast<double>(dirs[static_cast<std::size_t>(k) * kHidden + i]);
  };
  for (int r = 0; r < kRows; ++r) {
    const float c = table.v[r];
    const float* in = y.data() + static_cast<std::size_t>(r) * kLd;
    const float* got = per_row.data() + static_cast<std::size_t>(r) * kLd;
    if (c == 0.0F) {
      ok &= std::memcmp(in, got, kLd * 4) == 0;
      continue;
    }
    double dot[kRank] = {};
    for (int k = 0; k < kRank; ++k)
      for (int i = 0; i < kHidden; ++i)
        dot[k] += static_cast<double>(in[i]) * dir(k, i);
    double norm = 0, err = 0;
    for (int i = 0; i < kHidden; ++i) {
      double ref = in[i];
      for (int k = 0; k < kRank; ++k)
        ref -= c * scales.s[k] * dot[k] * dir(k, i);
      norm = std::max(norm, std::abs(ref));
      err = std::max(err, std::abs(ref - got[i]));
    }
    worst = std::max(worst, err / norm);
    for (int i = kHidden; i < kLd; ++i)
      ok &= got[i] == 12345.0F;
  }
  ok &= worst < 1e-5;
  // Row 1 (lambda 1) of the per-row launch == row 1 of the scalar launch;
  // row 0 alone == row 0 of the scalar launch of every row.
  ok &= std::memcmp(per_row.data() + kLd, scalar.data() + kLd, kLd * 4) == 0;
  ok &= std::memcmp(single.data(), scalar.data(), kLd * 4) == 0;
  // A zero scalar lambda launches nothing.
  ok &= std::memcmp(zero.data(), y.data(), y.size() * 4) == 0;
  std::printf("project_rows: max relative error %.2e, %s\n", worst,
              ok ? "pass" : "FAIL");
  (void)hipFree(d_y);
  (void)hipFree(d_dirs);
  return ok ? 0 : 1;
}
