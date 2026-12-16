// Writer projection kernels: WriterProject against a double reference with
// per-token enables, and the fused MoE combine's writer correction against
// the projected block output it stands for.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace q = gufo::models::qwen4exp::rocm;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
  std::printf("%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

std::uint32_t state = 0x2545F491U;
float Uniform(float scale) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return scale * (static_cast<float>(state & 0xFFFFU) / 32768.0F - 1.0F);
}

template<class T>
struct Device {
  T* p = nullptr;
  explicit Device(std::size_t n) {
    CheckHip(hipMalloc(&p, n * sizeof(T)), "alloc");
  }
  explicit Device(const std::vector<T>& v) : Device(v.size()) {
    CheckHip(
        hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
        "upload");
  }
  ~Device() { (void)hipFree(p); }
  std::vector<T> Read(std::size_t n) const {
    std::vector<T> v(n);
    CheckHip(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost),
             "download");
    return v;
  }
};

// An orthonormal rank-2 basis [2][hidden] (Gram-Schmidt in double).
std::vector<float> Basis(std::uint32_t hidden) {
  std::vector<double> a(hidden), b(hidden);
  for (auto& x : a) x = Uniform(1.0F);
  for (auto& x : b) x = Uniform(1.0F);
  double na = 0;
  for (double x : a) na += x * x;
  na = std::sqrt(na);
  for (auto& x : a) x /= na;
  double ab = 0;
  for (std::uint32_t i = 0; i < hidden; ++i) ab += a[i] * b[i];
  for (std::uint32_t i = 0; i < hidden; ++i) b[i] -= ab * a[i];
  double nb = 0;
  for (double x : b) nb += x * x;
  nb = std::sqrt(nb);
  std::vector<float> out(2 * hidden);
  for (std::uint32_t i = 0; i < hidden; ++i) {
    out[i] = static_cast<float>(a[i]);
    out[hidden + i] = static_cast<float>(b[i] / nb);
  }
  return out;
}

// y - s * B (B^T y) in double.
std::vector<double> Project(const float* y, const std::vector<float>& basis,
                            std::uint32_t hidden, float s) {
  double k[2] = {0, 0};
  for (int r = 0; r < 2; ++r)
    for (std::uint32_t i = 0; i < hidden; ++i)
      k[r] += static_cast<double>(y[i]) * basis[r * hidden + i];
  std::vector<double> out(hidden);
  for (std::uint32_t i = 0; i < hidden; ++i)
    out[i] = y[i] - s * (k[0] * basis[i] + k[1] * basis[hidden + i]);
  return out;
}

void TestWriterProject() {
  constexpr std::uint32_t kHidden = 2048, kRows = 5;
  constexpr float kScale = 1.5F;
  const auto basis = Basis(kHidden);
  std::vector<float> x(kRows * kHidden);
  for (auto& v : x) v = Uniform(2.0F);
  // Row 1 lies inside span(B): s = 1 removes it, s = 1.5 reflects half.
  for (std::uint32_t i = 0; i < kHidden; ++i)
    x[kHidden + i] = 0.7F * basis[i] - 0.3F * basis[kHidden + i];
  const std::vector<std::uint32_t> enables = {1, 1, 0, 1, 0};
  Device<float> d_basis(basis), d_x(x);
  Device<std::uint32_t> d_rows(enables);
  q::WriterProjectionArgs args;
  args.basis = d_basis.p;
  args.enable_rows = d_rows.p;
  args.scale = kScale;
  q::WriterProject(d_x.p, kRows, kHidden, args, nullptr);
  const auto got = d_x.Read(x.size());
  double worst = 0;
  bool untouched = true;
  for (std::uint32_t t = 0; t < kRows; ++t) {
    const float* row = x.data() + t * kHidden;
    if (enables[t] == 0) {
      untouched = untouched &&
                  std::memcmp(row, got.data() + t * kHidden,
                              kHidden * sizeof(float)) == 0;
      continue;
    }
    const auto ref = Project(row, basis, kHidden, kScale);
    for (std::uint32_t i = 0; i < kHidden; ++i)
      worst = std::max(worst, std::abs(ref[i] - got[t * kHidden + i]));
  }
  Check(worst < 2e-5, "WriterProject matches y - s B B^T y (max err " +
                          std::to_string(worst) + ")");
  Check(untouched, "WriterProject leaves disabled rows bitwise");
  // In-span row after s = 1.5: -0.5 times itself.
  double span = 0;
  for (std::uint32_t i = 0; i < kHidden; ++i)
    span = std::max(span, std::abs(got[kHidden + i] + 0.5 * x[kHidden + i]));
  Check(span < 1e-6, "an in-span row reflects to -0.5x at s = 1.5");

  // Scalar enable word.
  Device<float> d_y(x);
  Device<std::uint32_t> d_off(std::vector<std::uint32_t>{0});
  q::WriterProjectionArgs off = args;
  off.enable_rows = nullptr;
  off.enable = d_off.p;
  q::WriterProject(d_y.p, kRows, kHidden, off, nullptr);
  const auto same = d_y.Read(x.size());
  Check(std::memcmp(same.data(), x.data(), x.size() * sizeof(float)) == 0,
        "a zero enable word launches a no-op");
}

void TestMoeCorrection() {
  constexpr std::uint32_t kHidden = 2048, kStreams = 4, kUsed = 8, kTokens = 3;
  constexpr float kScale = 1.5F;
  const auto basis = Basis(kHidden);
  std::vector<__half> experts(kTokens * kUsed * kHidden);
  std::vector<float> expert_f(experts.size());
  for (std::size_t i = 0; i < experts.size(); ++i) {
    experts[i] = __float2half(Uniform(1.0F));
    expert_f[i] = __half2float(experts[i]);
  }
  std::vector<float> weights(kTokens * kUsed), shared(kTokens * kHidden),
      gate(kTokens), inject(kTokens * kStreams),
      res(kTokens * kStreams * kHidden);
  for (auto& v : weights) v = std::abs(Uniform(0.3F));
  for (auto& v : shared) v = Uniform(1.0F);
  for (auto& v : gate) v = Uniform(2.0F);
  for (auto& v : inject) v = Uniform(2.0F);
  for (auto& v : res) v = Uniform(4.0F);
  const std::vector<std::uint32_t> enables = {1, 0, 1};
  Device<__half> d_experts(experts);
  Device<float> d_weights(weights), d_shared(shared), d_gate(gate),
      d_inject(inject), d_basis(basis);
  Device<std::uint32_t> d_rows(enables);
  q::WriterProjectionArgs writer;
  writer.basis = d_basis.p;
  writer.enable_rows = d_rows.p;
  writer.scale = kScale;
  const auto run = [&](const q::WriterProjectionArgs& w,
                       const __half* expert_rows, std::size_t stride) {
    Device<float> d_res(res);
    if (!q::HcCombineMoeF16(d_res.p, expert_rows, d_weights.p, d_shared.p,
                            d_gate.p, 1, kUsed, d_inject.p, 1, nullptr,
                            nullptr, nullptr, kTokens, kHidden, kStreams,
                            1e-6F, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, false, {}, 0, stride, {}, w))
      throw std::runtime_error("HcCombineMoeF16 rejected");
    return d_res.Read(res.size());
  };
  const auto plain = run({}, d_experts.p, 0);
  const auto steered = run(writer, d_experts.p, 0);
  // Prompt passes pad their expert rows; the padding is never read.
  constexpr std::size_t kStride = kHidden + 128;
  std::vector<__half> padded(kTokens * kUsed * kStride, __float2half(100.0F));
  for (std::size_t e = 0; e < std::size_t{kTokens} * kUsed; ++e)
    std::copy_n(experts.data() + e * kHidden, kHidden,
                padded.data() + e * kStride);
  Device<__half> d_padded(padded);
  const auto strided = run(writer, d_padded.p, kStride);
  Check(std::memcmp(strided.data(), steered.data(),
                    steered.size() * sizeof(float)) == 0,
        "padded expert rows project bit-identically");
  double worst = 0;
  bool untouched = true;
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    const std::size_t row = static_cast<std::size_t>(t) * kStreams * kHidden;
    if (enables[t] == 0) {
      untouched =
          untouched && std::memcmp(plain.data() + row, steered.data() + row,
                                   kStreams * kHidden * sizeof(float)) == 0;
      continue;
    }
    std::vector<float> y(kHidden);
    const float g = 1.0F / (1.0F + std::exp(-gate[t]));
    for (std::uint32_t i = 0; i < kHidden; ++i) {
      double acc = 0;
      for (std::uint32_t k = 0; k < kUsed; ++k)
        acc += static_cast<double>(weights[t * kUsed + k]) *
               expert_f[(std::size_t{t} * kUsed + k) * kHidden + i];
      y[i] = static_cast<float>(acc + g * shared[t * kHidden + i]);
    }
    const auto py = Project(y.data(), basis, kHidden, kScale);
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      const double w =
          2.0 / (1.0 + std::exp(-inject[t * kStreams + s] / kStreams));
      for (std::uint32_t i = 0; i < kHidden; ++i) {
        const std::size_t e = row + s * kHidden + i;
        worst = std::max(worst, std::abs(res[e] + w * py[i] - steered[e]));
      }
    }
  }
  Check(worst < 1e-4, "fused MoE combine adds w_s * P(y) (max err " +
                          std::to_string(worst) + ")");
  Check(untouched, "fused MoE combine leaves disabled tokens bitwise");
}

}  // namespace

int main() {
  try {
    TestWriterProject();
    TestMoeCorrection();
  } catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
  }
  if (failures != 0) {
    std::printf("%d writer projection check(s) failed\n", failures);
    return 1;
  }
  std::printf("writer projection checks passed\n");
  return 0;
}
