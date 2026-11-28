// Inkling 2 Mini runtime projection: the direction-file loader and the row
// projection kernel against a double-precision reference.
#include "src/models/inkling2/hip/projection.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/projection.hpp"

namespace ink = gufo::models::inkling2;

namespace {

int failures = 0;
constexpr std::uint32_t kHidden = 2304;
constexpr std::uint32_t kLayers = 24;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

void Put(std::string* out, const void* data, std::size_t bytes) {
  out->append(static_cast<const char*>(data), bytes);
}
void PutU32(std::string* out, std::uint32_t v) {
  Put(out, &v, 4);
}
void PutU64(std::string* out, std::uint64_t v) {
  Put(out, &v, 8);
}
void PutString(std::string* out, const std::string& s) {
  PutU64(out, s.size());
  Put(out, s.data(), s.size());
}

struct Tensor {
  std::string name;
  std::vector<float> data;  // [cols][hidden]
  std::uint32_t cols = 1;
  std::uint32_t type = 0;  // GGML_F32
};

std::string WriteGguf(const std::vector<Tensor>& tensors,
                      const std::string& hint) {
  std::string data, infos;
  for (const auto& t : tensors) {
    data.resize((data.size() + 31) / 32 * 32, '\0');
    PutString(&infos, t.name);
    PutU32(&infos, 2);
    PutU64(&infos, t.data.size() / t.cols);
    PutU64(&infos, t.cols);
    PutU32(&infos, t.type);
    PutU64(&infos, data.size());
    Put(&data, t.data.data(), t.data.size() * sizeof(float));
  }
  std::string out;
  Put(&out, "GGUF", 4);
  PutU32(&out, 3);
  PutU64(&out, tensors.size());
  PutU64(&out, 1);
  PutString(&out, "projection.model_hint");
  PutU32(&out, 8);
  PutString(&out, hint);
  out += infos;
  out.resize((out.size() + 31) / 32 * 32, '\0');
  out += data;
  return out;
}

std::string Save(const std::string& bytes, const std::string& name) {
  const auto path = std::filesystem::temp_directory_path() /
                    ("inkling2-projection-test-" + name + ".gguf");
  std::ofstream(path, std::ios::binary) << bytes;
  return path.string();
}

/// `rank` orthonormal columns (Gram-Schmidt in double), each times `scale`.
std::vector<float> Basis(std::uint32_t rank, double scale, std::mt19937& rng) {
  std::normal_distribution<double> n(0.0, 1.0);
  std::vector<std::vector<double>> q;
  for (std::uint32_t k = 0; k < rank; ++k) {
    std::vector<double> v(kHidden);
    for (auto& x : v)
      x = n(rng);
    for (const auto& u : q) {
      double d = 0;
      for (std::uint32_t i = 0; i < kHidden; ++i)
        d += v[i] * u[i];
      for (std::uint32_t i = 0; i < kHidden; ++i)
        v[i] -= d * u[i];
    }
    double norm = 0;
    for (double x : v)
      norm += x * x;
    norm = std::sqrt(norm);
    for (auto& x : v)
      x /= norm;
    q.push_back(v);
  }
  std::vector<float> out;
  for (const auto& u : q)
    for (double x : u)
      out.push_back(static_cast<float>(x * scale));
  return out;
}

void LoaderTests(std::mt19937& rng) {
  const auto basis = Basis(2, 2.5, rng);
  std::string error, warning;
  ink::InklingProjection p;
  // A rank-2 layer and a rank-1 layer; a layer past the model; a zero tensor.
  const std::vector<Tensor> good = {
      {"projection.attn.4", basis, 2},
      {"projection.attn.7",
       std::vector<float>(basis.begin(), basis.begin() + kHidden), 1},
      {"projection.attn.40", basis, 2},
      {"projection.attn.9", std::vector<float>(kHidden, 0.0F), 1},
  };
  Check(ink::LoadInklingProjection(Save(WriteGguf(good, "inkling2"), "good"),
                                   kLayers, kHidden, &p, &error, &warning),
        "load good file: " + error);
  Check(p.steered == 2 && p.Rank(4) == 2 && p.Rank(7) == 1 && p.Rank(9) == 0,
        "ranks");
  Check(std::abs(p.scales[4 * ink::kMaxProjectionRank] - 2.5F) < 1e-5F &&
            std::abs(p.scales[4 * ink::kMaxProjectionRank + 1] - 2.5F) < 1e-5F,
        "scales are the column norms");
  double norm = 0;
  for (std::uint32_t i = 0; i < kHidden; ++i) {
    const double x = p.directions[4 * ink::kMaxProjectionRank * kHidden + i];
    norm += x * x;
  }
  Check(std::abs(norm - 1.0) < 1e-6, "directions are unit length");
  Check(warning.find("projection.attn.40") != std::string::npos &&
            warning.find("projection.attn.9") != std::string::npos,
        "out-of-range and zero tensors warn: " + warning);

  // Restricting the range drops rank outside it and changes the fingerprint.
  const auto all = ink::InklingProjectionFingerprint(p);
  Check(ink::SelectInklingProjectionLayers("5-23", &p, &error) &&
            p.Rank(4) == 0 && p.Rank(7) == 1,
        "layer range 5-23");
  Check(ink::InklingProjectionFingerprint(p) != all,
        "fingerprint covers the range");
  for (const char* bad : {"23-5", "0-24", "4", "a-b", "-3"})
    Check(!ink::SelectInklingProjectionLayers(bad, &p, &error),
          std::string("rejects layer spec ") + bad);

  // Hard failures.
  auto fails = [&](const std::vector<Tensor>& t, const char* name) {
    ink::InklingProjection q;
    std::string e;
    Check(!ink::LoadInklingProjection(Save(WriteGguf(t, "inkling2"), name),
                                      kLayers, kHidden, &q, &e),
          std::string("refuses ") + name);
  };
  std::vector<float> nan = basis;
  nan[17] = std::numeric_limits<float>::quiet_NaN();
  fails({{"projection.attn.4", nan, 2}}, "non-finite");
  fails({{"projection.attn.4", std::vector<float>(kHidden * 5, 1.0F), 5}},
        "rank-5");
  fails({{"projection.attn.4", std::vector<float>(kHidden + 1, 1.0F), 1}},
        "wrong-width");
  fails({{"projection.attn.4", basis, 2, 1}}, "f16-type");
  fails({{"projection.mixer.4", basis, 2}}, "no-usable-tensor");

  // Non-orthogonal columns and another model's hint load, with warnings.
  std::vector<float> skew = basis;
  for (std::uint32_t i = 0; i < kHidden; ++i)
    skew[kHidden + i] += 0.5F * basis[i];
  warning.clear();
  ink::InklingProjection s;
  Check(ink::LoadInklingProjection(
            Save(WriteGguf({{"projection.attn.4", skew, 2}}, "qwen35"), "skew"),
            kLayers, kHidden, &s, &error, &warning),
        "skewed file loads");
  Check(warning.find("not orthogonal") != std::string::npos &&
            warning.find("model_hint") != std::string::npos,
        "skew and hint warn: " + warning);
}

void KernelTests(std::mt19937& rng) {
  constexpr int kRows = 6;
  std::normal_distribution<float> n(0.0F, 1.0F);
  for (const std::uint32_t rank : {1U, 2U, 4U}) {
    const auto cols = Basis(rank, 1.0, rng);
    ink::hip::ProjectScales sc{};
    sc.rank = static_cast<int>(rank);
    for (std::uint32_t k = 0; k < rank; ++k)
      sc.s[k] = 2.5F + static_cast<float>(k);
    std::vector<float> y(static_cast<std::size_t>(kRows) * kHidden);
    for (auto& x : y)
      x = n(rng) * 3.0F;
    // Row 3 carries a NaN: its lambda is zero, so its bits must survive.
    y[3 * kHidden + 5] = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> lambdas = {1.0F, 0.0F, 0.5F, 0.0F, 1.0F, -1.0F};

    float *dy = nullptr, *dd = nullptr, *dl = nullptr;
    (void)hipMalloc(reinterpret_cast<void**>(&dy), y.size() * 4);
    (void)hipMalloc(reinterpret_cast<void**>(&dd), cols.size() * 4);
    (void)hipMalloc(reinterpret_cast<void**>(&dl), lambdas.size() * 4);
    (void)hipMemcpy(dd, cols.data(), cols.size() * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(dl, lambdas.data(), lambdas.size() * 4,
                    hipMemcpyHostToDevice);

    for (const bool per_row : {true, false}) {
      (void)hipMemcpy(dy, y.data(), y.size() * 4, hipMemcpyHostToDevice);
      ink::hip::ProjectRows(nullptr, dy, kRows, kHidden, dd, sc,
                            per_row ? 0.0F : 0.75F, per_row ? dl : nullptr);
      std::vector<float> got(y.size());
      Check(hipDeviceSynchronize() == hipSuccess, "kernel ran");
      (void)hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost);
      double worst = 0;
      for (int r = 0; r < kRows; ++r) {
        const float lambda = per_row ? lambdas[r] : 0.75F;
        const float* in = y.data() + static_cast<std::size_t>(r) * kHidden;
        const float* out = got.data() + static_cast<std::size_t>(r) * kHidden;
        if (lambda == 0.0F) {
          Check(std::memcmp(in, out, kHidden * 4) == 0,
                "zero-lambda row keeps its bits (rank " + std::to_string(rank) +
                    ")");
          continue;
        }
        if (r == 3)
          continue;  // NaN row under a scalar lambda: undefined, skip
        std::vector<double> ref(in, in + kHidden);
        for (std::uint32_t k = 0; k < rank; ++k) {
          const float* v = cols.data() + static_cast<std::size_t>(k) * kHidden;
          double d = 0;
          for (std::uint32_t i = 0; i < kHidden; ++i)
            d += static_cast<double>(in[i]) * v[i];
          for (std::uint32_t i = 0; i < kHidden; ++i)
            ref[i] -= static_cast<double>(lambda) * sc.s[k] * d * v[i];
        }
        double err = 0, mag = 0;
        for (std::uint32_t i = 0; i < kHidden; ++i) {
          err = std::max(err, std::abs(out[i] - ref[i]));
          mag = std::max(mag, std::abs(ref[i]));
        }
        worst = std::max(worst, err / mag);
      }
      std::printf("rank %u %s: max relative error %.3g\n", rank,
                  per_row ? "per-row lambdas" : "scalar lambda", worst);
      Check(worst < 2e-6, "kernel matches the double reference");
    }
    // Scalar lambda zero and rank zero launch nothing.
    (void)hipMemcpy(dy, y.data(), y.size() * 4, hipMemcpyHostToDevice);
    ink::hip::ProjectRows(nullptr, dy, kRows, kHidden, dd, sc, 0.0F, nullptr);
    ink::hip::ProjectScales none{};
    ink::hip::ProjectRows(nullptr, dy, kRows, kHidden, dd, none, 1.0F, nullptr);
    std::vector<float> same(y.size());
    (void)hipMemcpy(same.data(), dy, same.size() * 4, hipMemcpyDeviceToHost);
    Check(std::memcmp(same.data(), y.data(), y.size() * 4) == 0,
          "lambda 0 / rank 0 leave rows untouched");
    (void)hipFree(dy);
    (void)hipFree(dd);
    (void)hipFree(dl);
  }
}

}  // namespace

int main() {
  std::mt19937 rng(20261128);
  LoaderTests(rng);
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no GPU: kernel checks skipped\n");
  } else {
    KernelTests(rng);
  }
  std::printf(failures ? "%d failure(s)\n" : "all projection checks passed\n",
              failures);
  return failures ? 1 : 0;
}
