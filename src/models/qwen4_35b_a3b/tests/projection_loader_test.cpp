#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/projection.hpp"

namespace q4 = gufo::models::qwen4exp;

namespace {

int failures = 0;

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
  // GGUF strings carry a uint64 length prefix.
  PutU64(out, s.size());
  Put(out, s.data(), s.size());
}

struct TensorSpec {
  std::string name;
  std::vector<float> data;
  std::uint32_t ggml_type = 0;  // GGML_F32
  /// Nonzero writes a 2-D [rows][size / rows] tensor (ne1 = rows).
  std::uint64_t rows = 0;
};

// A minimal single-file GGUF v3 writer covering exactly what GgufReader
// parses for this test: 1-D tensors at the default 32-byte alignment and an
// optional projection.model_hint string.
std::string WriteGguf(const std::vector<TensorSpec>& tensors,
                      const std::string& model_hint = {}) {
  std::string data;
  std::string infos;
  for (const auto& t : tensors) {
    if (!data.empty()) {
      data.resize((data.size() + 31) / 32 * 32, '\0');
    }
    const std::uint64_t offset = data.size();
    PutString(&infos, t.name);
    if (t.rows != 0) {
      PutU32(&infos, 2);  // n_dims
      PutU64(&infos, t.data.size() / t.rows);
      PutU64(&infos, t.rows);
    } else {
      PutU32(&infos, 1);  // n_dims
      PutU64(&infos, t.data.size());
    }
    PutU32(&infos, t.ggml_type);
    PutU64(&infos, offset);
    Put(&data, t.data.data(), t.data.size() * sizeof(float));
  }
  std::string out;
  Put(&out, "GGUF", 4);
  PutU32(&out, 3);
  PutU64(&out, tensors.size());
  PutU64(&out, model_hint.empty() ? 0 : 1);
  if (!model_hint.empty()) {
    PutString(&out, "projection.model_hint");
    PutU32(&out, 8);  // string
    PutString(&out, model_hint);
  }
  out += infos;
  out.resize((out.size() + 31) / 32 * 32, '\0');
  out += data;
  return out;
}

// One directory per run, so concurrent build trees never share fixtures.
const std::filesystem::path& TempDir() {
  static const std::filesystem::path dir = [] {
    auto path =
        std::filesystem::temp_directory_path() /
        ("gufo_projection_test_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(path);
    return path;
  }();
  return dir;
}

std::filesystem::path TempFile(const std::string& blob, const char* tag) {
  const auto path = TempDir() / (std::string(tag) + ".gguf");
  std::ofstream file(path, std::ios::binary);
  file.write(blob.data(), static_cast<std::streamsize>(blob.size()));
  return path;
}

// Writer projection files: rank-2 bases with explicit strengths, format
// detection, range selection and a fingerprint distinct per content.
void TestWriter() {
  constexpr std::uint32_t kHidden = 64;
  constexpr std::uint32_t kLayers = 8;
  std::vector<float> basis(2 * kHidden, 0.0F);
  basis[3] = 1.0F;            // column 0 = e3
  basis[kHidden + 7] = 1.0F;  // column 1 = e7
  std::vector<float> rank1(kHidden, 0.0F);
  rank1[5] = 1.0F;
  const std::vector<TensorSpec> tensors = {
      {"projection.mixer.2", basis, 0, 2},
      {"projection.mixer.2.scale", {1.5F}, 0},
      {"projection.ffn.2", basis, 0, 2},
      {"projection.ffn.2.scale", {1.5F}, 0},
      {"projection.ffn.0", rank1, 0, 1},
      {"projection.ffn.0.scale", {0.5F}, 0},
      {"projection.mixer.5", basis, 0, 2},
      {"projection.mixer.5.scale", {0.0F}, 0},  // zero strength: unsteered
  };
  const auto path = TempFile(WriteGguf(tensors), "writer");
  q4::ProjectionVector v;
  std::string error;
  std::string warning;
  Check(q4::LoadWriterProjection(path.string(), kLayers, kHidden, "qwen4exp", &v,
                           &error, &warning),
        "writer projection loads (" + error + ")");
  Check(warning.empty(), "orthonormal writer loads silently (" + warning + ")");
  Check(v.first_layer == 0 && v.last_layer == kLayers - 1,
        "writer range covers layer 0");
  Check(v.WriterScale(2, q4::WriterSite::kMixer) == 1.5F &&
            v.WriterScale(2, q4::WriterSite::kFfn) == 1.5F &&
            v.WriterScale(0, q4::WriterSite::kFfn) == 0.5F &&
            v.WriterScale(0, q4::WriterSite::kMixer) == 0.0F &&
            v.WriterScale(5, q4::WriterSite::kMixer) == 0.0F,
        "writer strengths per site");
  const float* b =
      v.writer_basis.data() + v.WriterOffset(2, q4::WriterSite::kFfn);
  Check(b[3] == 1.0F && b[kHidden + 7] == 1.0F, "rank-2 basis rows");
  const float* r1 =
      v.writer_basis.data() + v.WriterOffset(0, q4::WriterSite::kFfn);
  bool zero_tail = true;
  for (std::uint32_t i = 0; i < kHidden; ++i) {
    zero_tail = zero_tail && r1[kHidden + i] == 0.0F;
  }
  Check(r1[5] == 1.0F && zero_tail, "rank-1 basis pads a zero second row");
  Check(q4::SelectProjectionLayers("0-2", &v, &error) && v.first_layer == 0 &&
            v.last_layer == 2 && v.WriterScale(5, q4::WriterSite::kFfn) == 0.0F,
        "writer range selection from layer 0");
  const auto hinted = TempFile(WriteGguf(tensors, "other-model"), "writer_hint");
  q4::ProjectionVector other;
  warning.clear();
  Check(q4::LoadWriterProjection(hinted.string(), kLayers, kHidden, "qwen4exp",
                                 &other, &error, &warning) &&
            warning.find("other-model") != std::string::npos,
        "a mismatched model hint warns");
  const auto fp_a = q4::ProjectionFingerprint(v);
  Check(q4::SelectProjectionLayers("1-2", &v, &error) &&
            v.WriterScale(0, q4::WriterSite::kFfn) == 0.0F &&
            q4::ProjectionFingerprint(v) != fp_a,
        "writer range changes the fingerprint");

  // A skewed basis warns; a lone basis without .scale fails.
  std::vector<float> skew = basis;
  skew[kHidden + 3] = 0.5F;
  warning.clear();
  const auto skewed = TempFile(
      WriteGguf({{"projection.mixer.1", skew, 0, 2},
                 {"projection.mixer.1.scale", {1.0F}, 0}}),
      "writer_skew");
  Check(q4::LoadWriterProjection(skewed.string(), kLayers, kHidden, "qwen4exp", &v,
                           &error, &warning) &&
            warning.find("non-orthonormal") != std::string::npos,
        "non-orthonormal basis warns");
  const auto lone = TempFile(WriteGguf({{"projection.mixer.1", basis, 0, 2}}),
                             "writer_lone");
  error.clear();
  Check(!q4::LoadWriterProjection(lone.string(), kLayers, kHidden, "qwen4exp", &v,
                            &error) &&
            error.find(".scale") != std::string::npos,
        "basis without strength rejected");
  std::vector<float> rank3(3 * kHidden, 0.0F);
  const auto wide = TempFile(
      WriteGguf({{"projection.ffn.1", rank3, 0, 3},
                 {"projection.ffn.1.scale", {1.0F}, 0}}),
      "writer_rank3");
  Check(!q4::LoadWriterProjection(wide.string(), kLayers, kHidden, "qwen4exp", &v,
                            &error),
        "rank 3 rejected");
  std::vector<float> nan_basis = basis;
  nan_basis[9] = std::numeric_limits<float>::quiet_NaN();
  const auto bad = TempFile(
      WriteGguf({{"projection.ffn.1", nan_basis, 0, 2},
                 {"projection.ffn.1.scale", {1.0F}, 0}}),
      "writer_nan");
  Check(!q4::LoadWriterProjection(bad.string(), kLayers, kHidden, "qwen4exp", &v,
                            &error),
        "non-finite basis rejected");
  for (const char* spec : {"3-2", "1-8", "2-5x", "-1-5", "4", "a-b", "2-",
                           "-3", " 2-5"}) {
    error.clear();
    Check(!q4::SelectProjectionLayers(spec, &v, &error) && !error.empty(),
          std::string("range '") + spec + "' rejected");
  }
  q4::ProjectionVector unloaded;
  Check(!q4::SelectProjectionLayers("", &unloaded, &error),
        "selection needs a loaded projection");
  error.clear();
  Check(!q4::LoadWriterProjection("/nonexistent/projection.gguf", kLayers,
                                  kHidden, "qwen4exp", &v, &error) &&
            error.find("cannot open") != std::string::npos,
        "missing file names the path");
  // A control vector is upstream steering's format, not a writer projection.
  std::vector<float> dir(kHidden, 0.0F);
  dir[0] = 1.0F;
  const auto cv = TempFile(WriteGguf({{"direction.3", dir, 0}}), "writer_cv");
  error.clear();
  Check(!q4::LoadWriterProjection(cv.string(), kLayers, kHidden, "qwen4exp", &v,
                                  &error) &&
            error.find("--steering-ablation") != std::string::npos,
        "a control vector is refused with a pointer to steering (" + error +
            ")");
  for (const auto& p : {path, hinted, skewed, lone, wide, bad, cv}) {
    std::filesystem::remove(p);
  }
}

}  // namespace

int main() {
  TestWriter();
  std::filesystem::remove_all(TempDir());
  if (failures != 0) {
    std::printf("%d projection loader check(s) failed\n", failures);
    return 1;
  }
  std::printf("projection loader checks passed\n");
  return 0;
}
