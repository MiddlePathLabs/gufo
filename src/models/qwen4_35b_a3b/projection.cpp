#include "src/models/qwen4_35b_a3b/projection.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <span>
#include <string>
#include <system_error>

#include "gufo/ext/gguf_reader.hpp"
#include "gufo/ext/sha256.hpp"

namespace gufo::models::qwen4_35b_a3b {
namespace {

constexpr std::string_view kDirectionPrefix = "direction.";
constexpr std::string_view kWriterPrefix = "projection.";
constexpr std::string_view kWriterSiteNames[kWriterSites] = {"mixer", "ffn"};
// A basis this far from orthonormal is not the projector of its span.
constexpr double kOrthonormalTolerance = 1e-3;
// Norms this close to one are unit directions written in F32.
constexpr double kUnitNormTolerance = 1e-3;

bool Fail(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
  return false;
}

void Warn(std::string* warning, const std::string& message) {
  if (warning == nullptr) {
    return;
  }
  if (!warning->empty()) {
    *warning += "; ";
  }
  *warning += message;
}

bool ParseUint(std::string_view text, std::uint32_t* value) {
  const auto* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(text.data(), end, *value);
  return !text.empty() && ec == std::errc{} && ptr == end;
}

template<class T>
void HashValues(crypto::Sha256Hasher& hasher, std::span<const T> values) {
  hasher.Update({reinterpret_cast<const std::uint8_t*>(values.data()),
                 values.size_bytes()});
}

}  // namespace

bool LoadControlVector(const std::string& path, std::uint32_t num_layers,
                       std::uint32_t hidden, std::string_view expected_hint,
                       ProjectionVector* out, std::string* error_msg,
                       std::string* warning) {
  if (out == nullptr) {
    return Fail(error_msg, "projection output is null");
  }
  std::string open_error;
  auto reader = core::GgufReader::OpenFile(path, &open_error);
  if (reader == nullptr) {
    return Fail(error_msg,
                "cannot open projection vector " + path + ": " + open_error);
  }
  // Warn only when the file names a different source model; a file without
  // the key loads silently.
  if (const auto hint = reader->GetMetadataString("controlvector.model_hint");
      hint.has_value() && *hint != expected_hint) {
    Warn(warning, "projection vector " + path + " declares model_hint '" +
                      std::string(*hint) + "' but this model is '" +
                      std::string(expected_hint) + "'");
  }
  for (const auto& tensor : reader->GetTensors()) {
    if (!tensor.name.starts_with(kDirectionPrefix)) {
      continue;
    }
    std::uint32_t il = 0;
    if (!ParseUint(tensor.name.substr(kDirectionPrefix.size()), &il) ||
        il == 0 || il >= num_layers) {
      Warn(warning, "ignoring " + std::string(tensor.name) +
                        ": this model steers direction.1..direction." +
                        std::to_string(num_layers > 0 ? num_layers - 1 : 0));
    }
  }
  out->directions.assign(static_cast<std::size_t>(num_layers) * hidden, 0.0F);
  out->scales.assign(num_layers, 0.0F);
  std::uint32_t found = 0;
  std::string non_unit;
  for (std::uint32_t il = 1; il < num_layers; ++il) {
    const std::string name = std::string(kDirectionPrefix) + std::to_string(il);
    const core::GgufTensorInfo* info = reader->FindTensor(name);
    if (info == nullptr) {
      continue;
    }
    if (info->type != core::GgmlType::kF32 || info->ElementCount() != hidden) {
      return Fail(error_msg, name + " must be F32 with " +
                                 std::to_string(hidden) + " elements");
    }
    // GGUF only aligns tensor data to general.alignment; copy before reading
    // it as floats.
    float* row = out->directions.data() + static_cast<std::size_t>(il) * hidden;
    std::memcpy(row, info->data,
                static_cast<std::size_t>(hidden) * sizeof(float));
    // A non-finite element marks a corrupt file; steering with it would
    // turn every projected residual into NaN.
    if (!std::all_of(row, row + hidden,
                     [](float x) { return std::isfinite(x); })) {
      return Fail(error_msg, name + " contains non-finite values");
    }
    double square_norm = 0.0;
    for (std::uint32_t i = 0; i < hidden; ++i) {
      square_norm += static_cast<double>(row[i]) * static_cast<double>(row[i]);
    }
    const double norm = std::sqrt(square_norm);
    if (norm == 0.0) {
      Warn(warning, "ignoring " + name + ": zero direction");
      continue;
    }
    const auto scale = static_cast<float>(norm);
    if (!std::isfinite(scale)) {
      return Fail(error_msg, name + " has a norm beyond the F32 range");
    }
    // Divide in double: the reciprocal of a tiny norm overflows F32.
    for (std::uint32_t i = 0; i < hidden; ++i) {
      row[i] = static_cast<float>(static_cast<double>(row[i]) / norm);
    }
    out->scales[il] = scale;
    ++found;
    if (std::abs(norm - 1.0) > kUnitNormTolerance) {
      non_unit += (non_unit.empty() ? "" : ", ") + std::to_string(il);
    }
  }
  if (found == 0) {
    return Fail(error_msg, "projection vector " + path +
                               " carries no usable direction.N tensors");
  }
  if (!non_unit.empty()) {
    Warn(warning, "projection vector " + path +
                      " has non-unit directions at layers " + non_unit +
                      "; their norm scales the update, so it no longer removes "
                      "exactly the component along the direction");
  }
  out->kind = ProjectionKind::kResidual;
  out->writer_basis.clear();
  out->writer_scales.clear();
  out->num_layers = num_layers;
  out->hidden = hidden;
  out->first_layer = 1;
  out->last_layer = num_layers - 1;
  return true;
}

bool LoadWriterProjection(const std::string& path, std::uint32_t num_layers,
                          std::uint32_t hidden, std::string_view expected_hint,
                          ProjectionVector* out, std::string* error_msg,
                          std::string* warning) {
  if (out == nullptr) {
    return Fail(error_msg, "projection output is null");
  }
  std::string open_error;
  auto reader = core::GgufReader::OpenFile(path, &open_error);
  if (reader == nullptr) {
    return Fail(error_msg,
                "cannot open writer projection " + path + ": " + open_error);
  }
  if (const auto hint = reader->GetMetadataString("projection.model_hint");
      hint.has_value() && *hint != expected_hint) {
    Warn(warning, "writer projection " + path + " declares model_hint '" +
                      std::string(*hint) + "' but this model is '" +
                      std::string(expected_hint) + "'");
  }
  // Names this model reads; anything else under the prefix is reported.
  for (const auto& tensor : reader->GetTensors()) {
    if (!tensor.name.starts_with(kWriterPrefix)) {
      continue;
    }
    auto rest = tensor.name.substr(kWriterPrefix.size());
    if (rest.ends_with(".scale")) {
      rest.remove_suffix(6);
    }
    bool known = false;
    for (const auto site : kWriterSiteNames) {
      std::uint32_t il = 0;
      if (rest.starts_with(site) && rest.size() > site.size() &&
          rest[site.size()] == '.' &&
          ParseUint(rest.substr(site.size() + 1), &il) && il < num_layers) {
        known = true;
      }
    }
    if (!known) {
      Warn(warning, "ignoring " + std::string(tensor.name) +
                        ": this model reads projection.{mixer,ffn}.0.." +
                        std::to_string(num_layers > 0 ? num_layers - 1 : 0));
    }
  }
  const std::size_t row = static_cast<std::size_t>(kWriterRank) * hidden;
  out->writer_basis.assign(
      static_cast<std::size_t>(num_layers) * kWriterSites * row, 0.0F);
  out->writer_scales.assign(static_cast<std::size_t>(num_layers) * kWriterSites,
                            0.0F);
  std::uint32_t found = 0;
  std::string skewed;
  for (std::uint32_t il = 0; il < num_layers; ++il) {
    for (std::uint32_t site = 0; site < kWriterSites; ++site) {
      const std::string name = std::string(kWriterPrefix) +
                               std::string(kWriterSiteNames[site]) + "." +
                               std::to_string(il);
      const core::GgufTensorInfo* info = reader->FindTensor(name);
      const core::GgufTensorInfo* scale_info =
          reader->FindTensor(name + ".scale");
      if (info == nullptr && scale_info == nullptr) {
        continue;
      }
      if (info == nullptr || scale_info == nullptr) {
        return Fail(error_msg, name + " needs both its basis and its .scale");
      }
      const std::uint64_t rank =
          info->dimensions.size() >= 2 ? info->dimensions[1] : 1;
      if (info->type != core::GgmlType::kF32 || info->dimensions.empty() ||
          info->dimensions[0] != hidden || rank < 1 || rank > kWriterRank ||
          info->ElementCount() != rank * hidden) {
        return Fail(error_msg, name + " must be F32 [rank<=" +
                                   std::to_string(kWriterRank) + "][" +
                                   std::to_string(hidden) + "]");
      }
      if (scale_info->type != core::GgmlType::kF32 ||
          scale_info->ElementCount() != 1) {
        return Fail(error_msg, name + ".scale must be one F32 value");
      }
      float scale = 0.0F;
      std::memcpy(&scale, scale_info->data, sizeof(float));
      const std::size_t slot =
          static_cast<std::size_t>(il) * kWriterSites + site;
      float* basis = out->writer_basis.data() + slot * row;
      // GGUF only aligns tensor data to general.alignment; copy first.
      std::memcpy(basis, info->data, rank * hidden * sizeof(float));
      if (!std::isfinite(scale) ||
          !std::all_of(basis, basis + rank * hidden,
                       [](float x) { return std::isfinite(x); })) {
        return Fail(error_msg, name + " contains non-finite values");
      }
      double worst = 0.0;
      for (std::uint64_t a = 0; a < rank; ++a) {
        for (std::uint64_t b = 0; b < rank; ++b) {
          double dot = 0.0;
          for (std::uint32_t i = 0; i < hidden; ++i) {
            dot += static_cast<double>(basis[a * hidden + i]) *
                   static_cast<double>(basis[b * hidden + i]);
          }
          worst = std::max(worst, std::abs(dot - (a == b ? 1.0 : 0.0)));
        }
      }
      if (worst > kOrthonormalTolerance) {
        skewed += (skewed.empty() ? "" : ", ") + name;
      }
      if (scale == 0.0F) {
        continue;
      }
      out->writer_scales[slot] = scale;
      ++found;
    }
  }
  if (found == 0) {
    return Fail(error_msg, "writer projection " + path +
                               " carries no usable projection.* writer");
  }
  if (!skewed.empty()) {
    Warn(warning, "writer projection " + path +
                      " has non-orthonormal bases (" + skewed +
                      "); the update applies them as stored");
  }
  out->kind = ProjectionKind::kWriter;
  out->directions.clear();
  out->scales.clear();
  out->num_layers = num_layers;
  out->hidden = hidden;
  out->first_layer = 0;
  out->last_layer = num_layers - 1;
  return true;
}

bool LoadProjection(const std::string& path, std::uint32_t num_layers,
                    std::uint32_t hidden, std::string_view expected_hint,
                    ProjectionVector* out, std::string* error_msg,
                    std::string* warning) {
  std::string open_error;
  bool writer = false;
  {
    auto reader = core::GgufReader::OpenFile(path, &open_error);
    if (reader == nullptr) {
      return Fail(error_msg,
                  "cannot open projection vector " + path + ": " + open_error);
    }
    for (const auto& tensor : reader->GetTensors()) {
      writer = writer || tensor.name.starts_with(kWriterPrefix);
    }
  }
  return writer ? LoadWriterProjection(path, num_layers, hidden, expected_hint,
                                       out, error_msg, warning)
                : LoadControlVector(path, num_layers, hidden, expected_hint,
                                    out, error_msg, warning);
}

bool SelectProjectionLayers(std::string_view spec, ProjectionVector* projection,
                            std::string* error_msg) {
  if (projection == nullptr || projection->Empty()) {
    return Fail(error_msg, "no projection vector is loaded");
  }
  const std::uint32_t max_layer = projection->num_layers - 1;
  const std::uint32_t min_layer =
      projection->kind == ProjectionKind::kWriter ? 0 : 1;
  if (spec.empty()) {
    projection->first_layer = min_layer;
    projection->last_layer = max_layer;
    return true;
  }
  const auto dash = spec.find('-');
  std::uint32_t lo = 0;
  std::uint32_t hi = 0;
  if (dash == std::string_view::npos || !ParseUint(spec.substr(0, dash), &lo) ||
      !ParseUint(spec.substr(dash + 1), &hi)) {
    return Fail(error_msg,
                "projection layers '" + std::string(spec) + "' must be LO-HI");
  }
  if (lo < min_layer || lo > hi || hi > max_layer) {
    return Fail(error_msg, "projection layers '" + std::string(spec) +
                               "' must satisfy " + std::to_string(min_layer) +
                               " <= LO <= HI <= " +
                               std::to_string(max_layer));
  }
  projection->first_layer = lo;
  projection->last_layer = hi;
  return true;
}

std::string ProjectionFingerprint(const ProjectionVector& projection) {
  crypto::Sha256Hasher hasher;
  if (projection.kind == ProjectionKind::kWriter) {
    // A distinct domain: a writer file never shares a residual identity.
    constexpr std::string_view kDomain = "qwen4-writer-projection-v1";
    hasher.Update({reinterpret_cast<const std::uint8_t*>(kDomain.data()),
                   kDomain.size()});
    const std::uint32_t shape[] = {projection.num_layers, projection.hidden,
                                   projection.first_layer,
                                   projection.last_layer, kWriterRank};
    HashValues(hasher, std::span<const std::uint32_t>(shape));
    HashValues(hasher, std::span<const float>(projection.writer_scales));
    HashValues(hasher, std::span<const float>(projection.writer_basis));
    return hasher.FinishHex();
  }
  const std::uint32_t shape[] = {projection.num_layers, projection.hidden,
                                 projection.first_layer, projection.last_layer};
  HashValues(hasher, std::span<const std::uint32_t>(shape));
  HashValues(hasher, std::span<const float>(projection.scales));
  HashValues(hasher, std::span<const float>(projection.directions));
  return hasher.FinishHex();
}

}  // namespace gufo::models::qwen4_35b_a3b
