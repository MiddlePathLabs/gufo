#include "src/families/qwen/qwen4exp_model/projection.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <span>
#include <string>
#include <system_error>

#include "gufo/ext/gguf_reader.hpp"
#include "gufo/ext/sha256.hpp"

namespace gufo::models::qwen4exp {
namespace {

constexpr std::string_view kDirectionPrefix = "direction.";
constexpr std::string_view kWriterPrefix = "projection.";
constexpr std::string_view kWriterSiteNames[kWriterSites] = {"mixer", "ffn"};
// A basis this far from orthonormal is not the projector of its span.
constexpr double kOrthonormalTolerance = 1e-3;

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
  bool control_vector = false;
  // Names this model reads; anything else under the prefix is reported.
  for (const auto& tensor : reader->GetTensors()) {
    control_vector =
        control_vector || tensor.name.starts_with(kDirectionPrefix);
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
                               " carries no usable projection.* writer" +
                               (control_vector ? "; it is a control vector, "
                                                 "which --steering-ablation "
                                                 "loads"
                                               : ""));
  }
  if (!skewed.empty()) {
    Warn(warning, "writer projection " + path +
                      " has non-orthonormal bases (" + skewed +
                      "); the update applies them as stored");
  }
  out->num_layers = num_layers;
  out->hidden = hidden;
  out->first_layer = 0;
  out->last_layer = num_layers - 1;
  return true;
}

bool SelectProjectionLayers(std::string_view spec, ProjectionVector* projection,
                            std::string* error_msg) {
  if (projection == nullptr || projection->Empty()) {
    return Fail(error_msg, "no projection vector is loaded");
  }
  const std::uint32_t max_layer = projection->num_layers - 1;
  if (spec.empty()) {
    projection->first_layer = 0;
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
  if (lo > hi || hi > max_layer) {
    return Fail(error_msg, "projection layers '" + std::string(spec) +
                               "' must satisfy 0 <= LO <= HI <= " +
                               std::to_string(max_layer));
  }
  projection->first_layer = lo;
  projection->last_layer = hi;
  return true;
}

std::string ProjectionFingerprint(const ProjectionVector& projection) {
  crypto::Sha256Hasher hasher;
  constexpr std::string_view kDomain = "qwen4-writer-projection-v1";
  hasher.Update(
      {reinterpret_cast<const std::uint8_t*>(kDomain.data()), kDomain.size()});
  const std::uint32_t shape[] = {projection.num_layers, projection.hidden,
                                 projection.first_layer, projection.last_layer,
                                 kWriterRank};
  HashValues(hasher, std::span<const std::uint32_t>(shape));
  HashValues(hasher, std::span<const float>(projection.writer_scales));
  HashValues(hasher, std::span<const float>(projection.writer_basis));
  return hasher.FinishHex();
}

}  // namespace gufo::models::qwen4exp
