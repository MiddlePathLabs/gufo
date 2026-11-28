// Runtime attention-writer projection for Inkling 2 Mini: the loader. MIT.
#include "src/models/inkling2/projection.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <span>
#include <string>
#include <system_error>

#include "gufo/ext/gguf_reader.hpp"
#include "gufo/ext/sha256.hpp"

namespace gufo::models::inkling2 {
namespace {

constexpr std::string_view kPrefix = "projection.attn.";
// Columns whose cosine exceeds this are reported as not orthogonal.
constexpr double kOrthogonalTolerance = 1e-3;

bool Fail(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr)
    *error_msg = message;
  return false;
}

void Warn(std::string* warning, const std::string& message) {
  if (warning == nullptr)
    return;
  if (!warning->empty())
    *warning += "; ";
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

bool LoadInklingProjection(const std::string& path, std::uint32_t num_layers,
                           std::uint32_t hidden, InklingProjection* out,
                           std::string* error_msg, std::string* warning) {
  if (out == nullptr)
    return Fail(error_msg, "projection output is null");
  if (num_layers == 0 || hidden == 0)
    return Fail(error_msg, "projection needs a model with layers");
  std::string open_error;
  auto reader = core::GgufReader::OpenFile(path, &open_error);
  if (reader == nullptr)
    return Fail(error_msg,
                "cannot open projection vector " + path + ": " + open_error);
  if (const auto hint = reader->GetMetadataString("projection.model_hint");
      hint.has_value() && *hint != "inkling2") {
    Warn(warning, "projection vector " + path + " declares model_hint '" +
                      std::string(*hint) + "' but this model is 'inkling2'");
  }

  InklingProjection result;
  result.num_layers = num_layers;
  result.hidden = hidden;
  result.first_layer = 0;
  result.last_layer = num_layers - 1;
  result.directions.assign(
      static_cast<std::size_t>(num_layers) * kMaxProjectionRank * hidden, 0.0F);
  result.scales.assign(
      static_cast<std::size_t>(num_layers) * kMaxProjectionRank, 0.0F);
  result.ranks.assign(num_layers, 0);

  for (const auto& tensor : reader->GetTensors()) {
    if (!tensor.name.starts_with("projection."))
      continue;
    const std::string name(tensor.name);
    std::uint32_t layer = 0;
    if (!tensor.name.starts_with(kPrefix) ||
        !ParseUint(tensor.name.substr(kPrefix.size()), &layer)) {
      Warn(warning, "ignoring " + name + ": expected projection.attn.N");
      continue;
    }
    if (layer >= num_layers) {
      Warn(warning, "ignoring " + name + ": this model has layers 0.." +
                        std::to_string(num_layers - 1));
      continue;
    }
    const std::size_t count = tensor.ElementCount();
    if (tensor.type != core::GgmlType::kF32 || count == 0 ||
        count % hidden != 0 || count / hidden > kMaxProjectionRank)
      return Fail(error_msg, name + " must be F32 with " +
                                 std::to_string(hidden) + " x R elements, R <= " +
                                 std::to_string(kMaxProjectionRank));
    const auto rank = static_cast<std::uint32_t>(count / hidden);
    std::vector<float> cols(count);
    // GGUF aligns tensor data only to general.alignment; copy before reading.
    std::memcpy(cols.data(), tensor.data, count * 4);
    if (!std::all_of(cols.begin(), cols.end(),
                     [](float x) { return std::isfinite(x); }))
      return Fail(error_msg, name + " contains non-finite values");
    float* dst = result.directions.data() +
                 static_cast<std::size_t>(layer) * kMaxProjectionRank * hidden;
    float* scale = result.scales.data() +
                   static_cast<std::size_t>(layer) * kMaxProjectionRank;
    std::fill(dst, dst + static_cast<std::size_t>(kMaxProjectionRank) * hidden,
              0.0F);
    std::fill(scale, scale + kMaxProjectionRank, 0.0F);
    std::uint32_t kept = 0;
    for (std::uint32_t k = 0; k < rank; ++k) {
      const float* col = cols.data() + static_cast<std::size_t>(k) * hidden;
      double square_norm = 0.0;
      for (std::uint32_t i = 0; i < hidden; ++i)
        square_norm += static_cast<double>(col[i]) * static_cast<double>(col[i]);
      const double norm = std::sqrt(square_norm);
      if (norm == 0.0)
        continue;
      const auto s = static_cast<float>(norm);
      if (!std::isfinite(s))
        return Fail(error_msg, name + " has a norm beyond the F32 range");
      float* row = dst + static_cast<std::size_t>(kept) * hidden;
      for (std::uint32_t i = 0; i < hidden; ++i)
        row[i] = static_cast<float>(static_cast<double>(col[i]) / norm);
      scale[kept++] = s;
    }
    if (kept == 0) {
      Warn(warning, "ignoring " + name + ": zero directions");
      continue;
    }
    for (std::uint32_t a = 0; a < kept; ++a)
      for (std::uint32_t b = a + 1; b < kept; ++b) {
        const float* va = dst + static_cast<std::size_t>(a) * hidden;
        const float* vb = dst + static_cast<std::size_t>(b) * hidden;
        double dot = 0.0;
        for (std::uint32_t i = 0; i < hidden; ++i)
          dot += static_cast<double>(va[i]) * static_cast<double>(vb[i]);
        if (std::abs(dot) > kOrthogonalTolerance)
          Warn(warning, name + " columns " + std::to_string(a) + " and " +
                            std::to_string(b) + " are not orthogonal (cos " +
                            std::to_string(dot) + ")");
      }
    if (result.ranks[layer] == 0)
      ++result.steered;
    result.ranks[layer] = kept;
  }
  if (result.steered == 0)
    return Fail(error_msg, "projection vector " + path +
                               " carries no usable projection.attn.N tensors");
  *out = std::move(result);
  return true;
}

bool SelectInklingProjectionLayers(std::string_view spec,
                                   InklingProjection* projection,
                                   std::string* error_msg) {
  if (projection == nullptr || projection->Empty())
    return Fail(error_msg, "no projection vector is loaded");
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
      !ParseUint(spec.substr(dash + 1), &hi))
    return Fail(error_msg,
                "projection layers '" + std::string(spec) + "' must be LO-HI");
  if (lo > hi || hi > max_layer)
    return Fail(error_msg, "projection layers '" + std::string(spec) +
                               "' must satisfy 0 <= LO <= HI <= " +
                               std::to_string(max_layer));
  projection->first_layer = lo;
  projection->last_layer = hi;
  return true;
}

std::string InklingProjectionFingerprint(const InklingProjection& projection) {
  crypto::Sha256Hasher hasher;
  const std::uint32_t shape[] = {projection.num_layers, projection.hidden,
                                 projection.first_layer, projection.last_layer,
                                 kMaxProjectionRank};
  HashValues(hasher, std::span<const std::uint32_t>(shape));
  HashValues(hasher, std::span<const std::uint32_t>(projection.ranks));
  HashValues(hasher, std::span<const float>(projection.scales));
  HashValues(hasher, std::span<const float>(projection.directions));
  return hasher.FinishHex();
}

}  // namespace gufo::models::inkling2
