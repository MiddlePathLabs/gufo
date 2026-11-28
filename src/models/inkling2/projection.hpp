// Runtime attention-writer projection for Inkling 2 Mini. MIT.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::inkling2 {

/// Directions per physical layer the projection may carry.
inline constexpr std::uint32_t kMaxProjectionRank = 4;

/// A runtime low-rank projection of each physical layer's attention writer
/// (`attn_output`, the 3072 -> 2304 matrix), read from a direction GGUF. For a
/// steered request every visit of a steered layer replaces the writer output
/// `y` by `y - lambda * sum_k s_k (y . v_k) v_k`, before the post-attention
/// convolution reads or captures it. `v_k` are unit directions and `s_k` their
/// scales. With orthonormal `v_k` sharing one scale `s` this is
/// `y - s Q Q^T y`: serving the edited writer `(I - s Q Q^T) W` without
/// editing the GGUF (the OpenUncensored Inkling-2-Mini edit is rank 2 with one
/// shared basis). Lambda zero leaves the engine on the unmodified arithmetic.
struct InklingProjection {
  /// `[num_layers][kMaxProjectionRank][hidden]` unit directions; unused
  /// ranks keep zero rows and zero scales.
  std::vector<float> directions;
  /// `[num_layers][kMaxProjectionRank]` scales.
  std::vector<float> scales;
  /// Directions each layer carries (0 = unsteered).
  std::vector<std::uint32_t> ranks;
  std::uint32_t num_layers = 0;
  std::uint32_t hidden = 0;
  std::uint32_t first_layer = 0;  // inclusive steered range
  std::uint32_t last_layer = 0;
  std::uint32_t steered = 0;  // layers with rank > 0

  [[nodiscard]] bool Empty() const noexcept { return steered == 0; }
  [[nodiscard]] std::uint32_t Rank(std::uint32_t layer) const noexcept {
    if (layer < first_layer || layer > last_layer || layer >= num_layers)
      return 0;
    return ranks[layer];
  }
};

/// Parses a direction GGUF with F32 tensors `projection.attn.N` (physical
/// layer N) of `hidden * R` elements, `ne = [hidden, R]`, `1 <= R <=
/// kMaxProjectionRank`: R columns of `hidden` floats. Each column's norm
/// becomes its scale and the column is normalized. Unknown `projection.*`
/// tensors, layers past the model and all-zero tensors are ignored with a
/// warning; non-finite values, a wrong element count or type, or a file with no
/// usable tensor fail the load. A `projection.model_hint` other than
/// `inkling2` warns, as do columns of one layer that are not orthogonal (the
/// operator is then `I - V S V^T`, not a projection of the edit).
[[nodiscard]] bool LoadInklingProjection(const std::string& path,
                                         std::uint32_t num_layers,
                                         std::uint32_t hidden,
                                         InklingProjection* out,
                                         std::string* error_msg,
                                         std::string* warning = nullptr);

/// Restricts a loaded projection to the inclusive physical layer range `spec`
/// ("LO-HI"); empty keeps every layer. Malformed or out-of-range specs are
/// rejected, never clamped.
[[nodiscard]] bool SelectInklingProjectionLayers(std::string_view spec,
                                                 InklingProjection* projection,
                                                 std::string* error_msg);

/// SHA-256 over the shape, steered range, ranks, scales and directions.
[[nodiscard]] std::string InklingProjectionFingerprint(
    const InklingProjection& projection);

}  // namespace gufo::models::inkling2
