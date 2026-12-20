// Runtime branch-output projection for NemoChonk Nano. MIT.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::nemochonk {

/// Directions per branch the projection may carry.
inline constexpr std::uint32_t kMaxProjectionRank = 4;

/// The two branches of a block, each writing one 3072-wide output into the
/// three residual streams with scalar weights: the mixer (GDP or sparse
/// attention, `attn_output`) and the FFN (`ffn_down`, or the MoE's
/// `ffn_down_shexp` plus `ffn_latent_up`).
enum class ProjectionSite : std::uint32_t { kMixer = 0, kFfn = 1 };
inline constexpr std::uint32_t kProjectionSites = 2;

/// A runtime low-rank projection of each block's branch outputs, read from a
/// direction GGUF. For a steered request every steered branch output `y` is
/// replaced, before it is written into the streams, by
/// `y - lambda * sum_k s_k (y . v_k) v_k`. `v_k` are unit directions and `s_k`
/// their scales. With orthonormal `v_k` this serves the writer edit
/// `W' = (I - B diag(s) B^T) W` of every writer of the branch without
/// editing the GGUF (OpenUncensored's NemoChonk edit is rank 3, s = 1.15, on
/// blocks 8-35): the streams are linear in `y`. Lambda zero leaves the engine
/// on the unmodified arithmetic.
struct NemoChonkProjection {
  /// `[num_blocks][kProjectionSites][kMaxProjectionRank][hidden]` unit
  /// directions; unused ranks keep zero rows and zero scales.
  std::vector<float> directions;
  /// `[num_blocks][kProjectionSites][kMaxProjectionRank]` scales.
  std::vector<float> scales;
  /// `[num_blocks][kProjectionSites]` directions each branch carries.
  std::vector<std::uint32_t> ranks;
  std::uint32_t num_blocks = 0;
  std::uint32_t hidden = 0;
  std::uint32_t first_block = 0;  // inclusive steered range
  std::uint32_t last_block = 0;
  std::uint32_t steered = 0;  // branches with rank > 0

  [[nodiscard]] bool Empty() const noexcept { return steered == 0; }
  [[nodiscard]] static std::size_t Slot(std::uint32_t block,
                                        ProjectionSite site) noexcept {
    return static_cast<std::size_t>(block) * kProjectionSites +
           static_cast<std::uint32_t>(site);
  }
  [[nodiscard]] std::uint32_t Rank(std::uint32_t block,
                                   ProjectionSite site) const noexcept {
    if (block < first_block || block > last_block || block >= num_blocks)
      return 0;
    return ranks[Slot(block, site)];
  }
};

/// Parses a direction GGUF with F32 tensors `projection.mixer.N` and
/// `projection.ffn.N` (block N) of `hidden * R` elements, `ne = [hidden, R]`,
/// `1 <= R <= kMaxProjectionRank`: R columns of `hidden` floats. Each column's
/// norm becomes its scale and the column is normalized. Unknown
/// `projection.*` tensors, blocks past the model and all-zero tensors are
/// ignored with a warning; non-finite values, a wrong element count or type,
/// or a file with no usable tensor fail the load. A `projection.model_hint`
/// other than `nemochonk` warns, as do columns of one branch that are not
/// orthogonal (the operator is then `I - V S V^T`, not a projection of the
/// edit).
[[nodiscard]] bool LoadNemoChonkProjection(const std::string& path,
                                           std::uint32_t num_blocks,
                                           std::uint32_t hidden,
                                           NemoChonkProjection* out,
                                           std::string* error_msg,
                                           std::string* warning = nullptr);

/// Restricts a loaded projection to the inclusive block range `spec`
/// ("LO-HI"); empty keeps every block. Malformed or out-of-range specs are
/// rejected, never clamped.
[[nodiscard]] bool SelectNemoChonkProjectionBlocks(
    std::string_view spec, NemoChonkProjection* projection,
    std::string* error_msg);

/// SHA-256 over the shape, steered range, ranks, scales and directions.
[[nodiscard]] std::string NemoChonkProjectionFingerprint(
    const NemoChonkProjection& projection);

}  // namespace gufo::models::nemochonk
