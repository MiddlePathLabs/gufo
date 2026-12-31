#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_PROJECTION_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_PROJECTION_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen4exp {

/// The two residual writers of a Qwen4-35B-A3B layer: the mixer output
/// projection (`linear_attn.out_proj` or `self_attn.o_proj`) and the MoE
/// block (shared expert `down_proj` plus the routed experts' `down_proj`).
/// The FFN site projects the combined MoE output `sum_k w_k e_k + g * sh`,
/// which equals editing both down projections only when they share one
/// basis and strength; the converter enforces that.
enum class WriterSite : std::uint32_t { kMixer = 0, kFfn = 1 };
inline constexpr std::uint32_t kWriterSites = 2;
/// Basis columns per writer. Rank-1 files load with a zero second column.
inline constexpr std::uint32_t kWriterRank = 2;

/// A runtime writer projection (`projection.{mixer,ffn}.N`): each residual
/// writer's output `y` is replaced, before the combine injects it into the
/// streams, by `y - s * B (B^T y)`, which equals serving the edited weight
/// `W' = W - s B B^T W` without touching the GGUF. An unloaded projection
/// leaves the engine on the stock code path. (Removing one direction per layer
/// is upstream's `--steering-ablation`.)
struct ProjectionVector {
  std::uint32_t num_layers = 0;
  std::uint32_t hidden = 0;
  /// Inclusive steered layer range.
  std::uint32_t first_layer = 0;
  std::uint32_t last_layer = 0;

  /// Bases `[num_layers][kWriterSites][kWriterRank][hidden]` (column k of the
  /// writer's B is row k here) and strengths `[num_layers][kWriterSites]`. A
  /// zero strength leaves that writer unsteered.
  std::vector<float> writer_basis;
  std::vector<float> writer_scales;

  [[nodiscard]] bool Empty() const noexcept {
    return writer_scales.empty();
  }
  /// The writer strength inside the steered range, else zero.
  [[nodiscard]] float WriterScale(std::uint32_t layer,
                                  WriterSite site) const noexcept {
    if (layer < first_layer || layer > last_layer || layer >= num_layers)
      return 0.0F;
    return writer_scales[static_cast<std::size_t>(layer) * kWriterSites +
                         static_cast<std::uint32_t>(site)];
  }
  [[nodiscard]] std::size_t WriterOffset(std::uint32_t layer,
                                         WriterSite site) const noexcept {
    return (static_cast<std::size_t>(layer) * kWriterSites +
            static_cast<std::uint32_t>(site)) *
           kWriterRank * hidden;
  }
};

/// Parses a writer projection GGUF (tools/qwen4/convert_projection.py): F32
/// tensors `projection.mixer.N` and `projection.ffn.N` of shape
/// `[rank][hidden]` (rank 1 or 2, the basis columns as rows) with F32
/// `projection.{mixer,ffn}.N.scale` strengths, layers `0..L-1`. The basis is
/// used as stored (the update is exact for any B); a basis far from
/// orthonormal warns. A `projection.model_hint` other than `expected_hint`
/// warns. Non-finite values, wrong shapes or a file without a usable writer
/// (a control vector, say) fail the load.
[[nodiscard]] bool LoadWriterProjection(
    const std::string& path, std::uint32_t num_layers, std::uint32_t hidden,
    std::string_view expected_hint, ProjectionVector* out,
    std::string* error_msg, std::string* warning = nullptr);

/// Restricts a loaded vector to the inclusive layer range `spec` ("LO-HI",
/// 0 <= LO <= HI <= num_layers - 1). An empty `spec` keeps every layer.
/// Malformed or out-of-range specs are rejected, never clamped.
[[nodiscard]] bool SelectProjectionLayers(std::string_view spec,
                                          ProjectionVector* projection,
                                          std::string* error_msg);

/// Stable identity of the steering a loaded vector applies: a SHA-256 over
/// its shape, steered range, strengths and bases. Durable caches use it so
/// state steered by one vector or range is never restored under another.
[[nodiscard]] std::string ProjectionFingerprint(
    const ProjectionVector& projection);

}  // namespace gufo::models::qwen4exp

#endif
