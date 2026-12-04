#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_PROJECTION_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_PROJECTION_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen4_35b_a3b {

/// What a loaded `--projection-vector` file steers. kResidual is a
/// llama.cpp control vector (`direction.N`): a rank-1 projection of every
/// hyper-connection stream at the FFN/MoE combine. kWriter is a writer-level
/// projection file (`projection.{mixer,ffn}.N`): each residual writer's
/// output `y` is replaced, before the combine injects it into the streams, by
/// `y - s * B (B^T y)`, which equals serving the edited weight
/// `W' = W - s B B^T W` without touching the GGUF.
enum class ProjectionKind : std::uint32_t { kResidual = 0, kWriter = 1 };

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

/// A runtime residual-stream projection read from a llama.cpp control-vector
/// GGUF: at each steered layer boundary the residual is updated as
/// `h <- h - s * (h . v) * v`, applied to every hyper-connection stream after
/// the FFN/MoE combine write and before the next mixer's grouped norm
/// consumes it. A unit-norm file (`s == 1`) removes the component along `v`.
/// The GGUF weights are never modified; an unloaded vector leaves the engine
/// on today's code path.
struct ProjectionVector {
  ProjectionKind kind = ProjectionKind::kResidual;
  /// Unit directions, `[num_layers][hidden]`; layers without a `direction.N`
  /// tensor keep a zero row and a zero scale.
  std::vector<float> directions;
  /// Per-layer scale `s`: the norm the loader normalized away. Zero leaves
  /// that layer's boundary unsteered.
  std::vector<float> scales;
  std::uint32_t num_layers = 0;
  std::uint32_t hidden = 0;
  /// Inclusive layer range steered at the FFN/MoE combine boundary. Layer 0
  /// is never steered (the file carries directions for layers 1..L-1 only).
  std::uint32_t first_layer = 1;
  std::uint32_t last_layer = 0;

  /// kWriter only: bases `[num_layers][kWriterSites][kWriterRank][hidden]`
  /// (column k of the writer's B is row k here) and strengths
  /// `[num_layers][kWriterSites]`. A zero strength leaves that writer
  /// unsteered.
  std::vector<float> writer_basis;
  std::vector<float> writer_scales;

  [[nodiscard]] bool Empty() const noexcept {
    return kind == ProjectionKind::kResidual ? scales.empty()
                                             : writer_scales.empty();
  }
  /// The writer strength inside the steered range, else zero.
  [[nodiscard]] float WriterScale(std::uint32_t layer,
                                  WriterSite site) const noexcept {
    if (kind != ProjectionKind::kWriter || layer < first_layer ||
        layer > last_layer || layer >= num_layers)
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

/// Parses a llama.cpp control-vector GGUF (`direction.N` F32 tensors, layers
/// 1..L-1, `direction.l` steering block `l`). Each direction is normalized to
/// unit length and its norm becomes that layer's scale, so a unit-norm file
/// reproduces `P = I - v v^T` exactly. `warning` collects non-fatal issues: a
/// `controlvector.model_hint` that mismatches `expected_hint` (a missing key
/// stays silent), a direction whose norm is not 1 (the update then scales or
/// reflects instead of removing the component), and `direction.N` tensors the
/// model cannot steer (N == 0 or N >= num_layers) or that are all zero.
/// Non-finite elements and norms beyond the F32 range fail the load.
[[nodiscard]] bool LoadControlVector(
    const std::string& path, std::uint32_t num_layers, std::uint32_t hidden,
    std::string_view expected_hint, ProjectionVector* out,
    std::string* error_msg, std::string* warning = nullptr);

/// Parses a writer projection GGUF (tools/qwen4/convert_projection.py): F32
/// tensors `projection.mixer.N` and `projection.ffn.N` of shape
/// `[rank][hidden]` (rank 1 or 2, the basis columns as rows) with F32
/// `projection.{mixer,ffn}.N.scale` strengths, layers `0..L-1`. The basis is
/// used as stored (the update is exact for any B); a basis far from
/// orthonormal warns. A `projection.model_hint` other than `expected_hint`
/// warns. Non-finite values, wrong shapes or a file without a usable writer
/// fail the load.
[[nodiscard]] bool LoadWriterProjection(
    const std::string& path, std::uint32_t num_layers, std::uint32_t hidden,
    std::string_view expected_hint, ProjectionVector* out,
    std::string* error_msg, std::string* warning = nullptr);

/// Loads either format: a file with `projection.*` tensors is a writer
/// projection, otherwise a llama.cpp control vector.
[[nodiscard]] bool LoadProjection(const std::string& path,
                                  std::uint32_t num_layers,
                                  std::uint32_t hidden,
                                  std::string_view expected_hint,
                                  ProjectionVector* out, std::string* error_msg,
                                  std::string* warning = nullptr);

/// Restricts a loaded vector to the inclusive layer range `spec` ("LO-HI",
/// 1 <= LO <= HI <= num_layers - 1; a writer projection allows LO = 0). An
/// empty `spec` keeps every layer the file carries. Malformed or
/// out-of-range specs are rejected, never clamped.
[[nodiscard]] bool SelectProjectionLayers(std::string_view spec,
                                          ProjectionVector* projection,
                                          std::string* error_msg);

/// Stable identity of the steering a loaded vector applies: a SHA-256 over
/// its shape, steered range, scales and directions. Durable caches use it so
/// state steered by one vector or range is never restored under another.
[[nodiscard]] std::string ProjectionFingerprint(
    const ProjectionVector& projection);

}  // namespace gufo::models::qwen4_35b_a3b

#endif
