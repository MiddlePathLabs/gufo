#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_CONTEXT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_CONTEXT_HPP_

// A qwen4exp prompt's images as the runner's prompt context, and its byte
// form for a TP2 peer, which must configure its states exactly as rank 0.

#include <cstddef>
#include <cstdint>
#include <gufo/ext/text.hpp>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "src/families/qwen/vision/prompt.hpp"

namespace gufo::models::qwen4exp {

struct QwenImageContext final : ext::TextPromptContext {
  /// `projection_identity` (one byte while a projection vector is loaded)
  /// leads the prompt's cache identity and every image-prefix identity; a
  /// text prompt under a loaded projection has no image prompt.
  explicit QwenImageContext(
      std::shared_ptr<const models::qwen::vision::Prompt> image_prompt,
      std::vector<std::uint8_t> projection_identity = {})
      : prompt(std::move(image_prompt)),
        projection(std::move(projection_identity)) {
    cache_identity = projection;
    if (!prompt)
      return;
    cache_identity.insert(cache_identity.end(), prompt->cache_identity.begin(),
                          prompt->cache_identity.end());
    for (const auto& image : prompt->images) {
      const auto identity = prompt->IdentityForPrefix(image.grid.offset);
      std::vector<std::uint8_t> bytes = projection;
      bytes.insert(bytes.end(), identity.begin(), identity.end());
      cache_prefixes.push_back({image.grid.offset, std::move(bytes)});
    }
  }
  [[nodiscard]] std::shared_ptr<const ext::TextPromptContext> Realigned(
      std::span<const ext::TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    if (!prompt)
      return nullptr;
    auto moved = models::qwen::vision::Realign(*prompt, tokens, common, seam,
                                               aligned_seam);
    if (!moved)
      return nullptr;
    return std::make_shared<QwenImageContext>(
        std::make_shared<const models::qwen::vision::Prompt>(
            std::move(*moved)),
        projection);
  }
  std::shared_ptr<const models::qwen::vision::Prompt> prompt;
  std::vector<std::uint8_t> projection;
};

/// The prompt's tokens, RoPE layout, resized pixels and cache identities, so
/// a peer encodes the same images. Throws std::invalid_argument for a context
/// that is not a QwenImageContext.
[[nodiscard]] std::vector<std::uint8_t> EncodeQwenImageContext(
    const ext::TextPromptContext& context);
/// Rebuilds what EncodeQwenImageContext wrote, for a model whose context is
/// `max_context`. Throws std::invalid_argument for bytes that are truncated,
/// trail, or describe an inconsistent prompt.
[[nodiscard]] std::shared_ptr<const ext::TextPromptContext>
DecodeQwenImageContext(std::span<const std::uint8_t> bytes,
                       std::uint32_t max_context);

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_CONTEXT_HPP_
