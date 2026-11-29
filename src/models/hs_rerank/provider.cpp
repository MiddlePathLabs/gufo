#include <gufo/hf_tokenizer.h>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/rerank.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::models::hs_rerank {
namespace {

std::string Read(const std::filesystem::path& path, std::size_t limit) {
  const auto size = std::filesystem::file_size(path);
  if (size > limit)
    throw std::runtime_error("file exceeds size limit: " + path.string());
  std::ifstream file(path, std::ios::binary);
  std::string text(static_cast<std::size_t>(size), '\0');
  if (!file.read(text.data(), static_cast<std::streamsize>(text.size())))
    throw std::runtime_error("cannot read " + path.string());
  return text;
}

bool Probe(std::string_view root) {
  try {
    const auto config =
        json::parse(Read(std::filesystem::path(root) / "config.json", 1 << 20));
    const auto* arch = config.find("architectures");
    return config.member_str("model_type") == "modernbert" && arch &&
           arch->is_array() && arch->items().size() == 1 &&
           arch->items()[0].is_string() &&
           arch->items()[0].str() == "ModernBertForSequenceClassification";
  } catch (...) {
    return false;
  }
}

struct ErrorMessage {
  core::ffi::CallbackFailure failure;
  std::string text;
  static void Copy(void* ctx, const std::uint8_t* data,
                   std::size_t n) noexcept {
    auto& self = *static_cast<ErrorMessage*>(ctx);
    self.failure.Guard(
        [&] { self.text.assign(reinterpret_cast<const char*>(data), n); });
  }
};

bool Text(const ext::RerankInput& input, std::string* text) {
  for (const auto& part : input.content) {
    if (part.type != ext::EmbeddingPart::Type::kText)
      return false;
    if (part.value.size() > (8U << 20) - text->size())
      throw std::invalid_argument("rerank text exceeds 8 MiB");
    text->append(part.value);
  }
  return true;
}

class Runner final : public ext::RerankRunner {
public:
  explicit Runner(const std::string& root)
      : environment_(ORT_LOGGING_LEVEL_WARNING, "gufo-hs-rerank"),
        tokenizer_(nullptr, gufo_hf_tokenizer_free) {
    const auto directory = std::filesystem::path(root);
    const auto config = json::parse(Read(directory / "config.json", 1 << 20));
    const auto* max_positions = config.find("max_position_embeddings");
    if (!max_positions || !max_positions->is_number() ||
        max_positions->as_double() != 8192 ||
        config.member_str("classifier_pooling") != "cls")
      throw std::runtime_error(
          "hs-rerank-1 requires CLS pooling and 8192 positions");
    const auto bytes = Read(directory / "tokenizer.json", 64U << 20);
    ErrorMessage error;
    GufoHfTokenizer* tokenizer = nullptr;
    const int status = gufo_hf_tokenizer_load(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size(),
        &tokenizer, ErrorMessage::Copy, &error);
    error.failure.Rethrow();
    if (status != 0)
      throw std::runtime_error("tokenizer: " + error.text);
    tokenizer_.reset(tokenizer);
    options_.SetIntraOpNumThreads(16);
    options_.SetInterOpNumThreads(1);
    options_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    // Do not keep spinning CPU workers beside the LLM between rerank calls.
    options_.AddConfigEntry("session.intra_op.allow_spinning", "0");
    const auto path = directory / "onnx" / "model.onnx";
    session_ =
        std::make_unique<Ort::Session>(environment_, path.c_str(), options_);
    Ort::AllocatorWithDefaultOptions allocator;
    for (std::size_t i = 0; i < session_->GetInputCount(); ++i) {
      const std::string name =
          session_->GetInputNameAllocated(i, allocator).get();
      if (name != "input_ids" && name != "attention_mask" &&
          name != "token_type_ids")
        throw std::runtime_error("unexpected hs-rerank input: " + name);
      const auto input_info = session_->GetInputTypeInfo(i);
      const auto type = input_info.GetTensorTypeAndShapeInfo();
      if (type.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
          type.GetShape().size() != 2)
        throw std::runtime_error("rerank input must be rank-2 INT64: " + name);
      input_names_.push_back(name);
    }
    if (std::ranges::find(input_names_, "input_ids") == input_names_.end() ||
        std::ranges::find(input_names_, "attention_mask") ==
            input_names_.end() ||
        session_->GetOutputCount() != 1)
      throw std::runtime_error("unexpected hs-rerank ONNX interface");
    output_name_ = session_->GetOutputNameAllocated(0, allocator).get();
  }

  std::string ModelId() const override { return "hindsight-ai/hs-rerank-1"; }

  ext::RerankStatus Rerank(const ext::RerankInput& query,
                           std::span<const ext::RerankInput> documents,
                           const std::function<bool()>& cancelled,
                           ext::RerankScores* out, std::string* error,
                           const ext::RerankRequestOptions& request) override {
    const auto fail = [&](ext::RerankStatus status, const std::string& text) {
      if (error)
        *error = text;
      return status;
    };
    *out = {};
    try {
      if (!request.instruction.empty())
        return fail(ext::RerankStatus::kInvalidInput,
                    "hs-rerank-1 does not accept an instruction");
      std::string q;
      if (!Text(query, &q))
        return fail(ext::RerankStatus::kUnsupportedInput,
                    "hs-rerank-1 supports text only");
      std::unique_lock lock(mutex_, std::defer_lock);
      while (!lock.try_lock_for(std::chrono::milliseconds(20)))
        if (cancelled && cancelled())
          return ext::RerankStatus::kCancelled;
      std::vector<std::vector<std::int64_t>> encoded(documents.size());
      out->scores.resize(documents.size());
      out->token_counts.resize(documents.size());
      for (std::size_t i = 0; i < documents.size(); ++i) {
        if (cancelled && cancelled())
          return ext::RerankStatus::kCancelled;
        std::string document;
        if (!Text(documents[i], &document))
          return fail(ext::RerankStatus::kUnsupportedInput,
                      "hs-rerank-1 supports text only");
        auto& ids = encoded[i];
        ids.resize(kContext);
        std::size_t count = 0;
        ErrorMessage message;
        const int result = gufo_hf_tokenizer_pair(
            tokenizer_.get(), reinterpret_cast<const std::uint8_t*>(q.data()),
            q.size(), reinterpret_cast<const std::uint8_t*>(document.data()),
            document.size(), request.truncate, kContext, ids.data(), &count,
            ErrorMessage::Copy, &message);
        message.failure.Rethrow();
        if (result == 2) {
          out->failed_index = i;
          return fail(ext::RerankStatus::kInputTooLong,
                      "query/document pair exceeds 8192 tokens");
        }
        if (result != 0)
          return fail(result == 1 ? ext::RerankStatus::kInvalidInput
                                  : ext::RerankStatus::kFailed,
                      "tokenizer: " + message.text);
        if (count == 0)
          throw std::runtime_error("tokenizer returned an empty pair");
        ids.resize(count);
        out->token_counts[i] = count;
      }
      std::vector<std::size_t> order(documents.size());
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return encoded[a].size() < encoded[b].size();
      });
      for (std::size_t begin = 0; begin < order.size();) {
        if (cancelled && cancelled())
          return ext::RerankStatus::kCancelled;
        std::size_t end = begin + 1;
        while (end < order.size() && end - begin < 16 &&
               encoded[order[end]].size() * (end - begin + 1) <= kBatchTokens)
          ++end;
        const std::size_t width = encoded[order[end - 1]].size();
        const std::size_t batch = end - begin;
        std::vector<std::int64_t> ids(batch * width, 0), mask(batch * width, 0),
            types(batch * width, 0);
        for (std::size_t row = 0; row < batch; ++row) {
          const auto& tokens = encoded[order[begin + row]];
          std::copy(tokens.begin(), tokens.end(), ids.begin() + row * width);
          std::fill_n(mask.begin() + row * width, tokens.size(), 1);
        }
        const std::array<std::int64_t, 2> shape{
            static_cast<std::int64_t>(batch), static_cast<std::int64_t>(width)};
        auto memory =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> inputs;
        std::vector<const char*> names;
        for (const auto& name : input_names_) {
          auto& values = name == "input_ids"        ? ids
                         : name == "attention_mask" ? mask
                                                    : types;
          inputs.push_back(Ort::Value::CreateTensor<std::int64_t>(
              memory, values.data(), values.size(), shape.data(),
              shape.size()));
          names.push_back(name.c_str());
        }
        const char* output_name = output_name_.c_str();
        auto outputs =
            session_->Run(Ort::RunOptions{}, names.data(), inputs.data(),
                          inputs.size(), &output_name, 1);
        const auto info = outputs[0].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            info.GetElementCount() != batch)
          throw std::runtime_error(
              "hs-rerank graph must return one float logit per document");
        const auto* logits = outputs[0].GetTensorData<float>();
        for (std::size_t row = 0; row < batch; ++row) {
          if (!std::isfinite(logits[row]))
            throw std::runtime_error("nonfinite rerank logit");
          const float exp = std::exp(-std::abs(logits[row]));
          out->scores[order[begin + row]] =
              logits[row] >= 0 ? 1.0F / (1.0F + exp) : exp / (1.0F + exp);
        }
        begin = end;
      }
      return cancelled && cancelled() ? ext::RerankStatus::kCancelled
                                      : ext::RerankStatus::kOk;
    } catch (const std::invalid_argument& e) {
      return fail(ext::RerankStatus::kInvalidInput, e.what());
    } catch (const std::exception& e) {
      return fail(ext::RerankStatus::kFailed, e.what());
    }
  }

private:
  static constexpr std::size_t kContext = 8192;
  static constexpr std::size_t kBatchTokens = 8192;
  Ort::Env environment_;
  Ort::SessionOptions options_;
  std::unique_ptr<Ort::Session> session_;
  std::unique_ptr<GufoHfTokenizer, decltype(&gufo_hf_tokenizer_free)>
      tokenizer_;
  std::vector<std::string> input_names_;
  std::string output_name_;
  std::timed_mutex mutex_;
};

std::unique_ptr<ext::RerankRunner> Create(
    const ext::RerankRunnerOptions& options, std::string* error) {
  try {
    return std::make_unique<Runner>(options.model_root);
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return {};
  }
}

}  // namespace
}  // namespace gufo::models::hs_rerank

void hs_rerank_register(gufo::ext::Registry&) {}
void hs_rerank_provider_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::hs_rerank;
  registry.AddRerankProvider({.id = "hs-rerank-1",
                              .probe = Probe,
                              .resolve = nullptr,
                              .create_with_options = Create});
}
