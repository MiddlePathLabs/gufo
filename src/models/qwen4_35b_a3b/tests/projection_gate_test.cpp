// GPU gates for the optional runtime writer projection: a loaded but disabled file matches an executor
// without one, per-request toggle sequencing under captured decode graphs,
// and per-session isolation in multi-session batch decode. Those compare
// full-vocabulary logit rows bitwise; a mismatch fails the run. Gate 0c
// repeats gate 0 on a prompt long enough for the wide F16 prefill routes,
// and gate 3 compares wide prefill with a token-by-token replay at every
// position of several prompts. Those routes round differently and pick
// different top tokens at some positions even unsteered, so steering must not
// raise that rate, and must move both routes alike.
//
// projection_gate_test --model FIRST_SHARD.gguf
//                       --projection-vector WRITER.gguf [--projection-layers LO-HI]
//                       [--context N] [--steps N]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/projection.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"

namespace q = gufo::models::qwen4exp;
namespace rocm = q::rocm;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
  } else {
    std::printf("ok: %s\n", what.c_str());
  }
}

bool SameRows(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Decodes `steps` continuation tokens with the per-step projection pattern,
// returning one vocabulary row per step.
std::vector<float> DecodePattern(rocm::Executor& executor,
                                 rocm::Session& session,
                                 const std::vector<std::int32_t>& tokens,
                                 std::span<const std::int32_t> feed,
                                 const std::vector<bool>& pattern,
                                 std::uint32_t vocab, std::string* error) {
  std::vector<float> rows(static_cast<std::size_t>(feed.size()) * vocab);
  for (std::size_t i = 0; i < feed.size(); ++i) {
    session.SetProjectionEnabled(pattern[i % pattern.size()]);
    float* out = rows.data() + static_cast<std::size_t>(i) * vocab;
    if (!executor.Forward(session, std::span<const std::int32_t>(&feed[i], 1),
                          1, out, rocm::Executor::ForwardMode::kDecode,
                          error)) {
      return {};
    }
  }
  (void)tokens;
  return rows;
}

// Varied text for gate 3, each long enough for the wide prefill routes.
constexpr const char* kRoutePrompts[] = {
    "The lighthouse keeper climbed the stairs twice a day, once to light the "
    "lamp and once to put it out. In winter the wind pushed so hard against "
    "the glass that he could feel the tower lean, and he would stand with one "
    "hand on the rail and count the seconds between waves. His sister wrote "
    "from the city every month. She asked whether he was lonely, whether the "
    "supply boat still came on Thursdays, and whether he had finished the "
    "book she sent. He answered the second question first, because it was the "
    "only one with a simple answer. The boat came when the sea allowed it. In "
    "March it had not come for nineteen days, and he had eaten potatoes and "
    "salted fish and had read the book three times. He did not tell her that "
    "he had started talking to the gulls, or that one of them seemed to "
    "listen. When the inspector arrived in spring, he found the brass "
    "polished, the log complete and the keeper unwilling to leave.",
    "def merge_intervals(intervals):\n"
    "    \"\"\"Merge overlapping [start, end] pairs.\"\"\"\n"
    "    if not intervals:\n"
    "        return []\n"
    "    ordered = sorted(intervals, key=lambda pair: pair[0])\n"
    "    merged = [list(ordered[0])]\n"
    "    for start, end in ordered[1:]:\n"
    "        last = merged[-1]\n"
    "        if start <= last[1]:\n"
    "            last[1] = max(last[1], end)\n"
    "        else:\n"
    "            merged.append([start, end])\n"
    "    return merged\n\n\n"
    "class RingBuffer:\n"
    "    def __init__(self, capacity):\n"
    "        self.items = [None] * capacity\n"
    "        self.head = 0\n"
    "        self.size = 0\n\n"
    "    def push(self, value):\n"
    "        tail = (self.head + self.size) % len(self.items)\n"
    "        self.items[tail] = value\n"
    "        if self.size < len(self.items):\n"
    "            self.size += 1\n"
    "        else:\n"
    "            self.head = (self.head + 1) % len(self.items)\n",
    "Question: Why does bread dough rise, and what happens if it is left too "
    "long?\n\nAnswer: Yeast feeds on the sugars in flour and releases carbon "
    "dioxide. Kneading links the proteins glutenin and gliadin into gluten, a "
    "stretchy network that traps the gas, so the dough expands. Warmth speeds "
    "this up; a cold kitchen or a refrigerator slows it down. If the dough "
    "rests too long, the yeast runs out of food, acids weaken the gluten and "
    "the bubbles collapse, which gives a dense, sour loaf.\n\n"
    "Steps:\n1. Mix 500 g of flour, 350 g of water, 10 g of salt and 5 g of "
    "dry yeast.\n2. Knead for ten minutes, until the dough is smooth.\n"
    "3. Cover it and let it double in size, about 90 minutes at 24 degrees.\n"
    "4. Shape the loaf, rest it for 45 minutes and score the top.\n"
    "5. Bake at 230 degrees for 35 minutes and cool it on a rack.\n\n"
    "Question: Can I use less yeast and wait longer?\n\nAnswer: Yes. A "
    "quarter of the yeast and a night in the refrigerator gives more flavor.",
};

// Gate 3's totals over every position it compares.
struct RouteTotals {
  std::size_t positions = 0;
  std::size_t flips_off = 0;  ///< top token differs between routes, unsteered
  std::size_t flips_on = 0;   ///< the same with steering on
  double gap_off = 0.0;       ///< squared route gap, unsteered
  double gap_on = 0.0;
  double wide_sq = 0.0;  ///< squared on - off delta of each route
  double replay_sq = 0.0;
  double dot = 0.0;

  void Add(const float* wide_off, const float* wide_on, const float* replay_off,
           const float* replay_on, std::uint32_t vocab) {
    const auto top = [vocab](const float* row) {
      return std::max_element(row, row + vocab) - row;
    };
    ++positions;
    flips_off += top(wide_off) != top(replay_off);
    flips_on += top(wide_on) != top(replay_on);
    for (std::uint32_t i = 0; i < vocab; ++i) {
      const double off = static_cast<double>(wide_off[i]) - replay_off[i];
      const double on = static_cast<double>(wide_on[i]) - replay_on[i];
      const double a = static_cast<double>(wide_on[i]) - wide_off[i];
      const double b = static_cast<double>(replay_on[i]) - replay_off[i];
      gap_off += off * off;
      gap_on += on * on;
      wide_sq += a * a;
      replay_sq += b * b;
      dot += a * b;
    }
  }
  [[nodiscard]] double GapRatio() const { return std::sqrt(gap_on / gap_off); }
  [[nodiscard]] double SizeRatio() const {
    return replay_sq > 0.0 ? std::sqrt(wide_sq / replay_sq) : INFINITY;
  }
  [[nodiscard]] double Cosine() const {
    const double norm = std::sqrt(wide_sq * replay_sq);
    return norm > 0.0 ? dot / norm : 0.0;
  }
  /// Steering may add flips only within three standard deviations of the
  /// counts, and must move both routes by a similar size and direction. The
  /// size and direction are what catch a route that drops the steering: its
  /// extra flips alone can stay within the margin.
  [[nodiscard]] bool FlipsAgree() const {
    const auto on = static_cast<double>(flips_on);
    const auto off = static_cast<double>(flips_off);
    return on - off <= 3.0 * std::sqrt(on + off + 1.0);
  }
  [[nodiscard]] bool Agree() const {
    return positions != 0 && FlipsAgree() && GapRatio() <= 1.5 &&
           Cosine() >= 0.4 && SizeRatio() >= 0.5 && SizeRatio() <= 2.0;
  }
  void Print(const char* name) const {
    std::printf("gate 3 %s: %zu positions, top-token flips off %zu on %zu; "
                "gap on/off %.3f; steering size wide/replay %.3f cosine %.3f\n",
                name, positions, flips_off, flips_on, GapRatio(), SizeRatio(),
                Cosine());
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string vector_path;
  std::string layers;
  std::uint32_t context = 4096;
  std::size_t steps = 8;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      return i + 1 < argc ? argv[++i] : std::string();
    };
    if (arg == "--model") {
      model_path = next();
    } else if (arg == "--projection-vector") {
      vector_path = next();
    } else if (arg == "--projection-layers") {
      layers = next();
    } else if (arg == "--context") {
      context = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (arg == "--steps") {
      steps = std::stoul(next());
    } else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    }
  }
  if (model_path.empty() || vector_path.empty()) {
    std::fprintf(stderr,
                 "usage: projection_gate_test --model M.gguf "
                 "--projection-vector WRITER.gguf [--projection-layers LO-HI] "
                 "[--context N] [--steps N]\n");
    return 2;
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  auto weights = q::ModelWeights::Bind(*reader, &error);
  if (!weights) {
    std::fprintf(stderr, "bind failed: %s\n", error.c_str());
    return 1;
  }
  auto tokenizer =
      gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (!tokenizer) {
    std::fprintf(stderr, "tokenizer failed: %s\n", error.c_str());
    return 1;
  }
  const auto& c = weights->config;
  q::ProjectionVector projection;
  std::string warning;
  if (!q::LoadWriterProjection(vector_path, c.num_layers, c.hidden_size,
                               "qwen4exp", &projection, &error, &warning)) {
    std::fprintf(stderr, "projection vector failed: %s\n", error.c_str());
    return 1;
  }
  if (!warning.empty()) {
    std::fprintf(stderr, "warning: %s\n", warning.c_str());
  }
  if (!q::SelectProjectionLayers(layers, &projection, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  std::printf("projection layers %u..%u\n", projection.first_layer,
              projection.last_layer);

  std::unique_ptr<q::NgramTable> ngram;
  if (c.ple_layer >= 0) {
    const auto& t = weights->ple_table;
    ngram = q::NgramTable::Open(
        reader->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, c.ple_head_dim, t.type, &error);
    if (!ngram) {
      std::fprintf(stderr, "n-gram table failed: %s\n", error.c_str());
      return 1;
    }
  }
  auto device =
      q::rocm::DeviceModel::Upload(*weights, *reader, nullptr, nullptr, &error);
  if (!device) {
    std::fprintf(stderr, "upload failed: %s\n", error.c_str());
    return 1;
  }
  const auto create_executor = [&](const q::ProjectionVector* vector) {
    rocm::Executor::Options options;
    options.ops = &gufo::models::qwen4_35b_a3b::rocm::Ops();
    // One pass covers the long prompt of gates 0c and 3 (wide routes need
    // at least 96 rows).
    options.max_batch = 512;
    options.max_context = context;
    options.max_logit_rows = 512;  // gate 3 reads every position
    options.projection = vector;
    return rocm::Executor::Create(*device, ngram.get(), options, &error);
  };

  const std::string prompt_text =
      "The capital of France is Paris. The largest planet in the solar "
      "system is Jupiter. Water boils at 100 degrees Celsius at sea level.";
  std::vector<std::int32_t> tokens;
  for (auto id : tokenizer->Encode(prompt_text)) {
    tokens.push_back(static_cast<std::int32_t>(id));
  }
  const std::string cont_text =
      " Photosynthesis converts sunlight into chemical energy stored as "
      "glucose inside plant cells.";
  std::vector<std::int32_t> feed;
  for (auto id : tokenizer->Encode(cont_text)) {
    feed.push_back(static_cast<std::int32_t>(id));
  }
  // Long enough for the wide (F16, fused-MoE) prefill routes.
  std::vector<std::int32_t> long_tokens;
  while (long_tokens.size() < 384) {
    long_tokens.insert(long_tokens.end(), tokens.begin(), tokens.end());
  }
  long_tokens.resize(std::min<std::size_t>(long_tokens.size(), 448));
  if (feed.size() > steps) {
    feed.resize(steps);
  }
  // Gates 1b/1c compare the first two decode steps.
  if (feed.size() < 2) {
    std::fprintf(stderr, "--steps must be at least 2\n");
    return 2;
  }
  const auto prefill_with = [&](rocm::Executor& e, rocm::Session& s,
                                bool enabled, std::vector<float>& last_row) {
    s.SetProjectionEnabled(enabled);
    last_row.assign(c.vocab_size, 0.0F);
    return e.Forward(s, tokens, 1, last_row.data(),
                     rocm::Executor::ForwardMode::kPrefill, &error);
  };
  const std::vector<bool> off(feed.size(), false);

  // Gate 0: with the vector loaded but disabled, prefill and captured decode
  // are bitwise identical to an executor that never loaded one. The
  // unloaded executor is released before the gates below allocate theirs.
  std::vector<float> unloaded_last;
  std::vector<float> unloaded_rows;
  std::vector<float> unloaded_long;
  {
    auto unloaded = create_executor(nullptr);
    if (!unloaded) {
      std::fprintf(stderr, "executor failed: %s\n", error.c_str());
      return 1;
    }
    auto s = unloaded->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     context, &error);
    if (!s || !prefill_with(*unloaded, *s, false, unloaded_last)) {
      std::fprintf(stderr, "prefill failed: %s\n", error.c_str());
      return 1;
    }
    unloaded_rows =
        DecodePattern(*unloaded, *s, tokens, feed, off, c.vocab_size, &error);
    auto l = unloaded->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     context, &error);
    unloaded_long.assign(c.vocab_size, 0.0F);
    if (!l || !unloaded->Forward(*l, long_tokens, 1, unloaded_long.data(),
                                 rocm::Executor::ForwardMode::kPrefill,
                                 &error)) {
      std::fprintf(stderr, "long prefill failed: %s\n", error.c_str());
      return 1;
    }
  }
  auto executor = create_executor(&projection);
  if (!executor) {
    std::fprintf(stderr, "executor failed: %s\n", error.c_str());
    return 1;
  }
  const auto prefill = [&](rocm::Session& s, bool enabled,
                           std::vector<float>& last_row) {
    return prefill_with(*executor, s, enabled, last_row);
  };
  {
    std::vector<float> last;
    auto s = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     context, &error);
    if (!s || !prefill(*s, false, last)) {
      std::fprintf(stderr, "prefill failed: %s\n", error.c_str());
      return 1;
    }
    const auto rows =
        DecodePattern(*executor, *s, tokens, feed, off, c.vocab_size, &error);
    Check(SameRows(last, unloaded_last),
          "gate 0a: disabled prefill matches an unloaded executor");
    Check(!rows.empty() && SameRows(rows, unloaded_rows),
          "gate 0b: disabled decode matches an unloaded executor");
  }
  // Gate 0c and gate 3 share the long prompt's wide prefills.
  std::vector<float> long_off(c.vocab_size);
  std::vector<float> long_on(c.vocab_size);
  for (const bool enabled : {false, true}) {
    auto s = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     context, &error);
    s->SetProjectionEnabled(enabled);
    if (!executor->Forward(*s, long_tokens, 1,
                           (enabled ? long_on : long_off).data(),
                           rocm::Executor::ForwardMode::kPrefill, &error)) {
      std::fprintf(stderr, "long prefill failed: %s\n", error.c_str());
      return 1;
    }
  }
  Check(SameRows(long_off, unloaded_long),
        "gate 0c: disabled wide prefill (" +
            std::to_string(long_tokens.size()) +
            " tokens) matches an unloaded executor");
  {
    // Gate 3: every position of each prompt, wide prefill (F16 routes)
    // against the prompt fed one token at a time (decode routes).
    const auto run = [&](const std::vector<std::int32_t>& prompt, bool enabled,
                         bool wide, std::vector<float>& rows) {
      auto s = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                       context, &error);
      if (!s) {
        return false;
      }
      s->SetProjectionEnabled(enabled);
      rows.assign(prompt.size() * c.vocab_size, 0.0F);
      const std::size_t step = wide ? prompt.size() : 1;
      for (std::size_t i = 0; i < prompt.size(); i += step) {
        if (!executor->Forward(
                *s, std::span<const std::int32_t>(&prompt[i], step),
                static_cast<std::uint32_t>(step),
                rows.data() + i * c.vocab_size,
                i == 0 ? rocm::Executor::ForwardMode::kPrefill
                       : rocm::Executor::ForwardMode::kDecode,
                &error)) {
          return false;
        }
      }
      return true;
    };
    std::vector<std::vector<std::int32_t>> prompts = {long_tokens};
    for (const char* text : kRoutePrompts) {
      auto& prompt = prompts.emplace_back();
      for (auto id : tokenizer->Encode(text)) {
        prompt.push_back(static_cast<std::int32_t>(id));
      }
      // Shorter prompts would not take the wide routes.
      if (prompt.size() < 96 || prompt.size() > 512) {
        std::fprintf(stderr, "gate 3 prompt has %zu tokens\n", prompt.size());
        return 1;
      }
    }
    RouteTotals steered;
    // The control replays without steering: a route that drops it must fail.
    RouteTotals dropped;
    for (const auto& prompt : prompts) {
      std::vector<float> wide_off;
      std::vector<float> wide_on;
      std::vector<float> replay_off;
      std::vector<float> replay_on;
      if (!run(prompt, false, true, wide_off) ||
          !run(prompt, true, true, wide_on) ||
          !run(prompt, false, false, replay_off) ||
          !run(prompt, true, false, replay_on)) {
        std::fprintf(stderr, "gate 3 pass failed: %s\n", error.c_str());
        return 1;
      }
      for (std::size_t i = 0; i < prompt.size(); ++i) {
        const std::size_t at = i * c.vocab_size;
        steered.Add(&wide_off[at], &wide_on[at], &replay_off[at],
                    &replay_on[at], c.vocab_size);
        dropped.Add(&wide_off[at], &wide_on[at], &replay_off[at],
                    &replay_off[at], c.vocab_size);
      }
    }
    steered.Print("steered");
    dropped.Print("control");
    Check(steered.Agree(),
          "gate 3: steered wide prefill agrees with a steered replay");
    Check(!dropped.Agree(),
          "gate 3: a replay that drops the steering is rejected");
  }

  // Gate 1: an alternating toggle pattern replays bitwise-identically on a
  // fresh session (deterministic graph replay across projection states) and
  // stays bitwise-identical to an all-off session up to the first enabled
  // step, then diverges.
  {
    const std::vector<bool> pattern = {false, true,  true,  false,
                                       true,  false, false, true};
    std::vector<float> last;
    auto s1 = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      context, &error);
    if (!prefill(*s1, false, last)) {
      std::fprintf(stderr, "prefill failed: %s\n", error.c_str());
      return 1;
    }
    const auto rows1 = DecodePattern(*executor, *s1, tokens, feed, pattern,
                                     c.vocab_size, &error);
    auto s2 = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      context, &error);
    if (!prefill(*s2, false, last)) {
      std::fprintf(stderr, "prefill failed: %s\n", error.c_str());
      return 1;
    }
    const auto rows2 = DecodePattern(*executor, *s2, tokens, feed, pattern,
                                     c.vocab_size, &error);
    Check(!rows1.empty() && SameRows(rows1, rows2),
          "gate 1a: alternating pattern replays bitwise-identically");

    auto s3 = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      context, &error);
    if (!prefill(*s3, false, last)) {
      std::fprintf(stderr, "prefill failed: %s\n", error.c_str());
      return 1;
    }
    const auto rows3 =
        DecodePattern(*executor, *s3, tokens, feed, off, c.vocab_size, &error);
    std::vector<float> prefix1(rows1.begin(),
                               rows1.begin() + static_cast<long>(c.vocab_size));
    std::vector<float> prefix3(rows3.begin(),
                               rows3.begin() + static_cast<long>(c.vocab_size));
    Check(SameRows(prefix1, prefix3),
          "gate 1b: step before the first enabled step matches all-off");
    std::vector<float> on1(rows1.begin() + static_cast<long>(c.vocab_size),
                           rows1.begin() + 2 * static_cast<long>(c.vocab_size));
    std::vector<float> on3(rows3.begin() + static_cast<long>(c.vocab_size),
                           rows3.begin() + 2 * static_cast<long>(c.vocab_size));
    Check(!SameRows(on1, on3), "gate 1c: the first enabled step diverges");
  }

  // Gate 2: multi-session batch decode isolates the per-session projection.
  // For every combination, the batched rows must equal the rows of a session
  // decoding the same tokens alone with the same flag sequence, and two
  // sessions with different flags must disagree from the first step.
  const bool combos[][2] = {
      {false, false}, {true, true}, {false, true}, {true, false}};
  for (const auto& combo : combos) {
    std::vector<float> last;
    auto a = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     context, &error);
    auto b = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     context, &error);
    if (!prefill(*a, combo[0], last) || !prefill(*b, combo[1], last)) {
      std::fprintf(stderr, "prefill failed: %s\n", error.c_str());
      return 1;
    }
    // Isolated references replaying the same flags.
    auto c1 = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      context, &error);
    auto c2 = executor->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      context, &error);
    if (!prefill(*c1, combo[0], last) || !prefill(*c2, combo[1], last)) {
      std::fprintf(stderr, "prefill failed: %s\n", error.c_str());
      return 1;
    }
    const std::size_t flip_at = feed.size() / 2;
    std::vector<bool> pa(feed.size(), combo[0]);
    std::vector<bool> pb(feed.size(), combo[1]);
    pa[flip_at] = !pa[flip_at];
    pb[flip_at] = !pb[flip_at];
    const auto ref_a =
        DecodePattern(*executor, *c1, tokens, feed, pa, c.vocab_size, &error);
    const auto ref_b =
        DecodePattern(*executor, *c2, tokens, feed, pb, c.vocab_size, &error);

    // Batched decode; the middle round flips both flags so a later batch
    // sees flipped states (sequential batches over shared captured graphs).
    std::vector<float> rows(static_cast<std::size_t>(feed.size()) * 2 *
                            c.vocab_size);
    for (std::size_t i = 0; i < feed.size(); ++i) {
      a->SetProjectionEnabled(pa[i]);
      b->SetProjectionEnabled(pb[i]);
      const rocm::Executor::BatchItem items[2] = {
          {a.get(), std::span<const std::int32_t>(&feed[i], 1), false},
          {b.get(), std::span<const std::int32_t>(&feed[i], 1), false}};
      if (!executor->ForwardBatch(items, &error)) {
        std::fprintf(stderr, "batch failed: %s\n", error.c_str());
        return 1;
      }
      if (!executor->SelectBatchLogits(
              0, 2,
              rows.data() + static_cast<std::size_t>(i) * 2 * c.vocab_size,
              &error)) {
        std::fprintf(stderr, "select failed: %s\n", error.c_str());
        return 1;
      }
    }
    const auto label =
        std::string(combo[0] ? "on" : "off") + "/" + (combo[1] ? "on" : "off");
    // Every round's rows must equal an isolated session that replayed the
    // exact same flag sequence, including the flipped round.
    bool a_ok = true;
    bool b_ok = true;
    for (std::size_t i = 0; i < feed.size(); ++i) {
      const float* row_a = rows.data() + (i * 2) * c.vocab_size;
      const float* row_b = rows.data() + (i * 2 + 1) * c.vocab_size;
      a_ok = a_ok &&
             SameRows(std::vector<float>(row_a, row_a + c.vocab_size),
                      std::vector<float>(
                          ref_a.begin() + static_cast<long>(i * c.vocab_size),
                          ref_a.begin() +
                              static_cast<long>((i + 1) * c.vocab_size)));
      b_ok = b_ok &&
             SameRows(std::vector<float>(row_b, row_b + c.vocab_size),
                      std::vector<float>(
                          ref_b.begin() + static_cast<long>(i * c.vocab_size),
                          ref_b.begin() +
                              static_cast<long>((i + 1) * c.vocab_size)));
    }
    Check(a_ok,
          "gate 2 [" + label + "]: session A batched rows match isolated");
    Check(b_ok,
          "gate 2 [" + label + "]: session B batched rows match isolated");
    if (combo[0] != combo[1]) {
      const float* row_a = rows.data();
      const float* row_b = rows.data() + c.vocab_size;
      Check(!SameRows(std::vector<float>(row_a, row_a + c.vocab_size),
                      std::vector<float>(row_b, row_b + c.vocab_size)),
            "gate 2 [" + label + "]: differing flags diverge");
    } else {
      const float* row_a = rows.data();
      const float* row_b = rows.data() + c.vocab_size;
      Check(SameRows(std::vector<float>(row_a, row_a + c.vocab_size),
                     std::vector<float>(row_b, row_b + c.vocab_size)),
            "gate 2 [" + label + "]: equal flags agree");
    }
  }

  if (failures != 0) {
    std::printf("%d projection gate check(s) FAILED\n", failures);
    return 1;
  }
  std::printf("all projection gates passed\n");
  return 0;
}
