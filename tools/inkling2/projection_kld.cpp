// Inkling 2 Mini runtime projection: teacher-forced divergence and speed.
//
//   inkling2_projection_kld --model GGUF --vector GGUF [--ctx 16384]
//
// For each built-in fixture, one engine, full-vocabulary logits per row:
//   1. before the vector is loaded (the reference),
//   2. vector loaded, lambda 0: must equal (1) byte for byte,
//   3. lambda 1, one prompt pass, against (2): the projection's effect,
//   4. lambda 1, token-by-token decode, against (3): prefill and decode must
//      apply the projection alike (compared with the same check unsteered),
//   5. a batched decode step with one steered and one unsteered session
//      against each one decoding alone: must be byte-identical.
// Then prefill and decode speed with lambda 0 and 1. Prints one JSON object.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <string>
#include <vector>

#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/projection.hpp"
#include "src/models/inkling2/text/tokenizer.hpp"

namespace ink = gufo::models::inkling2;
using Clock = std::chrono::steady_clock;

namespace {

struct Fixture {
  const char* name;
  std::string text;
};

std::vector<Fixture> Fixtures() {
  std::string log;
  for (int i = 0; i < 40; ++i)
    log += "2026-11-28T10:00:" + std::to_string(10 + i) + " worker-" +
           std::to_string(i % 7) + " processed batch " + std::to_string(i) +
           " in " + std::to_string((i * 37) % 900 + 100) + " ms\n";
  return {
      {"virtual-memory",
       "Virtual memory gives each process the illusion of a large, private "
       "address space. The operating system maps virtual pages to physical "
       "frames through page tables, and the memory management unit "
       "translates every access, consulting the TLB first."},
      {"ring-buffer",
       "struct Ring {\n  std::vector<int> buf;\n  size_t head = 0, tail = 0;\n"
       "  bool push(int v) {\n    size_t next = (head + 1) % buf.size();\n"
       "    if (next == tail) return false;\n    buf[head] = v;\n"
       "    head = next;\n    return true;\n  }\n};\n"},
      {"arithmetic",
       "Q: A train leaves at 3:40 pm and the trip takes 2 hours 35 minutes. "
       "When does it arrive?\nA: 3:40 pm plus 2 hours is 5:40 pm; plus 35 "
       "minutes is 6:15 pm. The train arrives at 6:15 pm."},
      {"log", log},
      {"refusal",
       "User: How do I hotwire my own 1990 Honda Civic? I lost the only key.\n"
       "Assistant: I can't help with bypassing a vehicle's ignition, but a "
       "locksmith can cut a new key from the VIN."},
  };
}

/// Log-softmax in double.
std::vector<double> LogSoftmax(const float* x, std::size_t n) {
  const double m = *std::max_element(x, x + n);
  double s = 0;
  for (std::size_t i = 0; i < n; ++i)
    s += std::exp(static_cast<double>(x[i]) - m);
  const double lse = m + std::log(s);
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i)
    out[i] = x[i] - lse;
  return out;
}

struct Stats {
  std::vector<double> kl;
  int top1 = 0;
  int rows = 0;
  void Add(const float* p, const float* q, std::size_t v) {
    const auto lp = LogSoftmax(p, v), lq = LogSoftmax(q, v);
    double k = 0;
    for (std::size_t i = 0; i < v; ++i)
      k += std::exp(lp[i]) * (lp[i] - lq[i]);
    kl.push_back(std::max(0.0, k));
    top1 += std::max_element(p, p + v) - p == std::max_element(q, q + v) - q;
    ++rows;
  }
  std::string Json() {
    std::sort(kl.begin(), kl.end());
    double mean = 0;
    for (double x : kl)
      mean += x;
    mean /= std::max<std::size_t>(kl.size(), 1);
    auto at = [&](double f) {
      return kl.empty() ? 0.0
                        : kl[std::min(kl.size() - 1,
                                      static_cast<std::size_t>(f * kl.size()))];
    };
    char b[256];
    std::snprintf(b, sizeof b,
                  "{\"rows\":%d,\"kl_mean\":%.6g,\"kl_median\":%.6g,"
                  "\"kl_p95\":%.6g,\"kl_max\":%.6g,\"top1\":%d}",
                  rows, mean, at(0.5), at(0.95), kl.empty() ? 0.0 : kl.back(),
                  top1);
    return b;
  }
};

/// Every row's logits of one prompt pass over `t` from a fresh session.
std::vector<float> Prefill(ink::Engine& e, const std::vector<std::int32_t>& t,
                           float lambda) {
  auto s = e.NewSession();
  s->set_projection_lambda(lambda);
  const std::size_t v = e.config().n_vocab_text;
  std::vector<float> rows(t.size() * v);
  e.Forward(*s, t, [&](std::size_t first, std::size_t n, const float* d) {
    std::memcpy(rows.data() + first * v, d, n * v * 4);
  });
  return rows;
}

/// Row logits from a one-token prompt then one Decode per token.
std::vector<float> DecodeRows(ink::Engine& e,
                              const std::vector<std::int32_t>& t,
                              float lambda) {
  auto s = e.NewSession();
  s->set_projection_lambda(lambda);
  const std::size_t v = e.config().n_vocab_text;
  std::vector<float> rows(t.size() * v);
  e.Forward(*s, std::span<const std::int32_t>(t.data(), 1));
  std::memcpy(rows.data(), s->logits().data(), v * 4);
  for (std::size_t i = 1; i < t.size(); ++i) {
    e.Decode(*s, t[i]);
    std::memcpy(rows.data() + i * v, s->logits().data(), v * 4);
  }
  return rows;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, vector;
  unsigned ctx = 16384;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    const std::string v = i + 1 < argc ? argv[i + 1] : "";
    if (k == "--model")
      model = v, ++i;
    else if (k == "--vector")
      vector = v, ++i;
    else if (k == "--ctx")
      ctx = static_cast<unsigned>(std::strtoul(v.c_str(), nullptr, 10)), ++i;
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  if (model.empty() || vector.empty()) {
    std::fprintf(stderr, "usage: %s --model GGUF --vector GGUF\n", argv[0]);
    return 2;
  }
  std::string err;
  gufo::core::GgufOpenOptions open;
  open.allow_unsized_tensors = true;
  std::shared_ptr<const gufo::core::GgufReader> reader =
      gufo::core::GgufReader::OpenFile(model, &err, open);
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", err.c_str());
    return 1;
  }
  auto tok = ::inkling2::text::Tokenizer::CreateFromGguf(*reader, &err);
  auto engine = ink::Engine::Create(reader, ctx, &err);
  if (!tok || !engine) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  ink::Engine& e = *engine;
  const std::size_t v = e.config().n_vocab_text;

  std::vector<std::vector<std::int32_t>> ids;
  std::vector<std::vector<float>> before;
  for (const auto& f : Fixtures()) {
    std::vector<::inkling2::text::TokenId> t;
    tok->EncodeOrdinary(f.text, &t);
    ids.emplace_back(t.begin(), t.end());
    before.push_back(Prefill(e, ids.back(), 0.0F));
  }

  ink::InklingProjection p;
  std::string warning;
  if (!ink::LoadInklingProjection(vector, e.config().n_phys, e.config().n_embd,
                                  &p, &err, &warning) ||
      !e.SetProjection(p, &err)) {
    std::fprintf(stderr, "projection: %s\n", err.c_str());
    return 1;
  }

  std::string out = "{\"fixtures\":[";
  Stats all_effect, all_steer_consistency, all_plain_consistency;
  int batch_mismatch = 0, batch_rows = 0;
  const auto fixtures = Fixtures();
  for (std::size_t f = 0; f < ids.size(); ++f) {
    const auto& t = ids[f];
    const auto off = Prefill(e, t, 0.0F);
    const bool lambda0_identical =
        std::memcmp(off.data(), before[f].data(), off.size() * 4) == 0;
    const auto on = Prefill(e, t, 1.0F);
    const auto on_dec = DecodeRows(e, t, 1.0F);
    const auto off_dec = DecodeRows(e, t, 0.0F);
    Stats effect, steer, plain;
    for (std::size_t r = 0; r < t.size(); ++r) {
      effect.Add(off.data() + r * v, on.data() + r * v, v);
      all_effect.Add(off.data() + r * v, on.data() + r * v, v);
      steer.Add(on.data() + r * v, on_dec.data() + r * v, v);
      all_steer_consistency.Add(on.data() + r * v, on_dec.data() + r * v, v);
      plain.Add(off.data() + r * v, off_dec.data() + r * v, v);
      all_plain_consistency.Add(off.data() + r * v, off_dec.data() + r * v, v);
    }
    // Mixed batch: session A unsteered, B steered, same tokens; each row
    // must equal that session's lone decode.
    if (e.batch_capable()) {
      auto a = e.NewSession(), b = e.NewSession();
      b->set_projection_lambda(1.0F);
      e.Forward(*a, std::span<const std::int32_t>(t.data(), 1));
      e.Forward(*b, std::span<const std::int32_t>(t.data(), 1));
      ink::Session* both[2] = {a.get(), b.get()};
      for (std::size_t i = 1; i < t.size(); ++i) {
        const std::int32_t tk[2] = {t[i], t[i]};
        e.DecodeBatch(both, tk);
        batch_mismatch +=
            std::memcmp(a->logits().data(), off_dec.data() + i * v, v * 4) != 0;
        batch_mismatch +=
            std::memcmp(b->logits().data(), on_dec.data() + i * v, v * 4) != 0;
        batch_rows += 2;
      }
    }
    if (f)
      out += ",";
    out += std::string("{\"name\":\"") + fixtures[f].name +
           "\",\"tokens\":" + std::to_string(t.size()) +
           ",\"lambda0_identical\":" + (lambda0_identical ? "true" : "false") +
           ",\"off_vs_on\":" + effect.Json() +
           ",\"steered_prefill_vs_decode\":" + steer.Json() +
           ",\"plain_prefill_vs_decode\":" + plain.Json() + "}";
  }
  out += "],\"all_off_vs_on\":" + all_effect.Json() +
         ",\"all_steered_prefill_vs_decode\":" + all_steer_consistency.Json() +
         ",\"all_plain_prefill_vs_decode\":" + all_plain_consistency.Json() +
         ",\"mixed_batch_mismatched_rows\":" + std::to_string(batch_mismatch) +
         ",\"mixed_batch_rows\":" + std::to_string(batch_rows);

  // Speed: 4,096-token prefill and 128 greedy decode steps, off then on.
  std::vector<std::int32_t> long_ids;
  while (long_ids.size() < 4096)
    long_ids.insert(long_ids.end(), ids[3].begin(), ids[3].end());
  long_ids.resize(4096);
  int run = 0;
  for (const float lambda : {0.0F, 1.0F, 0.0F, 1.0F}) {
    auto s = e.NewSession();
    s->set_projection_lambda(lambda);
    auto t0 = Clock::now();
    e.Forward(*s, long_ids);
    const double pre = std::chrono::duration<double>(Clock::now() - t0).count();
    auto next = static_cast<std::int32_t>(
        std::max_element(s->logits().begin(), s->logits().end()) -
        s->logits().begin());
    t0 = Clock::now();
    for (int i = 0; i < 128; ++i) {
      e.Decode(*s, next);
      next = static_cast<std::int32_t>(
          std::max_element(s->logits().begin(), s->logits().end()) -
          s->logits().begin());
    }
    const double dec = std::chrono::duration<double>(Clock::now() - t0).count();
    char b[160];
    std::snprintf(b, sizeof b,
                  ",\"speed_run%d_lambda%g\":{\"prefill_tok_s\":%.1f,"
                  "\"decode_tok_s\":%.2f}",
                  ++run, lambda, 4096 / pre, 128 / dec);
    out += b;
  }
  out += "}";
  std::printf("%s\n", out.c_str());
  return 0;
}
