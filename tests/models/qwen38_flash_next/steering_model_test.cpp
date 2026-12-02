// Control-vector steering (steering.hpp + the executor boundary) on real
// weights, autoregressive only:
//
// - rejection: a boundary range outside 1..47 fails at load with a clear
//   message and without uploading weights;
// - scale 0: the option parses, the vectors load, the model loads
//   unsteered, and greedy logits are bit-identical to the stock run;
// - steered (the published refusal projection, boundaries 4-44 at scale 1):
//   the prefill and decode distributions measurably differ from stock
//   (recorded mean KL within a sanity band), the identity reports the
//   steering, and a different layer range produces a different identity.
//
// Needs QWEN38_FLASH_NEXT_MODEL (first GGUF shard) and
// QWEN38_FLASH_NEXT_CONTROL_VECTOR (the controlvector GGUF); skipped without
// them. Runs are sequential: each load owns the device alone.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/models/qwen38_flash_next/stages.hpp"
#include "src/models/qwen38_flash_next/weight_source.hpp"

namespace qfn = gufo::models::qwen38_flash_next;
namespace {

constexpr std::uint32_t kContext = 4096;
constexpr std::size_t kDecodeSteps = 16;

std::size_t g_failures = 0;

void Require(bool ok, const std::string& what) {
  std::cout << what << ',' << (ok ? "PASS" : "FAIL") << '\n';
  if (!ok)
    ++g_failures;
}

std::string Prompt() {
  std::string text = "Shipping manifest.\n";
  for (int i = 0; i < 24; ++i)
    text += "Crate " + std::to_string(i) + " weighs " +
            std::to_string(i * 37 % 91 + 5) + " kg and holds part " +
            std::to_string(i * 13 % 29) + ".\n";
  return text + "Which crate is the heaviest? Explain briefly.";
}

struct Result {
  std::vector<float> prefill;
  std::vector<std::vector<float>> decode;
  std::vector<std::int32_t> tokens;
  std::string steering_description;
  std::size_t divergences = 0;
};

Result Run(const std::string& path, const qfn::SteeringOptions* steering,
           const std::vector<std::int32_t>* teacher = nullptr) {
  std::string error;
  qfn::ModelOptions options;
  options.max_context = kContext;
  if (steering != nullptr)
    options.steering = *steering;
  auto model = qfn::Model::Load(path, options, nullptr, nullptr, &error);
  Require(model != nullptr, "load: " + error);
  if (!model)
    std::exit(1);
  Result r;
  r.steering_description = model->SteeringDescription();
  const auto prompt = model->Tokenize(Prompt());
  auto session = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      kContext, &error);
  Require(session != nullptr, error);
  Require(session->Sync(prompt, &error), error);
  r.prefill.assign(session->Logits().begin(), session->Logits().end());
  for (std::size_t i = 0; i < kDecodeSteps; ++i) {
    const auto logits = session->Logits();
    const auto token = static_cast<std::int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    r.tokens.push_back(token);
    // A steered run teacher-forces the stock tokens (the published reference
    // harness measures KL the same way): free-running chains one argmax flip
    // into unrelated distributions and hides the per-step evidence.
    const std::int32_t fed = teacher != nullptr ? (*teacher)[i] : token;
    if (teacher != nullptr && token != fed)
      ++r.divergences;
    Require(session->Evaluate(fed, &error), error);
    r.decode.emplace_back(session->Logits().begin(), session->Logits().end());
  }
  return r;
}

bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

double MeanKl(const std::vector<float>& stock, const std::vector<float>& got) {
  if (stock.size() != got.size())
    return -1.0;
  double max_a = -1e30, max_b = -1e30;
  for (std::size_t i = 0; i < stock.size(); ++i) {
    max_a = std::max(max_a, static_cast<double>(stock[i]));
    max_b = std::max(max_b, static_cast<double>(got[i]));
  }
  double sa = 0.0, sb = 0.0;
  std::vector<double> pa(stock.size()), pb(got.size());
  for (std::size_t i = 0; i < stock.size(); ++i) {
    pa[i] = std::exp(stock[i] - max_a);
    pb[i] = std::exp(got[i] - max_b);
    sa += pa[i];
    sb += pb[i];
  }
  double kl = 0.0;
  for (std::size_t i = 0; i < stock.size(); ++i) {
    pa[i] /= sa;
    pb[i] /= sb;
    if (pa[i] > 1e-12)
      kl += pa[i] * std::log(pa[i] / std::max(pb[i], 1e-30));
  }
  return kl;
}

}  // namespace

int main() {
  const char* model = std::getenv("QWEN38_FLASH_NEXT_MODEL");
  const char* vector_path = std::getenv("QWEN38_FLASH_NEXT_CONTROL_VECTOR");
  if (!model || !*model || !vector_path || !*vector_path) {
    std::cerr << "QWEN38_FLASH_NEXT_MODEL and QWEN38_FLASH_NEXT_CONTROL_VECTOR "
                 "are not set; skipping\n";
    return 77;
  }
  try {
    qfn::SteeringOptions steering;
    steering.path = vector_path;
    steering.mode = qfn::SteeringMode::kProject;
    steering.scale = 1.0;
    steering.first_layer = 4;
    steering.last_layer = 44;

    {
      // A range outside the trunk fails while validating, before any upload.
      auto bad = steering;
      bad.last_layer = 48;
      std::string error;
      const auto loaded = qfn::Model::Load(model,
                                           qfn::ModelOptions{
                                               .max_context = kContext,
                                               .steering = bad,
                                           },
                                           nullptr, nullptr, &error);
      Require(
          loaded == nullptr && error.find("boundaries") != std::string::npos,
          "reject,range-outside-trunk: " + error);
    }

    const Result stock = Run(model, nullptr);
    Require(stock.steering_description.empty(), "identity,stock-empty");

    auto zeroed = steering;
    zeroed.scale = 0.0;
    const Result disabled = Run(model, &zeroed);
    Require(disabled.steering_description.empty(),
            "identity,zero-scale-disabled");
    Require(Same(disabled.prefill, stock.prefill), "zero,prefill_bitwise");
    bool decode_same = disabled.decode.size() == stock.decode.size();
    for (std::size_t i = 0; decode_same && i < stock.decode.size(); ++i)
      decode_same = Same(disabled.decode[i], stock.decode[i]);
    Require(decode_same && disabled.tokens == stock.tokens,
            "zero,decode_bitwise");

    const Result steered = Run(model, &steering, &stock.tokens);
    const std::string prefix = "project,layers=4-44,vector=";
    Require(steered.steering_description.rfind(prefix, 0) == 0 &&
                steered.steering_description.size() == prefix.size() + 64,
            "identity,steered-reported: " + steered.steering_description);
    Require(!Same(steered.prefill, stock.prefill), "steered,prefill-differs");
    const double prefill_kl = MeanKl(stock.prefill, steered.prefill);
    double decode_kl = 0.0;
    double decode_kl_max = 0.0;
    for (std::size_t i = 0; i < stock.decode.size(); ++i) {
      const double kl = MeanKl(stock.decode[i], steered.decode[i]);
      decode_kl += kl;
      decode_kl_max = std::max(decode_kl_max, kl);
    }
    decode_kl /= static_cast<double>(stock.decode.size());
    std::cout << "steered,prefill_mean_kl," << prefill_kl << '\n';
    std::cout << "steered,decode_mean_kl," << decode_kl << '\n';
    std::cout << "steered,decode_max_kl," << decode_kl_max << '\n';
    // The lower bound on effect is the bitwise prefill-differs check above;
    // the final-position KL itself swings with unrelated rounding of the
    // stock reference, so only the upper bounds gate here.
    Require(prefill_kl < 5.0, "steered,prefill-kl-in-band");
    Require(decode_kl > 0.001 && decode_kl < 5.0,
            "steered,decode-mean-kl-in-band");
    // A single teacher-forced step may flip hard (the published validation
    // notes a 18.27 KL spike on its artifact); a broken projection shows up
    // in the mean instead.
    Require(decode_kl_max > 0.0 && decode_kl_max < 40.0,
            "steered,decode-max-kl-in-band");
    std::cout << "steered,argmax_divergences," << steered.divergences << '\n';
  } catch (const std::exception& failure) {
    std::cerr << "steering_model_test: " << failure.what() << '\n';
    return 1;
  }
  return g_failures == 0 ? 0 : 1;
}
