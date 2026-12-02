#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_STEERING_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_STEERING_HPP_

// Control-vector steering of the trunk residual. A direction file (llama.cpp
// `controlvector` GGUF, one F32 row per layer) is applied to every
// hyper-connection stream of `res` once per trunk layer, at the layer's
// output boundary: after the FFN-side combine folded that layer into the
// residual, before the next layer's mixer reads it. Project mode removes the
// component along the stored unit direction from each stream,
// `h -= s * (h . v) * v`; add mode is the stock llama.cpp steering,
// `h += s * v`.
//
// Boundary indexing matches the published qwen4exp control-vector hook so a
// file scored against that build behaves the same here: the boundary after
// trunk layer L (0-based) carries the file tensor `direction.L` (1-based
// name), which the generator measured as the stream mean after layer L - 1.
// Boundary 0 (the embedding) has no tensor in the file and is never steered.
//
// Experimental: no compatibility promise.

#include <cstdint>
#include <string>
#include <vector>

#include "gufo/ext/options.hpp"

namespace gufo::models::qwen38_flash_next {

enum class SteeringMode { kProject, kAdd };

/// Provider-options-resolved settings (spelled in extension.json).
struct SteeringOptions {
  std::string path;
  SteeringMode mode{SteeringMode::kProject};
  double scale{1.0};
  /// First and last trunk layer (inclusive) whose output boundary is
  /// steered; valid boundaries are 1 .. num_layers - 1.
  std::uint32_t first_layer{4};
  std::uint32_t last_layer{44};
};

/// A parsed direction file: one row of `hidden` floats per steered boundary,
/// row `boundary - first_layer`. Project mode stores unit directions with a
/// per-boundary scale `user_scale * ||stored||` (1.0 for the published unit
/// files); add mode stores the raw rows with the uniform user scale, matching
/// llama.cpp's `--control-vector-scaled` application order.
struct SteeringVectors {
  std::vector<float> rows;
  std::vector<float> scales;
  SteeringMode mode{SteeringMode::kProject};
  std::uint32_t first_layer{0};
  std::uint32_t last_layer{0};
  std::uint32_t hidden{0};
  /// Lowercase SHA-256 hex of the vector file; part of the cache identity.
  std::string file_sha256;

  /// False when every scale is zero: steering then changes nothing and the
  /// model loads unsteered.
  [[nodiscard]] bool Enabled() const noexcept;
  /// The `steering=` value folded into the continuation identity.
  [[nodiscard]] std::string Description() const;
};

/// Reads the `--control-vector*` provider options; `*present` reports whether
/// steering was requested at all. Defaults match the winning published
/// configuration: project mode, scale 1.0, boundaries 4-44.
bool ParseSteeringOptions(const ext::ParsedOptions& options,
                          SteeringOptions* steering, bool* present,
                          std::string* error);

/// Opens and validates a controlvector GGUF against the model geometry
/// (`hidden` and `layers` from Config). Every steered boundary must have its
/// `direction.L` tensor as a sized F32 vector of `hidden` floats.
bool LoadSteeringVectors(const SteeringOptions& options, std::uint32_t hidden,
                         std::uint32_t layers, SteeringVectors* vectors,
                         std::string* error);

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_STEERING_HPP_
