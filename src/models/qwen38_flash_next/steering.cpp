#include "src/models/qwen38_flash_next/steering.hpp"

#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string_view>

#include "gufo/ext/gguf_reader.hpp"
#include "gufo/ext/sha256.hpp"

namespace gufo::models::qwen38_flash_next {
namespace {

bool ParseLayers(std::string_view value, std::uint32_t* first,
                 std::uint32_t* last, std::string* error) {
  const auto dash = value.find('-');
  if (dash == std::string_view::npos || dash == 0 || dash + 1 >= value.size()) {
    if (error)
      *error = "--control-vector-layers wants FIRST-LAST, e.g. 4-44";
    return false;
  }
  const auto parse = [error](std::string_view part, std::uint32_t* out) {
    const auto text = std::string(part);
    char* end = nullptr;
    const auto value = std::strtoul(text.c_str(), &end, 10);
    if (end != text.c_str() + text.size() || value > 0xFFFFU) {
      if (error)
        *error = "--control-vector-layers: not a layer index: " + text;
      return false;
    }
    *out = static_cast<std::uint32_t>(value);
    return true;
  };
  return parse(value.substr(0, dash), first) &&
         parse(value.substr(dash + 1), last);
}

}  // namespace

bool SteeringVectors::Enabled() const noexcept {
  for (const float scale : scales) {
    if (scale != 0.0F)
      return true;
  }
  return false;
}

std::string SteeringVectors::Description() const {
  std::ostringstream text;
  text << (mode == SteeringMode::kProject ? "project" : "add")
       << ",layers=" << first_layer << '-' << last_layer
       << ",vector=" << file_sha256;
  return text.str();
}

bool ParseSteeringOptions(const ext::ParsedOptions& options,
                          SteeringOptions* steering, bool* present,
                          std::string* error) {
  *present = false;
  const std::string* path =
      ext::FindOption<std::string>(options, "--control-vector");
  if (path == nullptr) {
    return true;
  }
  if (path->empty()) {
    if (error)
      *error = "--control-vector needs a controlvector GGUF path";
    return false;
  }
  *present = true;
  steering->path = *path;
  if (const std::string* mode =
          ext::FindOption<std::string>(options, "--control-vector-mode")) {
    if (*mode == "project") {
      steering->mode = SteeringMode::kProject;
    } else if (*mode == "add") {
      steering->mode = SteeringMode::kAdd;
    } else {
      if (error)
        *error = "--control-vector-mode is project or add";
      return false;
    }
  }
  if (const double* scale =
          ext::FindOption<double>(options, "--control-vector-scale")) {
    if (!std::isfinite(*scale) || *scale < 0.0) {
      if (error)
        *error = "--control-vector-scale is a finite non-negative number";
      return false;
    }
    steering->scale = *scale;
  }
  if (const std::string* layers =
          ext::FindOption<std::string>(options, "--control-vector-layers")) {
    if (!ParseLayers(*layers, &steering->first_layer, &steering->last_layer,
                     error))
      return false;
  }
  if (steering->first_layer > steering->last_layer) {
    if (error)
      *error = "--control-vector-layers: first exceeds last";
    return false;
  }
  return true;
}

bool LoadSteeringVectors(const SteeringOptions& options, std::uint32_t hidden,
                         std::uint32_t layers, SteeringVectors* vectors,
                         std::string* error) {
  const auto fail = [&](std::string message) {
    if (error)
      *error = "control vector: " + std::move(message);
    return false;
  };
  if (options.first_layer < 1 || options.last_layer + 1 > layers) {
    return fail("layer boundaries must stay within 1-" +
                std::to_string(layers - 1));
  }
  std::string open_error;
  auto reader = core::GgufReader::OpenFile(options.path, &open_error);
  if (!reader)
    return fail("failed to open " + options.path + ": " + open_error);
  if (reader->GetMetadataString("general.architecture").value_or("") !=
      "controlvector")
    return fail(options.path + " is not a controlvector GGUF");
  const auto hint =
      reader->GetMetadataString("controlvector.model_hint").value_or("");
  if (!hint.empty() && hint != "qwen4exp")
    return fail("control vector targets " + std::string(hint) +
                ", not qwen4exp");
  const auto count =
      reader->GetMetadataUint32("controlvector.layer_count").value_or(0);
  if (count + 1 != layers)
    return fail("control vector covers " + std::to_string(count) +
                " boundaries, this model has " + std::to_string(layers - 1));
  if (reader->FirstUnsizedTensor() != nullptr)
    return fail("control vector tensor storage is not readable");

  vectors->rows.assign(
      std::size_t{options.last_layer - options.first_layer + 1} * hidden, 0.0F);
  vectors->scales.resize(options.last_layer - options.first_layer + 1, 0.0F);
  vectors->mode = options.mode;
  vectors->first_layer = options.first_layer;
  vectors->last_layer = options.last_layer;
  vectors->hidden = hidden;
  for (std::uint32_t boundary = options.first_layer;
       boundary <= options.last_layer; ++boundary) {
    const auto name = "direction." + std::to_string(boundary);
    const auto* tensor = reader->FindTensor(name);
    if (tensor == nullptr)
      return fail("missing " + name);
    if (tensor->type != core::GgmlType::kF32 ||
        tensor->dimensions.size() != 1 || tensor->dimensions[0] != hidden)
      return fail(name + " is not an F32 vector of " + std::to_string(hidden) +
                  " floats");
    const float* source = static_cast<const float*>(tensor->data);
    float* row =
        &vectors->rows[std::size_t{boundary - options.first_layer} * hidden];
    double norm = 0.0;
    for (std::uint32_t d = 0; d < hidden; ++d) {
      row[d] = source[d];
      norm += static_cast<double>(source[d]) * static_cast<double>(source[d]);
    }
    norm = std::sqrt(norm);
    if (!std::isfinite(norm))
      return fail(name + " holds a non-finite value");
    if (options.mode == SteeringMode::kProject) {
      if (norm > 0.0) {
        for (std::uint32_t d = 0; d < hidden; ++d)
          row[d] = static_cast<float>(source[d] / norm);
      }
      vectors->scales[boundary - options.first_layer] =
          static_cast<float>(options.scale * norm);
    } else {
      vectors->scales[boundary - options.first_layer] =
          static_cast<float>(options.scale);
    }
  }
  vectors->file_sha256 = crypto::Sha256FileHex(options.path);
  return true;
}

}  // namespace gufo::models::qwen38_flash_next
