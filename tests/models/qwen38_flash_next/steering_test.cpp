// steering.hpp: the --control-vector* option parsing and the controlvector
// GGUF loader (validation, unit normalization, the boundary -> direction.L
// mapping, the identity description). A minimal GGUF v3 writer builds the
// fixtures; the optional QWEN38_FLASH_NEXT_CONTROL_VECTOR file (the published
// qwen4exp refusal projection) is checked for the geometry the loader
// promises about it.

#include "src/models/qwen38_flash_next/steering.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "gufo/ext/options.hpp"
#include "gufo/ext/sha256.hpp"

namespace qfn = gufo::models::qwen38_flash_next;
namespace {

std::size_t g_failures = 0;

void Require(bool ok, const std::string& what) {
  std::cout << what << ',' << (ok ? "PASS" : "FAIL") << '\n';
  if (!ok)
    ++g_failures;
}

void PutU16(std::vector<char>& b, std::uint16_t v) {
  b.push_back(static_cast<char>(v & 0xFF));
  b.push_back(static_cast<char>((v >> 8) & 0xFF));
}

void PutU32(std::vector<char>& b, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    b.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

void PutU64(std::vector<char>& b, std::uint64_t v) {
  for (int i = 0; i < 8; ++i)
    b.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

void PutString(std::vector<char>& b, std::string_view s) {
  PutU64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}

void PutKvString(std::vector<char>& b, std::string_view key,
                 std::string_view value) {
  PutString(b, key);
  PutU32(b, 8);
  PutString(b, value);
}

void PutKvU32(std::vector<char>& b, std::string_view key, std::uint32_t value) {
  PutString(b, key);
  PutU32(b, 4);
  PutU32(b, value);
}

/// One F32 row per `direction.N` ([dim]); `f16` and `dim2` produce tensors
/// the loader must reject on type and shape respectively.
std::vector<char> Fixture(std::uint32_t count, std::uint32_t dim, bool f16,
                          std::uint32_t dims,
                          std::string arch = "controlvector",
                          std::string hint = "qwen4exp") {
  std::vector<std::pair<std::string, std::vector<float>>> rows;
  for (std::uint32_t n = 1; n <= count; ++n) {
    std::vector<float> row(dim * dims);
    for (std::size_t d = 0; d < row.size(); ++d)
      row[d] = static_cast<float>(n) + 0.25F * static_cast<float>(d);
    rows.emplace_back("direction." + std::to_string(n), std::move(row));
  }
  std::vector<char> b;
  b.insert(b.end(), {'G', 'G', 'U', 'F'});
  PutU32(b, 3);
  PutU64(b, rows.size());
  PutU64(b, 3);
  PutKvString(b, "general.architecture", arch);
  PutKvString(b, "controlvector.model_hint", hint);
  PutKvU32(b, "controlvector.layer_count", count);
  const std::size_t element = f16 ? 2 : 4;
  std::uint64_t offset = 0;
  std::vector<std::uint64_t> offsets;
  for (const auto& [name, row] : rows) {
    offsets.push_back(offset);
    offset += (row.size() * element + 31) / 32 * 32;
  }
  for (std::size_t i = 0; i < rows.size(); ++i) {
    PutString(b, rows[i].first);
    PutU32(b, 1);
    PutU64(b, dim * dims);
    PutU32(b, f16 ? 1 : 0);  // F16 / F32
    PutU64(b, offsets[i]);
  }
  for (std::size_t i = 0; i < rows.size(); ++i) {
    while (b.size() % 32 != 0)
      b.push_back('\0');
    for (const float v : rows[i].second) {
      if (f16) {
        PutU16(b, 0x3C00);  // 1.0h; values never read, shape must be right
      } else {
        PutU32(b, std::bit_cast<std::uint32_t>(v));
      }
    }
  }
  return b;
}

std::filesystem::path Write(const std::vector<char>& bytes,
                            const std::string& name) {
  static std::uint32_t seq = 0;
  const auto path =
      std::filesystem::temp_directory_path() /
      ("gufo-steering-test-" + std::to_string(seq++) + "-" + name + ".gguf");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  out.close();
  return path;
}

qfn::SteeringOptions Options(const std::string& path, qfn::SteeringMode mode,
                             double scale, std::uint32_t first,
                             std::uint32_t last) {
  qfn::SteeringOptions o;
  o.path = path;
  o.mode = mode;
  o.scale = scale;
  o.first_layer = first;
  o.last_layer = last;
  return o;
}

constexpr std::uint32_t kDim = 8;
constexpr std::uint32_t kLayers = 5;  // boundaries 1..4 exist in the fixture

double Norm(const float* v, std::uint32_t n) {
  double sum = 0.0;
  for (std::uint32_t d = 0; d < n; ++d)
    sum += static_cast<double>(v[d]) * static_cast<double>(v[d]);
  return std::sqrt(sum);
}

void ParseCases() {
  qfn::SteeringOptions o;
  bool present = true;
  std::string error;
  Require(qfn::ParseSteeringOptions({}, &o, &present, &error) && !present,
          "parse,absent");
  o = {};
  present = false;
  error.clear();
  Require(
      qfn::ParseSteeringOptions({{"--control-vector", std::string{"/v.gguf"}}},
                                &o, &present, &error) &&
          present && o.path == "/v.gguf" &&
          o.mode == qfn::SteeringMode::kProject && o.scale == 1.0 &&
          o.first_layer == 4 && o.last_layer == 44,
      "parse,defaults");
  o = {};
  error.clear();
  Require(qfn::ParseSteeringOptions(
              {{"--control-vector", std::string{"/v.gguf"}},
               {"--control-vector-mode", std::string{"add"}},
               {"--control-vector-scale", 0.1},
               {"--control-vector-layers", std::string{"16-32"}}},
              &o, &present, &error) &&
              o.mode == qfn::SteeringMode::kAdd && o.scale == 0.1 &&
              o.first_layer == 16 && o.last_layer == 32,
          "parse,add-recipe");
  for (const std::string bad : {std::string{"rotate"}, std::string{""}}) {
    o = {};
    error.clear();
    Require(!qfn::ParseSteeringOptions(
                {{"--control-vector", std::string{"/v.gguf"}},
                 {"--control-vector-mode", bad}},
                &o, &present, &error),
            "parse,mode-invalid");
  }
  o = {};
  error.clear();
  Require(
      !qfn::ParseSteeringOptions({{"--control-vector", std::string{"/v.gguf"}},
                                  {"--control-vector-scale", -0.5}},
                                 &o, &present, &error),
      "parse,negative-scale");
  Require(!qfn::ParseSteeringOptions(
              {{"--control-vector", std::string{"/v.gguf"}},
               {"--control-vector-layers", std::string{"16"}}},
              &o, &present, &error),
          "parse,layers-no-dash");
  Require(!qfn::ParseSteeringOptions(
              {{"--control-vector", std::string{"/v.gguf"}},
               {"--control-vector-layers", std::string{"40-4"}}},
              &o, &present, &error),
          "parse,layers-reversed");
  o = {};
  error.clear();
  Require(!qfn::ParseSteeringOptions({{"--control-vector", std::string{}}}, &o,
                                     &present, &error),
          "parse,empty-path");
}

void LoadCases() {
  const auto good = Write(Fixture(4, kDim, false, 1), "good");
  std::string error;
  {
    qfn::SteeringVectors v;
    Require(qfn::LoadSteeringVectors(
                Options(good.string(), qfn::SteeringMode::kProject, 1.0, 1, 4),
                kDim, kLayers, &v, &error),
            "load,project-ok: " + error);
    Require(v.rows.size() == 4 * kDim && v.scales.size() == 4 &&
                v.first_layer == 1 && v.last_layer == 4,
            "load,extent");
    bool unit = true;
    bool mapped = true;
    for (std::uint32_t boundary = 1; boundary <= 4; ++boundary) {
      const float* row = &v.rows[static_cast<std::size_t>(boundary - 1) * kDim];
      unit = unit && std::fabs(Norm(row, kDim) - 1.0) < 1e-5;
      // Boundary L carries the file tensor direction.L, unit-normalized, and
      // the project scale is the vector's stored norm at the user scale.
      double expect_norm = 0.0;
      for (std::uint32_t d = 0; d < kDim; ++d) {
        const double raw =
            static_cast<double>(boundary) + 0.25 * static_cast<double>(d);
        expect_norm += raw * raw;
      }
      expect_norm = std::sqrt(expect_norm);
      const double last_raw =
          static_cast<double>(boundary) + 0.25 * static_cast<double>(kDim - 1);
      mapped = mapped &&
               std::fabs(v.scales[boundary - 1] -
                         static_cast<float>(expect_norm)) < 1e-4F &&
               std::fabs(static_cast<double>(row[kDim - 1]) *
                             static_cast<double>(v.scales[boundary - 1]) -
                         last_raw) < 1e-3;
    }
    Require(unit, "load,unit-rows");
    Require(mapped, "load,boundary-maps-direction-N");
    Require(v.file_sha256.size() == 64, "load,sha256");
    std::ifstream in(good, std::ios::binary);
    const std::vector<char> raw{std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>()};
    const std::vector<std::uint8_t> bytes(raw.begin(), raw.end());
    Require(v.file_sha256 == gufo::crypto::Sha256Hex(bytes), "load,sha-value");
    Require(v.Enabled(), "load,enabled");
    const std::string description = v.Description();
    Require(description == "project,layers=1-4,vector=" + v.file_sha256,
            "load,description");
  }
  {
    qfn::SteeringVectors v;
    Require(qfn::LoadSteeringVectors(
                Options(good.string(), qfn::SteeringMode::kAdd, 0.5, 2, 3),
                kDim, kLayers, &v, &error),
            "load,add-ok: " + error);
    bool raw_rows = true;
    for (std::uint32_t boundary = 2; boundary <= 3; ++boundary) {
      const float* row = &v.rows[static_cast<std::size_t>(boundary - 2) * kDim];
      for (std::uint32_t d = 0; d < kDim && raw_rows; ++d)
        raw_rows = row[d] ==
                   static_cast<float>(boundary) + 0.25F * static_cast<float>(d);
    }
    Require(raw_rows && v.scales.size() == 2 && v.scales[0] == 0.5F &&
                v.scales[1] == 0.5F,
            "load,add-raw-rows-uniform-scale");
    Require(v.Description().rfind("add,layers=2-3,vector=", 0) == 0,
            "load,add-description");
  }
  {
    qfn::SteeringVectors v;
    error.clear();
    Require(qfn::LoadSteeringVectors(
                Options(good.string(), qfn::SteeringMode::kProject, 0.0, 1, 4),
                kDim, kLayers, &v, &error) &&
                !v.Enabled(),
            "load,zero-scale-disabled");
  }
  const auto reject = [&](const std::vector<char>& bytes,
                          const std::string& name, std::uint32_t first,
                          std::uint32_t last, std::uint32_t layers) {
    const auto path = Write(bytes, name);
    qfn::SteeringVectors v;
    error.clear();
    const bool ok = qfn::LoadSteeringVectors(
        Options(path.string(), qfn::SteeringMode::kProject, 1.0, first, last),
        kDim, layers, &v, &error);
    Require(!ok, "reject," + name + (error.empty() ? "" : ": " + error));
    std::filesystem::remove(path);
  };
  reject(Fixture(4, kDim, false, 1, "llama"), "architecture", 1, 4, kLayers);
  reject(Fixture(4, kDim, false, 1, "controlvector", "deepseek"), "hint", 1, 4,
         kLayers);
  reject(Fixture(2, kDim, false, 1), "layer-count", 1, 4, kLayers);
  reject(Fixture(4, kDim, true, 1), "f16", 1, 4, kLayers);
  reject(Fixture(4, kDim, false, 2), "wrong-shape", 1, 4, kLayers);
  reject(Fixture(4, kDim, false, 1), "boundary-zero", 0, 4, kLayers);
  reject(Fixture(4, kDim, false, 1), "boundary-past-last", 1, 5, kLayers);
  {
    qfn::SteeringVectors v;
    error.clear();
    Require(!qfn::LoadSteeringVectors(
                Options("/nonexistent/control.gguf",
                        qfn::SteeringMode::kProject, 1.0, 1, 4),
                kDim, kLayers, &v, &error),
            "reject,missing-file");
  }
  std::filesystem::remove(good);
}

void PublishedCase() {
  const char* path = std::getenv("QWEN38_FLASH_NEXT_CONTROL_VECTOR");
  if (!path || !*path) {
    std::cout << "published,skipped\n";
    return;
  }
  qfn::SteeringVectors v;
  std::string error;
  // The published qwen4exp refusal projection: hidden 2560, 48 trunk layers,
  // unit rows, the card's winning boundaries 4-44 at scale 1.
  Require(qfn::LoadSteeringVectors(
              Options(path, qfn::SteeringMode::kProject, 1.0, 4, 44), 2560, 48,
              &v, &error),
          "published,load: " + error);
  bool unit = true;
  for (std::uint32_t boundary = 4; boundary <= 44 && unit; ++boundary) {
    const double norm =
        Norm(&v.rows[static_cast<std::size_t>(boundary - 4) * 2560], 2560);
    unit = std::fabs(norm - 1.0) < 1e-3 &&
           std::fabs(v.scales[boundary - 4] - 1.0) < 1e-3;
  }
  Require(unit, "published,unit-rows-scale-one");
  std::cout << "published,sha256," << v.file_sha256 << '\n';
}

}  // namespace

int main() {
  ParseCases();
  LoadCases();
  PublishedCase();
  if (g_failures != 0) {
    std::cerr << g_failures << " steering test(s) failed\n";
    return 1;
  }
  return 0;
}
