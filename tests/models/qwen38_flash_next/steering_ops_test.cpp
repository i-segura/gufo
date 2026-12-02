// HcSteer (kernels.hpp): the control-vector kernel applied to the four
// hyper-connection streams. CPU reference in double for project and add,
// and bit-exactness of a zero-scale project launch (the model never launches
// it; the kernel must not perturb the residual).

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace qfn = gufo::models::qwen38_flash_next::rocm;
namespace {

constexpr std::uint32_t kTokens = 3;
constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kHidden = 2560;

std::size_t g_failures = 0;

void Require(bool ok, const std::string& what) {
  std::cout << what << ',' << (ok ? "PASS" : "FAIL") << '\n';
  if (!ok)
    ++g_failures;
}

float Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::cerr << what << ": " << hipGetErrorString(status) << '\n';
    std::exit(1);
  }
  return 0.0F;
}

float Value(std::uint32_t i) {
  // Deterministic, well-conditioned rows in [-2, 2].
  const std::uint32_t x = i * 2654435761U + 12345U;
  return static_cast<float>(static_cast<int>(x % 4001U) - 2000) / 1000.0F;
}

}  // namespace

int main() {
  const std::size_t count =
      static_cast<std::size_t>(kTokens) * kStreams * kHidden;
  std::vector<float> host(count);
  for (std::size_t i = 0; i < count; ++i)
    host[i] = Value(static_cast<std::uint32_t>(i));
  std::vector<float> v(kHidden);
  double norm = 0.0;
  for (std::uint32_t d = 0; d < kHidden; ++d) {
    v[d] = Value(d * 7919U + 3U);
    norm += static_cast<double>(v[d]) * v[d];
  }
  norm = std::sqrt(norm);
  for (auto& x : v)
    x = static_cast<float>(x / norm);  // unit, like the loaded rows

  float* res = nullptr;
  float* d_v = nullptr;
  Check(hipMalloc(&res, count * sizeof(float)), "malloc res");
  Check(hipMalloc(&d_v, kHidden * sizeof(float)), "malloc v");
  Check(
      hipMemcpy(res, host.data(), count * sizeof(float), hipMemcpyHostToDevice),
      "upload res");
  Check(
      hipMemcpy(d_v, v.data(), kHidden * sizeof(float), hipMemcpyHostToDevice),
      "upload v");

  const auto copy_back = [&](std::vector<float>& out) {
    Check(hipMemcpy(out.data(), res, count * sizeof(float),
                    hipMemcpyDeviceToHost),
          "download");
  };

  // project, scale 0.7: every stream loses its component along v.
  {
    const float scale = 0.7F;
    qfn::HcSteer(res, d_v, scale, kTokens, kHidden, kStreams, true, nullptr);
    Check(hipGetLastError(), "project launch");
    Check(hipDeviceSynchronize(), "project sync");
    std::vector<float> out(count);
    copy_back(out);
    double worst = 0.0;
    bool orthogonal = true;
    for (std::uint32_t token = 0; token < kTokens; ++token) {
      for (std::uint32_t stream = 0; stream < kStreams; ++stream) {
        const std::size_t base =
            (static_cast<std::size_t>(token) * kStreams + stream) * kHidden;
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kHidden; ++d)
          dot += static_cast<double>(host[base + d]) * v[d];
        double post = 0.0;
        double magnitude = 0.0;
        for (std::uint32_t d = 0; d < kHidden; ++d) {
          const double want = static_cast<double>(host[base + d]) -
                              static_cast<double>(scale) * dot * v[d];
          worst = std::max(worst, std::fabs(want - out[base + d]));
          post += static_cast<double>(out[base + d]) * v[d];
          magnitude += static_cast<double>(out[base + d]) * out[base + d];
        }
        // The projection leaves (1 - scale) * dot along v; only scale 1 is
        // fully orthogonal.
        const double expected_post = (1.0 - static_cast<double>(scale)) * dot;
        if (std::fabs(post - expected_post) >
            1e-3 * std::sqrt(magnitude))
          orthogonal = false;
      }
    }
    std::cout << "project,max_difference," << worst << '\n';
    Require(worst < 1e-2, "project-matches-double-reference");
    Require(orthogonal, "project-removes-component");
  }
  // add, scale 1.5: every stream gains scale * v (on top of the projected
  // rows left above).
  {
    const float scale = 1.5F;
    std::vector<float> before(count);
    copy_back(before);
    qfn::HcSteer(res, d_v, scale, kTokens, kHidden, kStreams, false, nullptr);
    Check(hipGetLastError(), "add launch");
    Check(hipDeviceSynchronize(), "add sync");
    std::vector<float> out(count);
    copy_back(out);
    double worst = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t d = static_cast<std::uint32_t>(i % kHidden);
      const double want =
          static_cast<double>(before[i]) + static_cast<double>(scale) * v[d];
      worst = std::max(worst, std::fabs(want - out[i]));
    }
    std::cout << "add,max_difference," << worst << '\n';
    Require(worst < 1e-2, "add-matches-double-reference");
  }
  // project at scale 0 leaves every bit (the model skips the launch; the
  // kernel itself must also be a no-op on finite rows).
  {
    std::vector<float> before(count);
    copy_back(before);
    qfn::HcSteer(res, d_v, 0.0F, kTokens, kHidden, kStreams, true, nullptr);
    Check(hipGetLastError(), "zero launch");
    Check(hipDeviceSynchronize(), "zero sync");
    std::vector<float> out(count);
    copy_back(out);
    Require(out == before, "project-scale-zero-bitwise");
  }
  (void)hipFree(res);
  (void)hipFree(d_v);
  if (g_failures != 0) {
    std::cerr << g_failures << " steering kernel test(s) failed\n";
    return 1;
  }
  return 0;
}
