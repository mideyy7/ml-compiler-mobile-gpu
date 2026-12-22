#pragma once

#include <cstddef>
#include <span>

namespace mlc {

// How far our results may be from PyTorch's. An element passes if
//   |actual - expected| <= absolute + relative * |expected|
//
// These were chosen before any GPU result was seen, and are not to be loosened
// to make a failing test pass. A 32-bit float carries about 1e-7 of relative
// error per operation. The relative limit leaves room for that error to add up
// over the few thousand terms of a large MatMul.
struct Limits {
  double absolute = 1e-5;
  double relative = 1e-4;
};

// For the final scores of the full Gemma model only. After 18 layers, two
// correct PyTorch versions of it already differ by up to 4e-4, so the limits
// above would test PyTorch's rounding instead of ours. Also fixed before any GPU
// result was seen. The closest call between two tokens in our prompts is 0.054.
inline constexpr Limits kGemmaScoreLimits = {1e-3, 1e-4};

struct Comparison {
  std::size_t count = 0;
  std::size_t failures = 0;    // Elements outside the limits, or not finite.
  double maxAbsolute = 0;
  double maxRelative = 0;      // Only over elements larger than the absolute limit.

  bool passed() const { return count > 0 && failures == 0; }
};

// Throws if the two differ in length.
Comparison compare(std::span<const float> actual, std::span<const float> expected,
                   Limits limits = {});

}  // namespace mlc
