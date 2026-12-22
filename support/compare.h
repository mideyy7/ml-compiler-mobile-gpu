#pragma once

#include <cstddef>
#include <span>

namespace mlc {

// How far our results may be from PyTorch's. An element passes if
//   |actual - expected| <= kAbsoluteLimit + kRelativeLimit * |expected|
//
// These were chosen before any GPU result was seen, and are not to be loosened
// to make a failing test pass. A 32-bit float carries about 1e-7 of relative
// error per operation. The relative limit leaves room for that error to add up
// over the few thousand terms of a large MatMul.
inline constexpr double kAbsoluteLimit = 1e-5;
inline constexpr double kRelativeLimit = 1e-4;

struct Comparison {
  std::size_t count = 0;
  std::size_t failures = 0;    // Elements outside the limits, or not finite.
  double maxAbsolute = 0;
  double maxRelative = 0;      // Only over elements larger than kAbsoluteLimit.

  bool passed() const { return count > 0 && failures == 0; }
};

// Throws if the two differ in length.
Comparison compare(std::span<const float> actual, std::span<const float> expected);

}  // namespace mlc
