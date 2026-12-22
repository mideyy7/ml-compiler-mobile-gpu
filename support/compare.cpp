#include "support/compare.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mlc {

Comparison compare(std::span<const float> actual, std::span<const float> expected,
                   Limits limits) {
  if (actual.size() != expected.size()) {
    throw std::invalid_argument("cannot compare results of different lengths");
  }
  Comparison result;
  result.count = actual.size();
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double wanted = expected[i];
    const double error = std::abs(actual[i] - wanted);
    // Written so that NaN counts as a failure.
    if (!(error <= limits.absolute + limits.relative * std::abs(wanted))) ++result.failures;
    if (std::isnan(error)) continue;
    result.maxAbsolute = std::max(result.maxAbsolute, error);
    if (std::abs(wanted) > limits.absolute) {
      result.maxRelative = std::max(result.maxRelative, error / std::abs(wanted));
    }
  }
  return result;
}

}  // namespace mlc
