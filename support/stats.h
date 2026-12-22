#pragma once

#include <vector>

namespace mlc {

// The smallest sample that at least `percent` of the samples do not exceed
// (the nearest-rank method), so the result is always a value that was
// measured. percentile(x, 50) is the median. Throws if `samples` is empty.
double percentile(std::vector<double> samples, double percent);

}  // namespace mlc
