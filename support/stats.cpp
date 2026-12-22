#include "support/stats.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mlc {

double percentile(std::vector<double> samples, double percent) {
  if (samples.empty()) throw std::invalid_argument("no samples to summarise");
  if (!(percent > 0 && percent <= 100)) throw std::invalid_argument("percent is out of range");
  const auto count = static_cast<double>(samples.size());
  const auto rank = static_cast<std::ptrdiff_t>(std::ceil(percent / 100 * count));
  const auto wanted = samples.begin() + (rank - 1);
  std::nth_element(samples.begin(), wanted, samples.end());
  return *wanted;
}

}  // namespace mlc
