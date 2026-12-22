#include "support/stats.h"

#include "test.h"

using namespace mlc;

TEST(finds_percentiles) {
  std::vector<double> samples;
  for (int i = 100; i >= 1; --i) samples.push_back(i);
  CHECK(percentile(samples, 50) == 50);
  CHECK(percentile(samples, 95) == 95);
  CHECK(percentile(samples, 100) == 100);
  CHECK(percentile({7}, 95) == 7);
  CHECK(percentile({3, 1, 2}, 50) == 2);
}

TEST(rejects_bad_requests) {
  CHECK_THROWS(percentile({}, 50), "no samples");
  CHECK_THROWS(percentile({1}, 0), "out of range");
  CHECK_THROWS(percentile({1}, 101), "out of range");
}
