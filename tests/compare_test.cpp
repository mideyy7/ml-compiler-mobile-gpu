#include "support/compare.h"

#include <cmath>
#include <vector>

#include "test.h"

using namespace mlc;

TEST(accepts_small_errors) {
  const std::vector<float> expected = {1000.0f, 0.0f, -1.0f};
  const std::vector<float> actual = {1000.05f, 0.000009f, -1.0f};
  const Comparison result = compare(actual, expected);
  CHECK(result.passed());
  CHECK(std::abs(result.maxAbsolute - 0.05) < 1e-4);
  CHECK(std::abs(result.maxRelative - 5e-5) < 1e-6);
}

TEST(rejects_large_errors) {
  const std::vector<float> expected = {1000.0f, 0.0f};
  CHECK(compare(std::vector<float>{1000.2f, 0.0f}, expected).failures == 1);
  CHECK(compare(std::vector<float>{1000.0f, 0.0001f}, expected).failures == 1);
}

TEST(rejects_values_that_are_not_finite) {
  const std::vector<float> expected = {1.0f};
  CHECK(!compare(std::vector<float>{NAN}, expected).passed());
  CHECK(!compare(std::vector<float>{INFINITY}, expected).passed());
}

TEST(rejects_missing_results) {
  CHECK(!compare({}, {}).passed());
  CHECK_THROWS(compare(std::vector<float>{1.0f}, {}), "different lengths");
}
