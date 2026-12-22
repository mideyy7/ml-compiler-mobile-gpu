#include "ir/shape.h"

#include "test.h"

using namespace mlc;

TEST(counts_elements) {
  CHECK(elementCount({2, 3, 4}) == 24);
  CHECK(elementCount({}) == 1);
}

TEST(rejects_bad_shapes) {
  CHECK_THROWS(elementCount({2, 0}), "empty dimension");
  CHECK_THROWS(elementCount({2, -1}), "empty dimension");
  CHECK_THROWS(elementCount({int64_t{1} << 40, int64_t{1} << 40}), "too large");
}

TEST(prints_shapes) {
  CHECK(toString(Shape{1, 28, 28}) == "[1, 28, 28]");
  CHECK(toString(Shape{}) == "[]");
}
