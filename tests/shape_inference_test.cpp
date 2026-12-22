#include "ir/shape_inference.h"

#include "test.h"

using namespace mlc;

namespace {

Op op(OpType type, std::map<std::string, Attribute> attributes = {}) {
  return {.type = type, .inputs = {}, .output = -1, .attributes = std::move(attributes)};
}

}  // namespace

TEST(broadcasts_element_wise_operations) {
  CHECK((inferShape(op(OpType::Add), {{2, 3}, {2, 3}}) == Shape{2, 3}));
  CHECK((inferShape(op(OpType::Mul), {{4, 1, 3}, {2, 1}}) == Shape{4, 2, 3}));
  CHECK((inferShape(op(OpType::Add), {{1, 10}, {10}}) == Shape{1, 10}));
  CHECK_THROWS(inferShape(op(OpType::Add), {{2, 3}, {2, 4}}), "cannot broadcast [2, 3] with [2, 4]");
  CHECK_THROWS(inferShape(op(OpType::Mul), {{2}}), "expected 2 inputs, got 1");
}

TEST(gelu_keeps_its_shape) {
  CHECK((inferShape(op(OpType::Gelu, {{"approximate", "tanh"}}), {{5, 6}}) == Shape{5, 6}));
  CHECK_THROWS(inferShape(op(OpType::Gelu, {{"approximate", "fast"}}), {{5, 6}}), "got 'fast'");
  CHECK_THROWS(inferShape(op(OpType::Gelu), {{5, 6}}), "needs the attribute 'approximate'");
}
