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

TEST(multiplies_matrices) {
  CHECK((inferShape(op(OpType::MatMul), {{1, 784}, {784, 128}}) == Shape{1, 128}));
  // Four attention heads share one key-value head, as in Gemma.
  CHECK((inferShape(op(OpType::MatMul), {{1, 4, 128, 256}, {1, 1, 256, 128}}) ==
         Shape{1, 4, 128, 128}));
  CHECK((inferShape(op(OpType::MatMul), {{5, 2, 3}, {3, 4}}) == Shape{5, 2, 4}));
  CHECK_THROWS(inferShape(op(OpType::MatMul), {{2, 3}, {4, 5}}), "inner sizes differ");
  CHECK_THROWS(inferShape(op(OpType::MatMul), {{2, 1, 3}, {3, 3, 4}}), "cannot broadcast");
  CHECK_THROWS(inferShape(op(OpType::MatMul), {{3}, {3, 4}}), "at least 2 dimensions");
}

TEST(softmax_works_on_the_last_axis_only) {
  CHECK((inferShape(op(OpType::Softmax, {{"axis", int64_t{-1}}}), {{2, 10}}) == Shape{2, 10}));
  CHECK((inferShape(op(OpType::Softmax, {{"axis", int64_t{1}}}), {{2, 10}}) == Shape{2, 10}));
  CHECK_THROWS(inferShape(op(OpType::Softmax, {{"axis", int64_t{0}}}), {{2, 10}}), "last axis");
}

TEST(rms_norm_needs_a_matching_scale) {
  const Op norm = op(OpType::RmsNorm, {{"eps", 1e-6}});
  CHECK((inferShape(norm, {{1, 128, 640}, {640}}) == Shape{1, 128, 640}));
  CHECK_THROWS(inferShape(norm, {{1, 128, 640}, {128}}), "does not match the last dimension");
  CHECK_THROWS(inferShape(op(OpType::RmsNorm, {{"eps", -1.0}}), {{4}, {4}}), "not be negative");
}

TEST(reshape_keeps_the_element_count) {
  CHECK((inferShape(op(OpType::Reshape, {{"shape", Shape{1, 784}}}), {{1, 28, 28}}) ==
         Shape{1, 784}));
  CHECK_THROWS(inferShape(op(OpType::Reshape, {{"shape", Shape{1, 700}}}), {{1, 28, 28}}),
               "cannot turn [1, 28, 28] into [1, 700]");
}

TEST(transpose_reorders_dimensions) {
  CHECK((inferShape(op(OpType::Transpose, {{"perm", Shape{0, 2, 1, 3}}}), {{1, 128, 4, 256}}) ==
         Shape{1, 4, 128, 256}));
  CHECK_THROWS(inferShape(op(OpType::Transpose, {{"perm", Shape{0, 0}}}), {{2, 3}}), "reorder");
  CHECK_THROWS(inferShape(op(OpType::Transpose, {{"perm", Shape{0, 2}}}), {{2, 3}}), "reorder");
  CHECK_THROWS(inferShape(op(OpType::Transpose, {{"perm", Shape{0}}}), {{2, 3}}), "reorder");
}

TEST(fused_steps_keep_the_shape) {
  Op fused = op(OpType::MatMul);
  fused.fused = {{OpType::Gelu}, {OpType::Add, 2}};
  CHECK(fused.label() == "MatMul+GELU+Add");
  CHECK((inferShape(fused, {{2, 8}, {8, 4}, {4}}) == Shape{2, 4}));
  CHECK_THROWS(inferShape(fused, {{2, 8}, {8, 4}, {3, 2, 4}}), "would change the shape");
  fused.fused[1].operand = 1;
  CHECK_THROWS(inferShape(fused, {{2, 8}, {8, 4}, {4}}), "wrong operand");
  fused.fused = {{OpType::Softmax}};
  CHECK_THROWS(inferShape(fused, {{2, 8}, {8, 4}}), "cannot fuse Softmax");
}

TEST(rope_needs_a_matching_table) {
  const Op rope = op(OpType::Rope, {{"base", 1e4}});
  CHECK((inferShape(rope, {{1, 4, 128, 256}, {128, 256}}) == Shape{1, 4, 128, 256}));
  CHECK_THROWS(inferShape(rope, {{1, 4, 128, 256}, {64, 256}}), "does not match");
  CHECK_THROWS(inferShape(rope, {{128, 3}, {128, 3}}), "even last dimension");
}
