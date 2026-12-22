#include "codegen/kernel.h"

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "codegen/spirv.h"
#include "test.h"

using namespace mlc;

namespace {

Op op(OpType type, std::map<std::string, Attribute> attributes = {}) {
  return {.type = type, .inputs = {}, .output = -1, .attributes = std::move(attributes)};
}

// A graph with one operation. The last shape is the output.
Kernel kernelFor(Op op, const std::vector<Shape>& shapes) {
  Graph graph;
  graph.name = "one";
  for (const Shape& shape : shapes) op.output = graph.addTensor({.name = "t", .shape = shape});
  for (TensorId id = 0; id < op.output; ++id) op.inputs.push_back(id);
  const Kernel kernel = generateKernel(graph, op);
  compileToSpirv(kernel.glsl);  // Every generated shader must compile.
  return kernel;
}

bool contains(const Kernel& kernel, const std::string& text) {
  return kernel.glsl.find(text) != std::string::npos;
}

}  // namespace

TEST(generates_add_with_a_broadcast_bias) {
  const Kernel kernel = kernelFor(op(OpType::Add), {{4, 128}, {128}, {4, 128}});
  CHECK(contains(kernel, "value = value + in1((i % 128u));"));
  CHECK((kernel.groups == std::array<uint32_t, 3>{8, 1, 1}));
  CHECK((kernel.inputs == std::vector<TensorId>{0, 1}));
  CHECK(kernel.output == 2);
}

TEST(generates_mul_when_the_first_input_broadcasts) {
  const Kernel kernel = kernelFor(op(OpType::Mul), {{1}, {65}, {65}});
  CHECK(contains(kernel, "finish(in0(0u), i)"));
  CHECK((kernel.groups == std::array<uint32_t, 3>{2, 1, 1}));
}

TEST(generates_tanh_gelu_only) {
  kernelFor(op(OpType::Gelu, {{"approximate", "tanh"}}), {{10}, {10}});
  CHECK_THROWS(
      kernelFor(op(OpType::Gelu, {{"approximate", "none"}}), {{10}, {10}}),
      "only supported with approximate='tanh'");
}

TEST(rejects_dispatches_that_are_too_large) {
  const Shape huge = {int64_t{65535} * 64 + 1};
  CHECK_THROWS(kernelFor(op(OpType::Add), {huge, huge, huge}), "more than Vulkan guarantees");
}

TEST(generates_matmul) {
  const Kernel kernel = kernelFor(op(OpType::MatMul), {{1, 784}, {784, 128}, {1, 128}});
  CHECK(contains(kernel, "const uint INNER = 784u;"));
  CHECK((kernel.groups == std::array<uint32_t, 3>{16, 1, 1}));
}

TEST(matmul_shares_a_broadcast_batch) {
  const Kernel kernel =
      kernelFor(op(OpType::MatMul), {{1, 4, 128, 256}, {1, 1, 256, 128}, {1, 4, 128, 128}});
  CHECK(contains(kernel, "uint a = ((batch) * ROWS + row) * INNER;"));
  CHECK(contains(kernel, "uint b = (0u) * INNER * COLUMNS + column;"));
  CHECK((kernel.groups == std::array<uint32_t, 3>{16, 16, 4}));
  CHECK(kernel.work == 4 * 128 * 128 * 256);
}

TEST(generates_softmax) {
  const Kernel kernel =
      kernelFor(op(OpType::Softmax, {{"axis", int64_t{-1}}}), {{4, 20, 128}, {4, 20, 128}});
  CHECK(contains(kernel, "const uint ROWS = 80u;"));
  CHECK((kernel.groups == std::array<uint32_t, 3>{5, 1, 1}));
}

TEST(generates_fused_steps_in_order) {
  // The operands of the fused Add and Mul follow the MatMul's own inputs.
  Op fused = op(OpType::MatMul);
  fused.fused = {{OpType::Add, 2}, {OpType::Gelu}, {OpType::Mul, 3}};
  const Kernel kernel = kernelFor(fused, {{2, 8}, {8, 4}, {4}, {2, 4}, {2, 4}});
  CHECK(contains(kernel,
                 "  value = value + in2((i % 4u));\n"
                 "  value = gelu(value);\n"
                 "  value = value * in3(i);\n"));
  CHECK((kernel.inputs == std::vector<TensorId>{0, 1, 2, 3}));
}

TEST(generates_rms_norm) {
  const Kernel kernel =
      kernelFor(op(OpType::RmsNorm, {{"eps", 1e-6}}), {{4, 20, 64}, {64}, {4, 20, 64}});
  CHECK(contains(kernel, "const uint ROWS = 80u;"));
  CHECK(contains(kernel, "const float EPS = 1.000000000e-06;"));
  CHECK((kernel.groups == std::array<uint32_t, 3>{5, 1, 1}));
}

TEST(reshape_copies) {
  const Kernel kernel = kernelFor(op(OpType::Reshape, {{"shape", Shape{8, 16}}}), {{128}, {8, 16}});
  CHECK(contains(kernel, "result[i] = finish(in0(i), i);"));
}

TEST(transpose_steps_through_the_input) {
  // Output element [a, b, c] is input element [b, a, c].
  const Op swap = op(OpType::Transpose, {{"perm", std::vector<int64_t>{1, 0, 2}}});
  CHECK(contains(kernelFor(swap, {{2, 3, 5}, {3, 2, 5}}),
                 "in0(i / 1u % 5u * 1u + i / 5u % 2u * 15u + i / 10u % 3u * 5u)"));
  CHECK(contains(kernelFor(swap, {{1, 1, 1}, {1, 1, 1}}), "in0(0u)"));
}

TEST(expands_bf16_weights_as_they_are_read) {
  Graph graph;
  graph.addTensor({.name = "x", .shape = {1, 4}});
  graph.addTensor({.name = "w",
                   .shape = {4, 2},
                   .type = DataType::BF16,
                   .kind = TensorKind::Weight});
  graph.addTensor({.name = "y", .shape = {1, 2}});
  CHECK(graph.tensor(1).bytes() == 16);
  Op matmul = op(OpType::MatMul);
  matmul.inputs = {0, 1};
  matmul.output = 2;
  const Kernel kernel = generateKernel(graph, matmul);
  compileToSpirv(kernel.glsl);
  CHECK(contains(kernel, "float data0[]"));
  CHECK(contains(kernel, "uint data1[]"));
}

TEST(generates_a_tiled_matmul) {
  Op matmul = op(OpType::MatMul);
  matmul.tiling = parseTiling("4x8@8x4");
  const Kernel even = kernelFor(matmul, {{128, 640}, {640, 2048}, {128, 2048}});
  CHECK((even.groups == std::array<uint32_t, 3>{32, 8, 1}));
  CHECK(even.work == int64_t{128} * 640 * 2048);
  CHECK(contains(even, "vec4 data0[]") && contains(even, "vec4 data1[]"));
  CHECK(contains(even, "vec4 result[]"));
  CHECK(!contains(even, "min("));  // Nothing can reach past the edge.

  // 12 rows of tiles in workgroups of 5 leave some invocations without a tile.
  matmul.tiling = parseTiling("4x8@8x5");
  CHECK(contains(kernelFor(matmul, {{48, 8}, {8, 64}, {48, 64}}), "< ROWS) {"));

  // Sizes that are not multiples of 4 fall back to single reads.
  const Kernel odd = kernelFor(matmul, {{3, 5}, {5, 7}, {3, 7}});
  CHECK((odd.groups == std::array<uint32_t, 3>{1, 1, 1}));
  CHECK(contains(odd, "float data0[]") && contains(odd, "float result[]"));
}

TEST(reads_and_writes_tilings_as_text) {
  CHECK(toString(parseTiling("4x8@16x2")) == "4x8@16x2");
  for (const char* bad : {"", "4x8", "4x6@8x8", "0x4@8x8", "4x8@16x16", "4x8@8x8 ", "4x8@-1x8"}) {
    CHECK_THROWS(parseTiling(bad), "is not a MatMul tiling");
  }
}
