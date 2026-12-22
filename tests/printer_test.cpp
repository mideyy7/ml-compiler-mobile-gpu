#include "ir/printer.h"

#include "test.h"

using namespace mlc;

TEST(prints_a_graph) {
  Graph graph{.name = "small"};
  const TensorId x = graph.addTensor({.name = "x", .shape = {1, 4}, .kind = TensorKind::Input});
  const TensorId w = graph.addTensor({.name = "w", .shape = {4, 2}, .kind = TensorKind::Weight});
  const TensorId h = graph.addTensor({.name = "h", .shape = {1, 2}});
  const TensorId y = graph.addTensor({.name = "y", .shape = {1, 2}, .kind = TensorKind::Output});
  graph.ops.push_back({.type = OpType::MatMul, .inputs = {x, w}, .output = h, .attributes = {}});
  graph.ops.push_back({.type = OpType::Softmax,
                       .inputs = {h},
                       .output = y,
                       .attributes = {{"axis", int64_t{-1}}}});
  CHECK(print(graph) ==
        "graph small: 2 operations, 1 weights (8 values)\n"
        "  %0 = input f32[1, 4]  x\n"
        "  %1 = weight f32[4, 2]  w\n"
        "  %2 = MatMul(%0, %1) -> f32[1, 2]\n"
        "  %3 = Softmax(%2) axis=-1 -> f32[1, 2]  (output)\n");
}
