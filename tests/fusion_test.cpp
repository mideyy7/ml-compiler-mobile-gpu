#include "passes/fusion.h"

#include <string>
#include <vector>

#include "import/importer.h"
#include "ir/shape_inference.h"
#include "ir/verifier.h"
#include "test.h"

using namespace mlc;

namespace {

// Builds graphs in a few words. Shapes come from shape inference.
struct Builder {
  Graph graph;

  TensorId input(Shape shape) {
    return graph.addTensor({.name = "input", .shape = shape, .kind = TensorKind::Input});
  }
  TensorId op(OpType type, std::vector<TensorId> inputs) {
    Op op{.type = type, .inputs = inputs, .output = -1, .attributes = {}};
    if (type == OpType::Gelu) op.attributes["approximate"] = "tanh";
    if (type == OpType::Softmax) op.attributes["axis"] = int64_t{-1};
    std::vector<Shape> shapes;
    for (TensorId id : inputs) shapes.push_back(graph.tensor(id).shape);
    op.output = graph.addTensor({.name = "computed", .shape = inferShape(op, shapes)});
    graph.ops.push_back(op);
    return op.output;
  }
  // Marks an output, fuses, verifies, and lists the resulting operations.
  std::vector<std::string> fused(std::vector<TensorId> outputs) {
    for (TensorId id : outputs) graph.tensor(id).kind = TensorKind::Output;
    verify(graph, "before fusion");
    const Graph result = fuse(graph);
    verify(result, "after fusion");
    std::vector<std::string> labels;
    for (const Op& op : result.ops) labels.push_back(op.label());
    return labels;
  }
};

using Labels = std::vector<std::string>;

}  // namespace

TEST(fuses_gemmas_feed_forward_block) {
  // MatMul -> GELU -> Mul becomes one dispatch. The Mul's other input, a second
  // MatMul, stays separate.
  Builder b;
  const TensorId x = b.input({128, 640}), up = b.input({640, 2048}), gate = b.input({640, 2048});
  const TensorId gated = b.op(OpType::Gelu, {b.op(OpType::MatMul, {x, gate})});
  const TensorId raised = b.op(OpType::MatMul, {x, up});
  CHECK((b.fused({b.op(OpType::Mul, {gated, raised})}) == Labels{"MatMul", "MatMul+GELU+Mul"}));
}

TEST(fuses_through_the_second_input) {
  Builder b;
  const TensorId x = b.input({4, 4}), y = b.input({4, 4});
  CHECK((b.fused({b.op(OpType::Add, {y, b.op(OpType::MatMul, {x, x})})}) == Labels{"MatMul+Add"}));
}

TEST(rule_1_consumer_must_be_element_wise) {
  Builder b;
  const TensorId x = b.input({4, 4});
  CHECK((b.fused({b.op(OpType::Softmax, {b.op(OpType::Add, {x, x})})}) == Labels{"Add", "Softmax"}));
}

TEST(rule_2_producer_must_be_element_wise_or_matmul) {
  Builder b;
  const TensorId x = b.input({4, 4});
  CHECK((b.fused({b.op(OpType::Gelu, {b.op(OpType::Softmax, {x})})}) == Labels{"Softmax", "GELU"}));
}

TEST(rule_3_output_must_have_one_use) {
  Builder two;
  const TensorId x = two.input({4, 4});
  const TensorId shared = two.op(OpType::MatMul, {x, x});
  const TensorId a = two.op(OpType::Gelu, {shared}), b = two.op(OpType::Softmax, {shared});
  CHECK((two.fused({a, b}) == Labels{"MatMul", "GELU", "Softmax"}));

  // Squaring uses the same tensor twice in one operation.
  Builder square;
  const TensorId y = square.input({4, 4});
  const TensorId product = square.op(OpType::MatMul, {y, y});
  CHECK((square.fused({square.op(OpType::Mul, {product, product})}) == Labels{"MatMul", "Mul"}));
}

TEST(rule_3_graph_outputs_must_be_kept) {
  Builder b;
  const TensorId x = b.input({4, 4});
  const TensorId middle = b.op(OpType::MatMul, {x, x});
  CHECK((b.fused({middle, b.op(OpType::Gelu, {middle})}) == Labels{"MatMul", "GELU"}));
}

TEST(rule_4_shapes_must_match) {
  // The small result is broadcast, so it would be computed again for every row.
  Builder b;
  const TensorId x = b.input({1, 4}), y = b.input({8, 4});
  CHECK((b.fused({b.op(OpType::Add, {b.op(OpType::Gelu, {x}), y})}) == Labels{"GELU", "Add"}));
}

TEST(rule_5_bindings_are_limited) {
  Builder b;
  TensorId value = b.input({4});
  for (int i = 0; i < 10; ++i) value = b.op(OpType::Add, {value, b.input({4})});
  // The first Add binds 3 buffers and each fused one adds another, up to 8.
  CHECK((b.fused({value}) == Labels{"Add+Add+Add+Add+Add+Add", "Add+Add+Add+Add"}));
}

TEST(runs_a_merged_operation_after_all_its_inputs) {
  // The Mul's other input is computed after the MatMul that it absorbs.
  Builder b;
  const TensorId x = b.input({4, 4});
  const TensorId early = b.op(OpType::MatMul, {x, x});
  const TensorId late = b.op(OpType::Softmax, {x});
  CHECK((b.fused({b.op(OpType::Mul, {early, late})}) == Labels{"Softmax", "MatMul+Mul"}));
}

TEST(shrinks_the_digit_mlp) {
  const Graph fused = fuse(loadModel(MLC_MODELS_DIR "/digit_mlp"));
  verify(fused, "after fusion");
  Labels labels;
  for (const Op& op : fused.ops) labels.push_back(op.label());
  CHECK((labels == Labels{"MatMul+Add+GELU", "MatMul+Add+GELU", "MatMul+Add", "Softmax"}));
}
