#include "ir/verifier.h"

#include <utility>

#include "test.h"

using namespace mlc;

namespace {

// x -> MatMul(w) -> h -> GELU -> y
Graph validGraph() {
  Graph graph{.name = "valid"};
  graph.addTensor({.name = "x", .shape = {1, 4}, .kind = TensorKind::Input});
  graph.addTensor({.name = "w", .shape = {4, 2}, .kind = TensorKind::Weight});
  graph.addTensor({.name = "h", .shape = {1, 2}});
  graph.addTensor({.name = "y", .shape = {1, 2}, .kind = TensorKind::Output});
  graph.ops.push_back({.type = OpType::MatMul, .inputs = {0, 1}, .output = 2, .attributes = {}});
  graph.ops.push_back(
      {.type = OpType::Gelu, .inputs = {2}, .output = 3, .attributes = {{"approximate", "tanh"}}});
  return graph;
}

}  // namespace

TEST(accepts_a_valid_graph) {
  CHECK(findProblems(validGraph()).empty());
  verify(validGraph(), "in a test");
}

TEST(finds_a_missing_input) {
  Graph graph = validGraph();
  graph.ops[0].inputs[1] = 9;
  CHECK_THROWS(verify(graph, "after import"), "invalid after import");
  CHECK_THROWS(verify(graph, "after import"), "reads tensor %9, which does not exist");
}

TEST(finds_operations_in_the_wrong_order) {
  Graph graph = validGraph();
  std::swap(graph.ops[0], graph.ops[1]);
  CHECK(findProblems(graph).size() == 1);
  CHECK_THROWS(verify(graph, ""), "reads tensor %2 (h) before it is computed");
}

TEST(finds_a_wrong_shape) {
  Graph graph = validGraph();
  graph.tensor(2).shape = {1, 3};
  CHECK_THROWS(verify(graph, ""), "gives [1, 2] but tensor %2 (h) says [1, 3]");
}

TEST(finds_bad_writes) {
  Graph twice = validGraph();
  twice.ops.push_back(twice.ops[0]);
  CHECK_THROWS(verify(twice, ""), "writes tensor %2 (h), which was already computed");

  Graph weight = validGraph();
  weight.ops[1].output = 1;
  CHECK_THROWS(verify(weight, ""), "writes tensor %1 (w), which is a weight");
  CHECK_THROWS(verify(weight, ""), "tensor %3 (y) is never computed");
}

TEST(finds_a_missing_output) {
  Graph graph = validGraph();
  graph.tensor(3).kind = TensorKind::Intermediate;
  CHECK_THROWS(verify(graph, ""), "has no output");
}

TEST(reports_every_problem_at_once) {
  Graph graph = validGraph();
  graph.ops[0].inputs[1] = 9;
  graph.ops[1].attributes.clear();
  CHECK(findProblems(graph).size() == 2);
}
