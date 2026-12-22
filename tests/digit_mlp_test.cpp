// The milestone 1 check: the exported MLP loads with the shapes we expect.

#include <utility>
#include <vector>

#include "import/importer.h"
#include "test.h"

using namespace mlc;

TEST(digit_mlp_loads_with_correct_shapes) {
  const Graph graph = loadModel(MLC_MODELS_DIR "/digit_mlp");
  const std::vector<std::pair<OpType, Shape>> expected = {
      {OpType::MatMul, {1, 128}}, {OpType::Add, {1, 128}}, {OpType::Gelu, {1, 128}},
      {OpType::MatMul, {1, 64}},  {OpType::Add, {1, 64}},  {OpType::Gelu, {1, 64}},
      {OpType::MatMul, {1, 10}},  {OpType::Add, {1, 10}},  {OpType::Softmax, {1, 10}},
  };
  CHECK(graph.ops.size() == expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    CHECK(graph.ops[i].type == expected[i].first);
    CHECK(graph.tensor(graph.ops[i].output).shape == expected[i].second);
  }

  int64_t weights = 0;
  for (const Tensor& tensor : graph.tensors) {
    if (tensor.kind == TensorKind::Weight) weights += elementCount(tensor.shape);
  }
  CHECK(weights == (784 + 1) * 128 + (128 + 1) * 64 + (64 + 1) * 10);
}
