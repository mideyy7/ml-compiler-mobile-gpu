#include "import/importer.h"

#include "test.h"

using namespace mlc;

namespace {

// x -> MatMul(w) -> h -> Softmax -> y. The shape of h is left out.
const std::string kModel = R"({
  "format_version": 1,
  "name": "small",
  "tensors": [
    {"name": "x", "kind": "input", "dtype": "f32", "shape": [1, 4]},
    {"name": "w", "kind": "weight", "dtype": "f32", "shape": [4, 2], "offset": 16},
    {"name": "h", "kind": "intermediate", "dtype": "f32"},
    {"name": "y", "kind": "output", "dtype": "f32", "shape": [1, 2]}
  ],
  "ops": [
    {"type": "MatMul", "inputs": [0, 1], "output": 2, "attributes": {}},
    {"type": "Softmax", "inputs": [2], "output": 3, "attributes": {"axis": -1}}
  ]
})";

std::string replaced(const std::string& from, const std::string& to) {
  std::string text = kModel;
  const std::size_t at = text.find(from);
  if (at == std::string::npos) throw std::logic_error("test text not found: " + from);
  return text.replace(at, from.size(), to);
}

}  // namespace

TEST(imports_a_model_and_fills_in_shapes) {
  const Graph graph = importModel(kModel, 48);
  CHECK(graph.name == "small");
  CHECK(graph.ops.size() == 2);
  CHECK((graph.tensor(2).shape == Shape{1, 2}));
  CHECK(graph.tensor(1).weightOffset == 16);
  CHECK(graph.ops[1].attribute<int64_t>("axis") == -1);
}

TEST(rejects_a_shape_that_pytorch_and_we_disagree_on) {
  CHECK_THROWS(importModel(replaced("\"shape\": [1, 2]", "\"shape\": [1, 3]"), 48),
               "gives [1, 2] but tensor %3 (y) says [1, 3]");
}

TEST(rejects_unsupported_models) {
  CHECK_THROWS(importModel(replaced("MatMul", "Conv2d"), 48), "unsupported operation 'Conv2d'");
  CHECK_THROWS(importModel(replaced("f32", "f64"), 48), "unsupported data type 'f64'");
  CHECK_THROWS(importModel(replaced("version\": 1", "version\": 2"), 48), "format version 2");
}

TEST(rejects_weights_outside_the_file) {
  CHECK_THROWS(importModel(kModel, 47), "weight 'w' needs 32 bytes at offset 16");
  CHECK_THROWS(importModel(replaced("16", "-4"), 48), "does not fit");
  CHECK_THROWS(importModel(replaced("16", "2"), 48), "does not fit");
}

TEST(rejects_bad_tensor_ids) {
  CHECK_THROWS(importModel(replaced("[0, 1]", "[0, 7]"), 48), "tensor 7 does not exist");
  CHECK_THROWS(importModel(replaced("\"output\": 3", "\"output\": 8"), 48), "does not exist");
}

TEST(reports_a_missing_file) {
  CHECK_THROWS(loadModel("no/such/folder"), "cannot open");
}
