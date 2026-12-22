#include "ir/graph.h"

#include "test.h"

using namespace mlc;

TEST(gives_tensors_their_position_as_id) {
  Graph graph;
  CHECK(graph.addTensor({.name = "a", .shape = {2}}) == 0);
  CHECK(graph.addTensor({.name = "b", .shape = {3}}) == 1);
  CHECK(graph.tensor(1).name == "b");
  CHECK(graph.tensor(1).bytes() == 12);
  CHECK_THROWS(graph.tensor(2), "tensor 2 does not exist");
  CHECK_THROWS(graph.tensor(-1), "does not exist");
}

TEST(names_round_trip) {
  for (OpType type : {OpType::MatMul, OpType::Add, OpType::Mul, OpType::Gelu, OpType::Softmax,
                      OpType::RmsNorm, OpType::Reshape, OpType::Transpose}) {
    CHECK(parseOpType(toString(type)) == type);
  }
  for (TensorKind kind : {TensorKind::Input, TensorKind::Weight, TensorKind::Intermediate,
                          TensorKind::Output}) {
    CHECK(parseTensorKind(toString(kind)) == kind);
  }
  CHECK_THROWS(parseOpType("Conv2d"), "unsupported operation 'Conv2d'");
  CHECK_THROWS(parseDataType("f64"), "unsupported data type 'f64'");
}

TEST(reads_attributes) {
  const Op op{.type = OpType::Softmax, .attributes = {{"axis", int64_t{-1}}}};
  CHECK(op.attribute<int64_t>("axis") == -1);
  CHECK_THROWS(op.attribute<double>("axis"), "wrong type");
  CHECK_THROWS(op.attribute<int64_t>("eps"), "Softmax needs the attribute 'eps'");
}
