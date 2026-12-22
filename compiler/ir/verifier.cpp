#include "ir/verifier.h"

#include <exception>
#include <stdexcept>

#include "ir/shape_inference.h"

namespace mlc {
namespace {

std::string describe(const Tensor& tensor) {
  return "tensor %" + std::to_string(tensor.id) + " (" + tensor.name + ")";
}

void checkOp(const Graph& graph, std::size_t index, std::vector<bool>& available,
             std::vector<std::string>& problems) {
  const Op& op = graph.ops[index];
  const std::string where = "op " + std::to_string(index) + " (" + toString(op.type) + ")";
  const auto exists = [&](TensorId id) {
    return id >= 0 && static_cast<std::size_t>(id) < graph.tensors.size();
  };

  bool inputsExist = true;
  std::vector<Shape> shapes;
  for (TensorId id : op.inputs) {
    if (!exists(id)) {
      problems.push_back(where + " reads tensor %" + std::to_string(id) + ", which does not exist");
      inputsExist = false;
      continue;
    }
    if (!available[static_cast<std::size_t>(id)]) {
      problems.push_back(where + " reads " + describe(graph.tensor(id)) + " before it is computed");
    }
    shapes.push_back(graph.tensor(id).shape);
  }

  if (!exists(op.output)) {
    problems.push_back(where + " writes tensor %" + std::to_string(op.output) +
                       ", which does not exist");
    return;
  }
  const Tensor& output = graph.tensor(op.output);
  if (output.kind == TensorKind::Input || output.kind == TensorKind::Weight) {
    problems.push_back(where + " writes " + describe(output) + ", which is " +
                       (output.kind == TensorKind::Input ? "an input" : "a weight"));
  } else if (available[static_cast<std::size_t>(op.output)]) {
    problems.push_back(where + " writes " + describe(output) + ", which was already computed");
  }
  available[static_cast<std::size_t>(op.output)] = true;

  if (!inputsExist) return;
  try {
    const Shape inferred = inferShape(op, shapes);
    if (inferred != output.shape) {
      problems.push_back(where + " gives " + toString(inferred) + " but " + describe(output) +
                         " says " + toString(output.shape));
    }
  } catch (const std::exception& error) {
    problems.push_back(where + " is invalid. " + error.what());
  }
}

}  // namespace

std::vector<std::string> findProblems(const Graph& graph) {
  std::vector<std::string> problems;
  std::vector<bool> available(graph.tensors.size(), false);
  bool hasOutput = false;

  for (std::size_t i = 0; i < graph.tensors.size(); ++i) {
    const Tensor& tensor = graph.tensors[i];
    if (tensor.id != static_cast<TensorId>(i)) {
      problems.push_back(describe(tensor) + " is stored at position " + std::to_string(i));
    }
    try {
      elementCount(tensor.shape);
    } catch (const std::exception& error) {
      problems.push_back(describe(tensor) + ": " + error.what());
    }
    if (tensor.type != DataType::F32 && tensor.kind != TensorKind::Weight) {
      problems.push_back(describe(tensor) + " is " + toString(tensor.type) +
                         ", which only weights may be");
    }
    available[i] = tensor.kind == TensorKind::Input || tensor.kind == TensorKind::Weight;
    hasOutput = hasOutput || tensor.kind == TensorKind::Output;
  }
  if (!hasOutput) problems.push_back("the graph has no output");

  for (std::size_t i = 0; i < graph.ops.size(); ++i) checkOp(graph, i, available, problems);

  for (std::size_t i = 0; i < graph.tensors.size(); ++i) {
    if (!available[i]) problems.push_back(describe(graph.tensors[i]) + " is never computed");
  }
  return problems;
}

void verify(const Graph& graph, const std::string& stage) {
  const std::vector<std::string> problems = findProblems(graph);
  if (problems.empty()) return;
  std::string message = "graph '" + graph.name + "' is invalid " + stage + ":";
  for (const std::string& problem : problems) message += "\n  - " + problem;
  throw std::runtime_error(message);
}

}  // namespace mlc
