#include "ir/printer.h"

#include <sstream>

namespace mlc {
namespace {

std::string value(const Attribute& attribute) {
  std::ostringstream out;
  if (const auto* list = std::get_if<std::vector<int64_t>>(&attribute)) {
    out << toString(*list);
  } else if (const auto* integer = std::get_if<int64_t>(&attribute)) {
    out << *integer;
  } else if (const auto* number = std::get_if<double>(&attribute)) {
    out << *number;
  } else {
    out << std::get<std::string>(attribute);
  }
  return out.str();
}

}  // namespace

std::string print(const Graph& graph) {
  std::ostringstream out;
  int64_t weights = 0;
  int64_t weightElements = 0;
  for (const Tensor& tensor : graph.tensors) {
    if (tensor.kind != TensorKind::Weight) continue;
    ++weights;
    weightElements += elementCount(tensor.shape);
  }
  out << "graph " << graph.name << ": " << graph.ops.size() << " operations, " << weights
      << " weights (" << weightElements << " values)\n";

  for (TensorKind kind : {TensorKind::Input, TensorKind::Weight}) {
    for (const Tensor& tensor : graph.tensors) {
      if (tensor.kind != kind) continue;
      out << "  %" << tensor.id << " = " << toString(kind) << " " << toString(tensor.type)
          << toString(tensor.shape) << "  " << tensor.name << "\n";
    }
  }
  for (const Op& op : graph.ops) {
    const Tensor& output = graph.tensor(op.output);
    out << "  %" << op.output << " = " << toString(op.type) << "(";
    for (std::size_t i = 0; i < op.inputs.size(); ++i) {
      out << (i > 0 ? ", %" : "%") << op.inputs[i];
    }
    out << ")";
    for (const auto& [name, attribute] : op.attributes) out << " " << name << "=" << value(attribute);
    out << " -> " << toString(output.type) << toString(output.shape);
    if (output.kind == TensorKind::Output) out << "  (output)";
    out << "\n";
  }
  return out.str();
}

}  // namespace mlc
