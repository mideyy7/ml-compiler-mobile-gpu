#include "ir/shape_inference.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace mlc {
namespace {

[[noreturn]] void fail(const Op& op, const std::string& why) {
  throw std::invalid_argument(std::string(toString(op.type)) + ": " + why);
}

void expectInputs(const Op& op, const std::vector<Shape>& inputs, std::size_t count) {
  if (inputs.size() != count) {
    fail(op, "expected " + std::to_string(count) + " inputs, got " + std::to_string(inputs.size()));
  }
}

}  // namespace

Shape broadcast(const Shape& a, const Shape& b) {
  Shape result(std::max(a.size(), b.size()));
  // Line the shapes up at the innermost dimension. Missing ones count as 1.
  for (std::size_t i = 0; i < result.size(); ++i) {
    const int64_t x = i < a.size() ? a[a.size() - 1 - i] : 1;
    const int64_t y = i < b.size() ? b[b.size() - 1 - i] : 1;
    if (x != y && x != 1 && y != 1) {
      throw std::invalid_argument("cannot broadcast " + toString(a) + " with " + toString(b));
    }
    result[result.size() - 1 - i] = std::max(x, y);
  }
  return result;
}

Shape inferShape(const Op& op, const std::vector<Shape>& inputs) {
  switch (op.type) {
    case OpType::Add:
    case OpType::Mul:
      expectInputs(op, inputs, 2);
      return broadcast(inputs[0], inputs[1]);
    case OpType::Gelu: {
      expectInputs(op, inputs, 1);
      const std::string& approximate = op.attribute<std::string>("approximate");
      if (approximate != "none" && approximate != "tanh") {
        fail(op, "approximate must be 'none' or 'tanh', got '" + approximate + "'");
      }
      return inputs[0];
    }
    case OpType::MatMul:
    case OpType::Softmax:
    case OpType::RmsNorm:
    case OpType::Reshape:
    case OpType::Transpose:
      break;
  }
  fail(op, "shape inference is not written yet");
}

}  // namespace mlc
