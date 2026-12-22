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

namespace {

Shape inferOwnShape(const Op& op, const std::vector<Shape>& inputs) {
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
    case OpType::MatMul: {
      expectInputs(op, inputs, 2);
      Shape a = inputs[0];
      Shape b = inputs[1];
      if (a.size() < 2 || b.size() < 2) fail(op, "both inputs need at least 2 dimensions");
      const int64_t rows = a[a.size() - 2];
      const int64_t columns = b.back();
      if (a.back() != b[b.size() - 2]) {
        fail(op, "inner sizes differ in " + toString(a) + " x " + toString(b));
      }
      // Everything outside the two matrix dimensions broadcasts.
      a.resize(a.size() - 2);
      b.resize(b.size() - 2);
      Shape result = broadcast(a, b);
      result.push_back(rows);
      result.push_back(columns);
      return result;
    }
    case OpType::Softmax: {
      expectInputs(op, inputs, 1);
      const int64_t axis = op.attribute<int64_t>("axis");
      const auto rank = static_cast<int64_t>(inputs[0].size());
      if (rank == 0 || (axis != -1 && axis != rank - 1)) {
        fail(op, "only the last axis is supported, got axis " + std::to_string(axis));
      }
      return inputs[0];
    }
    case OpType::RmsNorm: {
      // Inputs are the values and one scale per element of the last dimension.
      expectInputs(op, inputs, 2);
      if (inputs[0].empty() || inputs[1] != Shape{inputs[0].back()}) {
        fail(op, "scale " + toString(inputs[1]) + " does not match the last dimension of " +
                     toString(inputs[0]));
      }
      if (!(op.attribute<double>("eps") >= 0)) fail(op, "eps must not be negative");
      return inputs[0];
    }
    case OpType::Reshape: {
      expectInputs(op, inputs, 1);
      const Shape& shape = op.attribute<Shape>("shape");
      if (elementCount(shape) != elementCount(inputs[0])) {
        fail(op, "cannot turn " + toString(inputs[0]) + " into " + toString(shape));
      }
      return shape;
    }
    case OpType::Transpose: {
      // perm[i] says which input dimension becomes output dimension i.
      expectInputs(op, inputs, 1);
      const std::vector<int64_t>& perm = op.attribute<std::vector<int64_t>>("perm");
      std::vector<int64_t> sorted = perm;
      std::sort(sorted.begin(), sorted.end());
      bool valid = perm.size() == inputs[0].size();
      for (std::size_t i = 0; valid && i < sorted.size(); ++i) {
        valid = sorted[i] == static_cast<int64_t>(i);
      }
      if (!valid) {
        fail(op, "perm " + toString(perm) + " does not reorder " + toString(inputs[0]));
      }
      Shape result(perm.size());
      for (std::size_t i = 0; i < perm.size(); ++i) {
        result[i] = inputs[0][static_cast<std::size_t>(perm[i])];
      }
      return result;
    }
    case OpType::Rope: {
      // Inputs are the values and, for each position, the cosines then the sines.
      expectInputs(op, inputs, 2);
      const Shape& x = inputs[0];
      if (x.size() < 2 || x.back() % 2 != 0) {
        fail(op, "needs positions and an even last dimension, got " + toString(x));
      }
      if (inputs[1] != Shape{x[x.size() - 2], x.back()}) {
        fail(op, "table " + toString(inputs[1]) + " does not match " + toString(x));
      }
      if (!(op.attribute<double>("base") > 0)) fail(op, "base must be positive");
      return x;
    }
  }
  fail(op, "unknown operation");
}

}  // namespace

Shape inferShape(const Op& op, const std::vector<Shape>& inputs) {
  // The operands of fused steps come last. The rest belong to the operation itself.
  std::size_t own = inputs.size();
  for (const FusedStep& step : op.fused) {
    if (step.operand >= 0 && own > 0) --own;
  }
  const auto split = inputs.begin() + static_cast<std::ptrdiff_t>(own);
  const Shape result = inferOwnShape(op, {inputs.begin(), split});

  // Fused steps run once per output element, so they must not change the shape.
  std::size_t next = own;
  for (const FusedStep& step : op.fused) {
    const bool binary = step.type == OpType::Add || step.type == OpType::Mul;
    if (!binary && step.type != OpType::Gelu) {
      fail(op, std::string("cannot fuse ") + toString(step.type));
    }
    if (!binary && step.operand == -1) continue;
    if (!binary || step.operand != static_cast<int>(next) || next >= inputs.size()) {
      fail(op, std::string("fused ") + toString(step.type) + " has the wrong operand");
    }
    if (broadcast(result, inputs[next]) != result) {
      fail(op, "fused operand " + toString(inputs[next]) + " would change the shape " +
                   toString(result));
    }
    ++next;
  }
  return result;
}

}  // namespace mlc
