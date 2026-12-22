#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "ir/shape.h"

namespace mlc {

// BF16 is the upper half of an F32. Only weights use it: shaders expand it as
// they read, so all arithmetic is F32.
enum class DataType { F32, BF16 };
enum class TensorKind { Input, Weight, Intermediate, Output };
enum class OpType { MatMul, Add, Mul, Gelu, Softmax, RmsNorm, Reshape, Transpose, Rope };

int64_t byteSize(DataType type);

const char* toString(DataType type);
const char* toString(TensorKind kind);
const char* toString(OpType type);

// The reverse of toString. Each throws and names the value if it is unknown.
DataType parseDataType(const std::string& name);
TensorKind parseTensorKind(const std::string& name);
OpType parseOpType(const std::string& name);

using TensorId = int32_t;

struct Tensor {
  TensorId id = -1;  // Always the tensor's position in Graph::tensors.
  std::string name;
  Shape shape;
  DataType type = DataType::F32;
  TensorKind kind = TensorKind::Intermediate;
  int64_t weightOffset = 0;  // Weights only: where the data starts in weights.bin.

  int64_t bytes() const { return elementCount(shape) * byteSize(type); }
};

using Attribute = std::variant<int64_t, double, std::string, std::vector<int64_t>>;

// An element-wise operation done in the same shader, on the result of the
// operation (or fused step) before it.
struct FusedStep {
  OpType type;       // Add, Mul or Gelu (tanh).
  int operand = -1;  // For Add and Mul: position of the other operand in Op::inputs.
};

// How a tiled MatMul divides its work. Without one, a MatMul is naive: each
// invocation computes a single output element.
struct MatMulTiling {
  int64_t rows;          // Output elements that one invocation computes...
  int64_t columns;       // ...always a multiple of 4, the width of a read.
  int64_t groupColumns;  // Invocations in a workgroup, across the columns...
  int64_t groupRows;     // ...and down the rows.

  bool operator==(const MatMulTiling&) const = default;
};

// Written as ROWSxCOLUMNS@GROUP_COLUMNSxGROUP_ROWS, for example "4x8@8x8".
std::string toString(const MatMulTiling& tiling);
// Throws if the text is malformed or some Vulkan device could not run it.
MatMulTiling parseTiling(const std::string& text);

struct Op {
  OpType type;
  std::vector<TensorId> inputs;  // The operation's own inputs, then those of fused steps.
  TensorId output = -1;
  std::map<std::string, Attribute> attributes;
  std::vector<FusedStep> fused = {};
  std::optional<MatMulTiling> tiling = {};  // MatMul only.

  // For example "MatMul+Add+GELU".
  std::string label() const;

  // Reads an attribute. Throws if it is missing or has another type.
  template <typename T>
  const T& attribute(const std::string& name) const;
};

struct Graph {
  std::string name;
  std::vector<Tensor> tensors;
  std::vector<Op> ops;  // In topological order.

  // Appends a tensor and gives it the next id.
  TensorId addTensor(Tensor tensor);

  // Throws if the id does not exist.
  const Tensor& tensor(TensorId id) const;
  Tensor& tensor(TensorId id);
};

}  // namespace mlc
