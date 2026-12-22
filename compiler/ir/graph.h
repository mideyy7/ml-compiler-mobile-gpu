#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

#include "ir/shape.h"

namespace mlc {

enum class DataType { F32 };
enum class TensorKind { Input, Weight, Intermediate, Output };
enum class OpType { MatMul, Add, Mul, Gelu, Softmax, RmsNorm, Reshape, Transpose };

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

struct Op {
  OpType type;
  std::vector<TensorId> inputs;
  TensorId output = -1;
  std::map<std::string, Attribute> attributes;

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
