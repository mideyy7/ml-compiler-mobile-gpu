#include "ir/graph.h"

#include <sstream>
#include <stdexcept>
#include <utility>

namespace mlc {
namespace {

// Names used in model.json, in the order of each enum.
constexpr const char* kDataTypes[] = {"f32", "bf16"};
constexpr const char* kTensorKinds[] = {"input", "weight", "intermediate", "output"};
constexpr const char* kOpTypes[] = {"MatMul",  "Add",     "Mul",     "GELU",
                                    "Softmax", "RMSNorm", "Reshape", "Transpose",
                                    "RoPE"};

template <typename Enum, std::size_t N>
Enum parse(const char* const (&names)[N], const std::string& name, const char* what) {
  for (std::size_t i = 0; i < N; ++i) {
    if (name == names[i]) return static_cast<Enum>(i);
  }
  throw std::invalid_argument(std::string("unsupported ") + what + " '" + name + "'");
}

}  // namespace

int64_t byteSize(DataType type) { return type == DataType::BF16 ? 2 : 4; }

const char* toString(DataType type) { return kDataTypes[static_cast<int>(type)]; }
const char* toString(TensorKind kind) { return kTensorKinds[static_cast<int>(kind)]; }
const char* toString(OpType type) { return kOpTypes[static_cast<int>(type)]; }

DataType parseDataType(const std::string& name) {
  return parse<DataType>(kDataTypes, name, "data type");
}
TensorKind parseTensorKind(const std::string& name) {
  return parse<TensorKind>(kTensorKinds, name, "tensor kind");
}
OpType parseOpType(const std::string& name) {
  return parse<OpType>(kOpTypes, name, "operation");
}

std::string toString(const MatMulTiling& t) {
  return std::to_string(t.rows) + "x" + std::to_string(t.columns) + "@" +
         std::to_string(t.groupColumns) + "x" + std::to_string(t.groupRows);
}

MatMulTiling parseTiling(const std::string& text) {
  MatMulTiling t{};
  char x1 = 0, at = 0, x2 = 0;
  std::istringstream in(text);
  in >> t.rows >> x1 >> t.columns >> at >> t.groupColumns >> x2 >> t.groupRows;
  // 128 is the largest workgroup that every Vulkan device accepts.
  const bool valid = in && toString(t) == text && t.rows >= 1 && t.rows <= 16 && t.columns >= 4 &&
                     t.columns <= 64 && t.columns % 4 == 0 && t.groupColumns >= 1 &&
                     t.groupRows >= 1 && t.groupColumns <= 128 && t.groupRows <= 128 &&
                     t.groupColumns * t.groupRows <= 128;
  if (!valid) throw std::runtime_error("'" + text + "' is not a MatMul tiling such as 4x8@8x8");
  return t;
}

std::string Op::label() const {
  std::string text = toString(type);
  for (const FusedStep& step : fused) text += std::string("+") + toString(step.type);
  return text;
}

template <typename T>
const T& Op::attribute(const std::string& name) const {
  const auto found = attributes.find(name);
  if (found == attributes.end()) {
    throw std::invalid_argument(std::string(toString(type)) + " needs the attribute '" + name + "'");
  }
  const T* value = std::get_if<T>(&found->second);
  if (value == nullptr) {
    throw std::invalid_argument(std::string(toString(type)) + " attribute '" + name +
                                "' has the wrong type");
  }
  return *value;
}
template const int64_t& Op::attribute(const std::string&) const;
template const double& Op::attribute(const std::string&) const;
template const std::string& Op::attribute(const std::string&) const;
template const std::vector<int64_t>& Op::attribute(const std::string&) const;

TensorId Graph::addTensor(Tensor tensor) {
  tensor.id = static_cast<TensorId>(tensors.size());
  tensors.push_back(std::move(tensor));
  return tensors.back().id;
}

const Tensor& Graph::tensor(TensorId id) const {
  if (id < 0 || static_cast<std::size_t>(id) >= tensors.size()) {
    throw std::out_of_range("tensor " + std::to_string(id) + " does not exist");
  }
  return tensors[static_cast<std::size_t>(id)];
}

Tensor& Graph::tensor(TensorId id) {
  return const_cast<Tensor&>(std::as_const(*this).tensor(id));
}

}  // namespace mlc
