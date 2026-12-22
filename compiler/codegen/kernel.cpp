#include "codegen/kernel.h"

#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "codegen/index.h"

namespace mlc {
namespace {

constexpr const char* kElementwise =
#include "elementwise.glsl.inc"
    ;
constexpr const char* kMatMul =
#include "matmul.glsl.inc"
    ;
constexpr const char* kRmsNorm =
#include "rmsnorm.glsl.inc"
    ;
constexpr const char* kRope =
#include "rope.glsl.inc"
    ;
constexpr const char* kSoftmax =
#include "softmax.glsl.inc"
    ;

// Every Vulkan device accepts at least this many workgroups per dimension.
constexpr int64_t kMaxGroups = 65535;

using Values = std::map<std::string, std::string>;

std::string literal(int64_t value) { return std::to_string(value) + "u"; }

// Replaces each $NAME$ in a template. Throws if a name has no value.
std::string fill(const std::string& text, const Values& values) {
  std::string result;
  std::size_t position = 0;
  while (true) {
    const std::size_t open = text.find('$', position);
    result += text.substr(position, open - position);
    if (open == std::string::npos) return result;
    const std::size_t close = text.find('$', open + 1);
    if (close == std::string::npos) throw std::logic_error("shader template has an unmatched $");
    result += values.at(text.substr(open + 1, close - open - 1));
    position = close + 1;
  }
}

uint32_t groupCount(int64_t invocations, int64_t localSize) {
  const int64_t groups = (invocations + localSize - 1) / localSize;
  if (groups > kMaxGroups) {
    throw std::runtime_error("a dispatch needs " + std::to_string(groups) +
                             " workgroups in one dimension, more than Vulkan guarantees");
  }
  return static_cast<uint32_t>(groups);
}

class Generator {
 public:
  Generator(const Graph& graph, const Op& op)
      : graph_(graph), op_(op), outputShape_(graph.tensor(op.output).shape) {}

  Kernel generate() {
    switch (op_.type) {
      case OpType::Add:
      case OpType::Mul:
      case OpType::Gelu:
        return elementwise();
      case OpType::MatMul:
        return matmul();
      case OpType::Softmax:
        return softmax();
      case OpType::RmsNorm:
        return rmsNorm();
      case OpType::Reshape:
        // The elements keep their order, so this is a plain copy.
        bind(op_.inputs[0]);
        return perElement("i");
      case OpType::Transpose:
        bind(op_.inputs[0]);
        return perElement(transposedIndex());
      case OpType::Rope:
        return rope();
    }
    throw std::logic_error("unknown operation");
  }

 private:
  const Shape& shape(TensorId id) const { return graph_.tensor(id).shape; }

  // Binds a tensor for reading. Returns the shader function that reads one element.
  std::string bind(TensorId id) {
    inputs_.push_back(id);
    return "in" + std::to_string(inputs_.size() - 1);
  }

  // Adds one element-wise step to `finish`, which acts on `value`.
  void addStep(OpType type, TensorId other) {
    if (type == OpType::Gelu) {
      usesGelu_ = true;
      steps_ += "  value = gelu(value);\n";
      return;
    }
    const std::string operand = bind(other);
    steps_ += std::string("  value = value ") + (type == OpType::Add ? "+ " : "* ") + operand +
              "(" + broadcastIndex(shape(other), outputShape_, "i") + ");\n";
  }

  Kernel elementwise() {
    bind(op_.inputs[0]);
    if (op_.type == OpType::Gelu) {
      if (op_.attribute<std::string>("approximate") != "tanh") {
        throw std::runtime_error("GELU is only supported with approximate='tanh'");
      }
      addStep(OpType::Gelu, -1);
    } else {
      addStep(op_.type, op_.inputs[1]);
    }
    return perElement(broadcastIndex(shape(op_.inputs[0]), outputShape_, "i"));
  }

  // One invocation per output element `i`, which starts from in0[source].
  Kernel perElement(const std::string& source) {
    const int64_t count = elementCount(outputShape_);
    return finish(kElementwise, {{"COUNT", literal(count)}, {"SOURCE", source}},
                  {groupCount(count, 64), 1, 1}, count);
  }

  // Where output element `i` of a Transpose comes from. Splits `i` into one
  // coordinate per output dimension, then steps through the input with those.
  std::string transposedIndex() const {
    const Shape& input = shape(op_.inputs[0]);
    const auto& perm = op_.attribute<std::vector<int64_t>>("perm");
    std::vector<int64_t> inputStride(input.size(), 1);
    for (std::size_t d = input.size(); d-- > 1;) inputStride[d - 1] = inputStride[d] * input[d];

    std::string index;
    int64_t outputStride = 1;
    for (std::size_t d = outputShape_.size(); d-- > 0;) {
      if (outputShape_[d] == 1) continue;  // The coordinate is always 0.
      const int64_t step = inputStride[static_cast<std::size_t>(perm[d])];
      if (!index.empty()) index += " + ";
      index += "i / " + literal(outputStride) + " % " + literal(outputShape_[d]) + " * " +
               literal(step);
      outputStride *= outputShape_[d];
    }
    return index.empty() ? "0u" : index;
  }

  Kernel rope() {
    const int64_t count = elementCount(outputShape_);
    bind(op_.inputs[0]);
    bind(op_.inputs[1]);
    return finish(kRope,
                  {{"COUNT", literal(count)},
                   {"POSITIONS", literal(outputShape_[outputShape_.size() - 2])},
                   {"SIZE", literal(outputShape_.back())}},
                  {groupCount(count, 64), 1, 1}, count);
  }

  Kernel rmsNorm() {
    const int64_t size = outputShape_.back();
    const int64_t rows = elementCount(outputShape_) / size;
    std::ostringstream eps;
    eps << std::scientific << std::setprecision(9) << op_.attribute<double>("eps");
    bind(op_.inputs[0]);
    bind(op_.inputs[1]);
    return finish(kRmsNorm,
                  {{"ROWS", literal(rows)}, {"SIZE", literal(size)}, {"EPS", eps.str()}},
                  {groupCount(rows, 16), 1, 1}, rows * size);
  }

  Kernel matmul() {
    const auto batchOf = [](Shape s) {
      s.resize(s.size() - 2);
      return s;
    };
    const Shape& a = shape(op_.inputs[0]);
    const Shape& b = shape(op_.inputs[1]);
    const Shape batch = batchOf(outputShape_);
    const int64_t rows = a[a.size() - 2];
    const int64_t columns = b.back();
    bind(op_.inputs[0]);
    bind(op_.inputs[1]);
    return finish(kMatMul,
                  {{"ROWS", literal(rows)},
                   {"COLUMNS", literal(columns)},
                   {"INNER", literal(a.back())},
                   {"BATCH_A", broadcastIndex(batchOf(a), batch, "batch")},
                   {"BATCH_B", broadcastIndex(batchOf(b), batch, "batch")}},
                  {groupCount(columns, 8), groupCount(rows, 8), groupCount(elementCount(batch), 1)},
                  elementCount(outputShape_) * a.back());
  }

  Kernel softmax() {
    const int64_t size = outputShape_.back();
    const int64_t rows = elementCount(outputShape_) / size;
    bind(op_.inputs[0]);
    return finish(kSoftmax, {{"ROWS", literal(rows)}, {"SIZE", literal(size)}},
                  {groupCount(rows, 16), 1, 1}, rows * size);
  }

  Kernel finish(const char* text, Values values, std::array<uint32_t, 3> groups, int64_t work) {
    for (const FusedStep& step : op_.fused) {
      addStep(step.type, step.operand < 0 ? -1 : op_.inputs[static_cast<std::size_t>(step.operand)]);
    }
    std::string bindings;
    for (std::size_t i = 0; i < inputs_.size(); ++i) {
      const std::string n = std::to_string(i);
      const bool half = graph_.tensor(inputs_[i]).type == DataType::BF16;
      bindings += "layout(std430, set = 0, binding = " + n + ") readonly buffer In" + n + " { " +
                  (half ? "uint" : "float") + " data" + n + "[]; };\n" + "float in" + n +
                  "(uint i) { return ";
      // Two bf16 values share a word, the first in the lower half.
      bindings += half ? "uintBitsToFloat((i & 1u) == 0u ? data" + n + "[i >> 1] << 16 : data" + n +
                             "[i >> 1] & 0xffff0000u); }\n"
                       : "data" + n + "[i]; }\n";
    }
    bindings += "layout(std430, set = 0, binding = " + std::to_string(inputs_.size()) +
                ") writeonly buffer Result { float result[]; };\n";
    values["BINDINGS"] = bindings;

    std::string code;
    if (usesGelu_) {
      // tanh is exactly 1 in 32-bit floats well before 10. Clamping stops GPUs
      // that build it from exp() from overflowing on large values.
      code +=
          "float gelu(float x) {\n"
          "  float t = 0.7978845608 * (x + 0.044715 * x * x * x);\n"
          "  return 0.5 * x * (1.0 + tanh(clamp(t, -10.0, 10.0)));\n"
          "}\n";
    }
    code += "float finish(float value, uint i) {\n" + steps_ + "  return value;\n}\n";
    values["FINISH"] = code;
    return {fill(text, values), groups, inputs_, op_.output, work};
  }

  const Graph& graph_;
  const Op& op_;
  const Shape& outputShape_;
  std::vector<TensorId> inputs_;
  std::string steps_;
  bool usesGelu_ = false;
};

}  // namespace

Kernel generateKernel(const Graph& graph, const Op& op) { return Generator(graph, op).generate(); }

}  // namespace mlc
