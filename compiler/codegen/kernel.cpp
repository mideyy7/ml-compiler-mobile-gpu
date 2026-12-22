#include "codegen/kernel.h"

#include <algorithm>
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
constexpr const char* kMatMulTiled =
#include "matmul_tiled.glsl.inc"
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
    const int64_t inner = a.back();
    const int64_t work = elementCount(outputShape_) * inner;
    const uint32_t batches = groupCount(elementCount(batch), 1);
    Values values = {{"ROWS", literal(rows)},
                     {"COLUMNS", literal(columns)},
                     {"INNER", literal(inner)},
                     {"BATCH_A", broadcastIndex(batchOf(a), batch, "batch")},
                     {"BATCH_B", broadcastIndex(batchOf(b), batch, "batch")}};
    bind(op_.inputs[0]);
    bind(op_.inputs[1]);
    if (!op_.tiling) {
      return finish(kMatMul, values, {groupCount(columns, 8), groupCount(rows, 8), batches}, work);
    }

    // A tile, or a workgroup, larger than the output would only waste work.
    MatMulTiling t = *op_.tiling;
    t.rows = std::min(t.rows, rows);
    t.columns = std::min(t.columns, (columns + 3) / 4 * 4);
    t.groupRows = std::min(t.groupRows, (rows + t.rows - 1) / t.rows);
    t.groupColumns = std::min(t.groupColumns, (columns + t.columns - 1) / t.columns);
    // Four neighbours can be read at once if every row starts at a multiple of 4.
    wideInputs_ = {inner % 4 == 0, columns % 4 == 0};
    wideOutput_ = columns % 4 == 0;
    values.insert({{"TILE_ROWS", literal(t.rows)},
                   {"TILE_COLUMNS", literal(t.columns)},
                   {"GROUP_ROWS", std::to_string(t.groupRows)},
                   {"GROUP_COLUMNS", std::to_string(t.groupColumns)}});
    writeTile(t, rows, columns, inner, values);
    return finish(kMatMulTiled, values,
                  {groupCount(columns, t.columns * t.groupColumns),
                   groupCount(rows, t.rows * t.groupRows), batches},
                  work);
  }

  // Writes out the arithmetic of one tile. Its elements are held in vectors of
  // four, `sumR_V` for row R. Positions past the edge of the output read the last
  // row or column again, and are not written.
  static void writeTile(const MatMulTiling& t, int64_t rows, int64_t columns, int64_t inner,
                        Values& values) {
    const auto s = [](int64_t value) { return std::to_string(value); };
    const int64_t vectors = t.columns / 4;
    const bool wideB = columns % 4 == 0;
    // Without a tile across the edge there would be nothing to check. The checks
    // are still kept if some invocations of a workgroup have no tile and return
    // early: an Adreno 610 then loses writes of the others.
    const bool fullGroups = rows % (t.rows * t.groupRows) == 0 &&
                            columns % (t.columns * t.groupColumns) == 0;
    std::string setup, body, tail, write;

    for (int64_t r = 0; r < t.rows; ++r) {
      const std::string at = "row + " + literal(r);
      setup += "  uint a" + s(r) + " = a + " +
               (fullGroups ? "(" + at + ")" : "min(" + at + ", ROWS - 1u)") + " * INNER;\n";
      for (int64_t v = 0; v < vectors; ++v) {
        setup += "  vec4 sum" + s(r) + "_" + s(v) + " = vec4(0.0);\n";
      }
    }
    for (int64_t v = 0; v < vectors; ++v) {
      const std::string at = "column + " + literal(4 * v);
      if (wideB) {
        setup += "  uint c" + s(v) + " = " +
                 (fullGroups ? at : "min(" + at + ", COLUMNS - 4u)") + ";\n";
      } else {
        setup += "  uvec4 c" + s(v) + " = min(uvec4(" + at + ") + uvec4(0u, 1u, 2u, 3u), " +
                 "uvec4(COLUMNS - 1u));\n";
      }
    }

    // Adds one row of B, at `k + step`, times one value from each row of A.
    const auto addRow = [&](std::string& code, int64_t step, const auto& valueOfA) {
      code += "    { uint line = b + (k + " + literal(step) + ") * COLUMNS;\n";
      for (int64_t v = 0; v < vectors; ++v) {
        const std::string c = "c" + s(v);
        code += "      vec4 b" + s(v) + " = " +
                (wideB ? "wide1(line + " + c + ")"
                       : "vec4(in1(line + " + c + ".x), in1(line + " + c + ".y), in1(line + " + c +
                             ".z), in1(line + " + c + ".w))") +
                ";\n";
      }
      for (int64_t r = 0; r < t.rows; ++r) {
        for (int64_t v = 0; v < vectors; ++v) {
          code += "      sum" + s(r) + "_" + s(v) + " += " + valueOfA(r) + " * b" + s(v) + ";\n";
        }
      }
      code += "    }\n";
    };
    for (int64_t r = 0; r < t.rows; ++r) {
      const std::string i = "a" + s(r) + " + k";
      body += "    vec4 x" + s(r) + " = " +
              (inner % 4 == 0 ? "wide0(" + i + ")"
                              : "vec4(in0(" + i + "), in0(" + i + " + 1u), in0(" + i +
                                    " + 2u), in0(" + i + " + 3u))") +
              ";\n";
    }
    for (int64_t step = 0; step < 4; ++step) {
      addRow(body, step, [&](int64_t r) {
        return "x" + s(r) + "." + std::string(1, "xyzw"[static_cast<std::size_t>(step)]);
      });
    }
    addRow(tail, 0, [&](int64_t r) { return "in0(a" + s(r) + " + k)"; });

    for (int64_t r = 0; r < t.rows; ++r) {
      write += fullGroups ? "  {" : "  if (row + " + literal(r) + " < ROWS) {";
      write += " uint line = start + (row + " + literal(r) + ") * COLUMNS + column;\n";
      for (int64_t v = 0; v < vectors; ++v) {
        const std::string sum = "sum" + s(r) + "_" + s(v);
        if (wideB) {
          write += fullGroups ? "    { " : "    if (column + " + literal(4 * v) + " < COLUMNS) { ";
          write += "uint i = line + " + literal(4 * v) + "; result[i >> 2] = vec4(finish(" + sum +
                   ".x, i), finish(" + sum + ".y, i + 1u), finish(" + sum + ".z, i + 2u), finish(" +
                   sum + ".w, i + 3u)); }\n";
          continue;
        }
        for (int64_t c = 0; c < 4; ++c) {
          const std::string i = literal(4 * v + c);
          write += "    if (column + " + i + " < COLUMNS) result[line + " + i + "] = finish(" + sum +
                   "." + std::string(1, "xyzw"[static_cast<std::size_t>(c)]) + ", line + " + i +
                   ");\n";
        }
      }
      write += "  }\n";
    }
    values.insert({{"SETUP", setup}, {"BODY", body}, {"TAIL", tail}, {"WRITE", write}});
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
      if (i < wideInputs_.size() && wideInputs_[i]) {
        bindings += wideBinding(n, half);
        continue;
      }
      bindings += "layout(std430, set = 0, binding = " + n + ") readonly buffer In" + n + " { " +
                  (half ? "uint" : "float") + " data" + n + "[]; };\n" + "float in" + n +
                  "(uint i) { return ";
      // Two bf16 values share a word, the first in the lower half.
      bindings += half ? "uintBitsToFloat((i & 1u) == 0u ? data" + n + "[i >> 1] << 16 : data" + n +
                             "[i >> 1] & 0xffff0000u); }\n"
                       : "data" + n + "[i]; }\n";
    }
    bindings += "layout(std430, set = 0, binding = " + std::to_string(inputs_.size()) +
                ") writeonly buffer Result { " + (wideOutput_ ? "vec4" : "float") +
                " result[]; };\n";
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

  // An input that is read four values at a time, by wideN(i), where i is a multiple
  // of 4. inN(i) still reads a single value.
  static std::string wideBinding(const std::string& n, bool half) {
    const std::string data = "data" + n;
    std::string code = "layout(std430, set = 0, binding = " + n + ") readonly buffer In" + n +
                       " { " + (half ? "uvec2 " : "vec4 ") + data + "[]; };\n";
    if (half) {
      code += "vec4 wide" + n + "(uint i) { uvec2 w = " + data + "[i >> 2]; return " +
              "uintBitsToFloat(uvec4(w.x << 16, w.x & 0xffff0000u, w.y << 16, w.y & 0xffff0000u)); }\n";
      code += "float in" + n + "(uint i) { return wide" + n + "(i)[i & 3u]; }\n";
    } else {
      code += "vec4 wide" + n + "(uint i) { return " + data + "[i >> 2]; }\n";
      code += "float in" + n + "(uint i) { return " + data + "[i >> 2][i & 3u]; }\n";
    }
    return code;
  }

  const Graph& graph_;
  const Op& op_;
  const Shape& outputShape_;
  std::vector<TensorId> inputs_;
  std::string steps_;
  bool usesGelu_ = false;
  std::vector<bool> wideInputs_;  // By binding. Missing means no.
  bool wideOutput_ = false;
};

}  // namespace

Kernel generateKernel(const Graph& graph, const Op& op) { return Generator(graph, op).generate(); }

}  // namespace mlc
