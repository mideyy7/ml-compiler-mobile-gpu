#include "codegen/index.h"

#include <stdexcept>
#include <vector>

#include "ir/shape_inference.h"

namespace mlc {
namespace {

// Neighbouring dimensions that behave alike, merged into one.
struct Run {
  int64_t size;
  bool repeated;  // The operand has size 1 here, so its index does not move.
};

std::string literal(int64_t value) { return std::to_string(value) + "u"; }

}  // namespace

std::string broadcastIndex(const Shape& operand, const Shape& output, const std::string& index) {
  if (broadcast(operand, output) != output) {
    throw std::invalid_argument("cannot index " + toString(operand) + " as " + toString(output));
  }

  std::vector<Run> runs;  // Innermost first.
  for (std::size_t i = 0; i < output.size(); ++i) {
    const int64_t size = output[output.size() - 1 - i];
    if (size == 1) continue;
    const int64_t own = i < operand.size() ? operand[operand.size() - 1 - i] : 1;
    const bool repeated = own == 1;
    if (!runs.empty() && runs.back().repeated == repeated) {
      runs.back().size *= size;
    } else {
      runs.push_back({size, repeated});
    }
  }

  std::string expression;
  int64_t outputStride = 1;
  int64_t operandStride = 1;
  for (std::size_t i = 0; i < runs.size(); ++i) {
    if (!runs[i].repeated) {
      std::string term = index;
      if (outputStride > 1) term = "(" + term + " / " + literal(outputStride) + ")";
      // The outermost run cannot overflow its size, so it needs no remainder.
      if (i + 1 < runs.size()) term = "(" + term + " % " + literal(runs[i].size) + ")";
      if (operandStride > 1) term += " * " + literal(operandStride);
      expression = expression.empty() ? term : term + " + " + expression;
      operandStride *= runs[i].size;
    }
    outputStride *= runs[i].size;
  }
  return expression.empty() ? "0u" : expression;
}

}  // namespace mlc
