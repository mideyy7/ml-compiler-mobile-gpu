#include "passes/memory_plan.h"

namespace mlc {

int64_t alignUp(int64_t bytes) {
  return (bytes + kBufferAlignment - 1) / kBufferAlignment * kBufferAlignment;
}

MemoryPlan planWithoutReuse(const Graph& graph) {
  MemoryPlan plan;
  for (const Tensor& tensor : graph.tensors) {
    if (tensor.kind == TensorKind::Weight) {
      plan.offsets.push_back(-1);
      continue;
    }
    plan.offsets.push_back(plan.bytes);
    plan.bytes += alignUp(tensor.bytes());
  }
  return plan;
}

}  // namespace mlc
