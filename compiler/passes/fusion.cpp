#include "passes/fusion.h"

#include <string>
#include <utility>
#include <vector>

namespace mlc {
namespace {

bool isElementWise(const Op& op) {
  if (op.type == OpType::Add || op.type == OpType::Mul) return true;
  return op.type == OpType::Gelu && op.attribute<std::string>("approximate") == "tanh";
}

// The producer's work, followed by the consumer as one more step.
// `slot` is the consumer input that the producer computed.
Op merge(const Op& producer, const Op& consumer, std::size_t slot) {
  Op merged = producer;
  merged.output = consumer.output;
  FusedStep step{consumer.type};
  if (consumer.inputs.size() == 2) {
    // Add and Mul give the same result either way round.
    step.operand = static_cast<int>(merged.inputs.size());
    merged.inputs.push_back(consumer.inputs[1 - slot]);
  }
  merged.fused.push_back(step);
  return merged;
}

// Drops tensors that nothing reads or writes any more and renumbers the rest.
Graph withoutUnusedTensors(const Graph& graph) {
  std::vector<bool> used(graph.tensors.size(), false);
  for (const Tensor& tensor : graph.tensors) {
    used[static_cast<std::size_t>(tensor.id)] =
        tensor.kind == TensorKind::Input || tensor.kind == TensorKind::Output;
  }
  for (const Op& op : graph.ops) {
    used[static_cast<std::size_t>(op.output)] = true;
    for (TensorId id : op.inputs) used[static_cast<std::size_t>(id)] = true;
  }

  Graph result{.name = graph.name, .tensors = {}, .ops = graph.ops};
  std::vector<TensorId> renumbered(graph.tensors.size(), -1);
  for (const Tensor& tensor : graph.tensors) {
    const auto id = static_cast<std::size_t>(tensor.id);
    if (used[id]) renumbered[id] = result.addTensor(tensor);
  }
  for (Op& op : result.ops) {
    op.output = renumbered[static_cast<std::size_t>(op.output)];
    for (TensorId& id : op.inputs) id = renumbered[static_cast<std::size_t>(id)];
  }
  return result;
}

}  // namespace

Graph fuse(const Graph& graph) {
  std::vector<int> uses(graph.tensors.size(), 0);
  std::vector<int> producer(graph.tensors.size(), -1);  // Index into ops, -1 if none.
  for (std::size_t i = 0; i < graph.ops.size(); ++i) {
    for (TensorId id : graph.ops[i].inputs) ++uses[static_cast<std::size_t>(id)];
    producer[static_cast<std::size_t>(graph.ops[i].output)] = static_cast<int>(i);
  }

  // Going in order, each producer has already absorbed everything it can. The
  // merged operation takes the consumer's place, where all inputs are ready.
  std::vector<Op> ops = graph.ops;
  std::vector<bool> absorbed(ops.size(), false);
  for (std::size_t i = 0; i < ops.size(); ++i) {
    if (!isElementWise(ops[i])) continue;                                          // Rule 1
    for (std::size_t slot = 0; slot < ops[i].inputs.size(); ++slot) {
      const Tensor& between = graph.tensor(ops[i].inputs[slot]);
      const auto id = static_cast<std::size_t>(between.id);
      if (producer[id] < 0) continue;
      const Op& source = ops[static_cast<std::size_t>(producer[id])];
      if (source.type != OpType::MatMul && !isElementWise(source)) continue;       // Rule 2
      if (uses[id] != 1 || between.kind != TensorKind::Intermediate) continue;     // Rule 3
      if (between.shape != graph.tensor(ops[i].output).shape) continue;            // Rule 4
      Op merged = merge(source, ops[i], slot);
      if (merged.inputs.size() + 1 > kMaxBindings) continue;                       // Rule 5
      absorbed[static_cast<std::size_t>(producer[id])] = true;
      ops[i] = std::move(merged);
      break;
    }
  }

  Graph result{.name = graph.name, .tensors = graph.tensors, .ops = {}};
  for (std::size_t i = 0; i < ops.size(); ++i) {
    if (!absorbed[i]) result.ops.push_back(std::move(ops[i]));
  }
  return withoutUnusedTensors(result);
}

}  // namespace mlc
