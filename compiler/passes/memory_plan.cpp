#include "passes/memory_plan.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace mlc {
namespace {

std::size_t at(TensorId id) { return static_cast<std::size_t>(id); }

// Ids of everything that lives in the shared buffer.
std::vector<TensorId> plannedTensors(const Graph& graph) {
  std::vector<TensorId> ids;
  for (const Tensor& tensor : graph.tensors) {
    if (tensor.kind != TensorKind::Weight) ids.push_back(tensor.id);
  }
  return ids;
}

}  // namespace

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

std::vector<Lifetime> lifetimes(const Graph& graph) {
  const int end = static_cast<int>(graph.ops.size()) - 1;
  std::vector<Lifetime> result(graph.tensors.size());
  for (int i = 0; i <= end; ++i) {
    const Op& op = graph.ops[static_cast<std::size_t>(i)];
    // A result that nothing reads is still written, so it lives for one operation.
    result[at(op.output)] = {i, i};
    for (TensorId id : op.inputs) result[at(id)].last = i;
  }
  for (const Tensor& tensor : graph.tensors) {
    if (tensor.kind == TensorKind::Input) result[at(tensor.id)] = {0, end};
    if (tensor.kind == TensorKind::Output) result[at(tensor.id)].last = end;
  }
  return result;
}

MemoryPlan planWithReuse(const Graph& graph) {
  const std::vector<Lifetime> live = lifetimes(graph);
  std::vector<TensorId> order = plannedTensors(graph);
  std::stable_sort(order.begin(), order.end(), [&](TensorId a, TensorId b) {
    return graph.tensor(a).bytes() > graph.tensor(b).bytes();
  });

  struct Block {
    int64_t begin, end;
  };
  MemoryPlan plan;
  plan.offsets.assign(graph.tensors.size(), -1);
  std::vector<TensorId> placed;
  for (TensorId id : order) {
    // Memory that is taken at some point while this tensor is alive.
    std::vector<Block> taken;
    for (TensorId other : placed) {
      const bool together =
          live[at(id)].first <= live[at(other)].last && live[at(other)].first <= live[at(id)].last;
      if (!together) continue;
      const int64_t begin = plan.offsets[at(other)];
      taken.push_back({begin, begin + alignUp(graph.tensor(other).bytes())});
    }
    std::sort(taken.begin(), taken.end(),
              [](const Block& a, const Block& b) { return a.begin < b.begin; });

    const int64_t size = alignUp(graph.tensor(id).bytes());
    int64_t offset = 0;
    for (const Block& block : taken) {
      if (offset + size <= block.begin) break;  // Fits in the gap before this block.
      offset = std::max(offset, block.end);
    }
    plan.offsets[at(id)] = offset;
    plan.bytes = std::max(plan.bytes, offset + size);
    placed.push_back(id);
  }
  return plan;
}

int64_t largestLiveBytes(const Graph& graph) {
  const std::vector<Lifetime> live = lifetimes(graph);
  int64_t largest = 0;
  for (int i = 0; i < static_cast<int>(graph.ops.size()); ++i) {
    int64_t total = 0;
    for (TensorId id : plannedTensors(graph)) {
      if (live[at(id)].first <= i && i <= live[at(id)].last) {
        total += alignUp(graph.tensor(id).bytes());
      }
    }
    largest = std::max(largest, total);
  }
  return largest;
}

void checkPlan(const Graph& graph, const MemoryPlan& plan) {
  const auto fail = [&](TensorId id, const std::string& problem) {
    throw std::runtime_error("bad memory plan: '" + graph.tensor(id).name + "' " + problem);
  };
  const std::vector<TensorId> planned = plannedTensors(graph);
  if (plan.offsets.size() != graph.tensors.size()) {
    throw std::runtime_error("bad memory plan: wrong number of tensors");
  }
  for (TensorId id : planned) {
    const int64_t offset = plan.offsets[at(id)];
    if (offset < 0 || offset % kBufferAlignment != 0) fail(id, "is not aligned");
    if (offset + graph.tensor(id).bytes() > plan.bytes) fail(id, "is outside the buffer");
  }

  const auto overlap = [&](TensorId a, TensorId b) {
    const int64_t beginA = plan.offsets[at(a)], beginB = plan.offsets[at(b)];
    return beginA < beginB + graph.tensor(b).bytes() && beginB < beginA + graph.tensor(a).bytes();
  };
  // Whether each tensor's memory holds its own values at this moment.
  std::vector<bool> intact(graph.tensors.size(), false);
  const auto write = [&](TensorId id) {
    for (TensorId other : planned) {
      if (other != id && overlap(id, other)) intact[at(other)] = false;
    }
    intact[at(id)] = true;
  };
  const auto needIntact = [&](TensorId id, const std::string& when) {
    if (graph.tensor(id).kind != TensorKind::Weight && !intact[at(id)]) {
      fail(id, "is overwritten before " + when);
    }
  };

  for (TensorId id : planned) {
    if (graph.tensor(id).kind == TensorKind::Input) write(id);
  }
  for (const Op& op : graph.ops) {
    // Inputs must survive the write too: a shader reads and writes in any order.
    write(op.output);
    for (TensorId id : op.inputs) {
      needIntact(id, "'" + graph.tensor(op.output).name + "' has been computed");
    }
  }
  for (TensorId id : planned) {
    if (graph.tensor(id).kind != TensorKind::Intermediate) needIntact(id, "the end");
  }
}

}  // namespace mlc
