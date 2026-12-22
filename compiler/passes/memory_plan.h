#pragma once

#include <cstdint>
#include <vector>

#include "ir/graph.h"

namespace mlc {

// Vulkan lets a device ask for buffer offsets in multiples of up to 256 bytes,
// so this alignment works everywhere.
inline constexpr int64_t kBufferAlignment = 256;

int64_t alignUp(int64_t bytes);

// Where every input, intermediate and output lives inside one shared buffer.
struct MemoryPlan {
  std::vector<int64_t> offsets;  // By tensor id. -1 for weights, which live elsewhere.
  int64_t bytes = 0;             // Size of the whole buffer.
};

// The baseline: every tensor gets memory of its own and nothing is reused.
MemoryPlan planWithoutReuse(const Graph& graph);

// The operations during which a tensor's memory must be left alone, both ends
// included. Weights are not planned, so theirs mean nothing.
struct Lifetime {
  int first = 0;
  int last = -1;
};

// By tensor id. Graph inputs live from the first operation to the last, so a
// model can be run again without setting them again. Graph outputs live until
// the last operation, so they can be read afterwards.
std::vector<Lifetime> lifetimes(const Graph& graph);

// Lets tensors that are never needed at the same time share memory. Places the
// largest first, each at the lowest offset that is free for its whole lifetime.
MemoryPlan planWithReuse(const Graph& graph);

// The most memory that is live during any one operation, with sizes rounded up
// to the alignment. No plan can use less.
int64_t largestLiveBytes(const Graph& graph);

// Throws if running the graph with this plan would read memory that another
// tensor has overwritten, or go outside the buffer. Follows the operations one
// by one instead of using lifetimes, so it does not share the planner's mistakes.
void checkPlan(const Graph& graph, const MemoryPlan& plan);

}  // namespace mlc
