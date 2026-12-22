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

}  // namespace mlc
