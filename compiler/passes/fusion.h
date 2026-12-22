#pragma once

#include "ir/graph.h"

namespace mlc {

// The most buffers one fused operation may bind, counting its output. The
// runtime allocates descriptors for this many per dispatch.
inline constexpr std::size_t kMaxBindings = 8;

// Merges producers into element-wise consumers, so that several operations run
// in one dispatch. A producer is merged into its consumer when:
//   1. the consumer is element-wise (Add, Mul or GELU),
//   2. the producer is element-wise or a MatMul,
//   3. the producer's output is used exactly once and is not a graph output,
//   4. the producer's output has the same shape as the consumer's output,
//   5. the merged operation stays within kMaxBindings.
// Rule 3 also prevents cycles: with a single user, no other path can lead from
// the producer to the consumer.
//
// Returns a new graph without the tensors that are no longer needed.
Graph fuse(const Graph& graph);

}  // namespace mlc
