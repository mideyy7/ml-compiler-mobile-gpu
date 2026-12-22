#pragma once

#include <string>

#include "ir/graph.h"

namespace mlc {

// A readable listing: inputs, weights, then one line per operation.
std::string print(const Graph& graph);

}  // namespace mlc
