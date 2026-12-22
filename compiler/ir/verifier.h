#pragma once

#include <string>
#include <vector>

#include "ir/graph.h"

namespace mlc {

// Every problem found in the graph. Empty means the graph is valid.
std::vector<std::string> findProblems(const Graph& graph);

// Throws one error listing every problem. `stage` says when it ran, for
// example "after import", so a broken pass is easy to spot.
void verify(const Graph& graph, const std::string& stage);

}  // namespace mlc
