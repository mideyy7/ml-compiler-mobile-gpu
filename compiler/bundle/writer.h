#pragma once

#include <filesystem>

#include "ir/graph.h"
#include "passes/memory_plan.h"

namespace mlc {

// Writes everything a device needs to run the graph into `directory`:
//   bundle.json   dispatch order, buffer layout, inputs and outputs
//   shaders.bin   SPIR-V for every distinct shader, one after another
//   weights.bin   the weights, spaced out to satisfy buffer alignment
// `weightsFile` is the exporter's weights.bin.
void writeBundle(const Graph& graph, const MemoryPlan& plan,
                 const std::filesystem::path& weightsFile, const std::filesystem::path& directory);

}  // namespace mlc
