#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "ir/graph.h"

namespace mlc {

// One compute dispatch: a shader with every size built in, and what it binds.
struct Kernel {
  std::string glsl;
  std::array<uint32_t, 3> groups;
  std::vector<TensorId> inputs;  // Bindings 0, 1, 2... in order.
  TensorId output;               // The last binding.
  int64_t work;                  // Roughly how many multiplications or element updates.
};

// Writes the shader for one operation of a verified graph.
Kernel generateKernel(const Graph& graph, const Op& op);

}  // namespace mlc
