#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mlc {

// Compiles a GLSL compute shader to SPIR-V for Vulkan 1.0. Throws with the
// compiler's message and the numbered source if it does not compile.
std::vector<uint32_t> compileToSpirv(const std::string& glsl);

}  // namespace mlc
