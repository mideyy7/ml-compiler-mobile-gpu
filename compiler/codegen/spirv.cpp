#include "codegen/spirv.h"

#include <shaderc/shaderc.hpp>
#include <sstream>
#include <stdexcept>

namespace mlc {

std::vector<uint32_t> compileToSpirv(const std::string& glsl) {
  const shaderc::Compiler compiler;
  shaderc::CompileOptions options;
  options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_0);
  options.SetOptimizationLevel(shaderc_optimization_level_performance);
  options.SetWarningsAsErrors();
  const auto result = compiler.CompileGlslToSpv(glsl, shaderc_compute_shader, "shader", options);
  if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
    std::ostringstream message;
    message << "a generated shader does not compile:\n" << result.GetErrorMessage();
    std::istringstream lines(glsl);
    std::string line;
    for (int number = 1; std::getline(lines, line); ++number) {
      message << number << ": " << line << "\n";
    }
    throw std::runtime_error(message.str());
  }
  return {result.begin(), result.end()};
}

}  // namespace mlc
