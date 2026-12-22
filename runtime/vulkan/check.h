#pragma once

#include <vulkan/vulkan.h>

#include <stdexcept>
#include <string>

namespace mlc::vk {

// Throws with the failing call's name if a Vulkan call did not succeed.
inline void check(VkResult result, const char* what) {
  if (result != VK_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed with VkResult " +
                             std::to_string(static_cast<int>(result)));
  }
}

}  // namespace mlc::vk
