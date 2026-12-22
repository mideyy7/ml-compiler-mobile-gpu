#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

namespace mlc::vk {

// Owns the Vulkan instance, the logical device and one compute queue.
class Context {
 public:
  // With `validation` on, the Khronos validation layer must be installed;
  // every error it reports is printed and counted.
  explicit Context(bool validation = false);
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  VkPhysicalDevice physicalDevice() const { return physical_; }
  VkDevice device() const { return device_; }
  VkQueue queue() const { return queue_; }
  uint32_t queueFamily() const { return queueFamily_; }

  const VkPhysicalDeviceProperties& properties() const { return properties_; }
  const VkPhysicalDeviceMemoryProperties& memory() const { return memory_; }

  // Meaningful bits in a timestamp on our queue. 0 means no timestamp support.
  uint32_t timestampValidBits() const { return timestampValidBits_; }

  uint32_t validationErrors() const { return validationErrors_; }

 private:
  void createInstance(bool validation);
  void pickDevice();
  void createDevice();
  void destroy();

  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t queueFamily_ = 0;
  uint32_t timestampValidBits_ = 0;
  uint32_t validationErrors_ = 0;
  VkPhysicalDeviceProperties properties_{};
  VkPhysicalDeviceMemoryProperties memory_{};
};

}  // namespace mlc::vk
