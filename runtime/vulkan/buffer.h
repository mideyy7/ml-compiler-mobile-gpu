#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>

#include "vulkan/context.h"

namespace mlc::vk {

// A storage buffer the CPU can also read and write. Phones and Apple laptops
// share one memory between CPU and GPU, so no staging copy is needed.
class Buffer {
 public:
  Buffer(const Context& context, VkDeviceSize bytes);
  ~Buffer();
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  VkBuffer handle() const { return buffer_; }
  VkDeviceSize size() const { return size_; }

  // Both throw if the range falls outside the buffer.
  void write(const void* source, std::size_t bytes, std::size_t offset = 0);
  void read(void* destination, std::size_t bytes, std::size_t offset = 0) const;

 private:
  void destroy();
  void checkRange(std::size_t bytes, std::size_t offset) const;

  VkDevice device_;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  VkDeviceSize size_;
  void* mapped_ = nullptr;
};

}  // namespace mlc::vk
