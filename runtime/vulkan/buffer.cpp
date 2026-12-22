#include "vulkan/buffer.h"

#include <cstring>
#include <stdexcept>

#include "vulkan/check.h"

namespace mlc::vk {
namespace {

uint32_t findMemoryType(const Context& context, uint32_t allowedTypes) {
  const VkMemoryPropertyFlags required =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  // Prefer memory that is also local to the GPU, then accept any visible type.
  for (VkMemoryPropertyFlags wanted :
       {required | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, required}) {
    for (uint32_t i = 0; i < context.memory().memoryTypeCount; ++i) {
      const bool allowed = (allowedTypes & (1u << i)) != 0;
      const VkMemoryPropertyFlags flags = context.memory().memoryTypes[i].propertyFlags;
      if (allowed && (flags & wanted) == wanted) return i;
    }
  }
  throw std::runtime_error("no CPU-visible memory type for a storage buffer");
}

}  // namespace

Buffer::Buffer(const Context& context, VkDeviceSize bytes)
    : device_(context.device()), size_(bytes) {
  try {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_, &info, nullptr, &buffer_), "vkCreateBuffer");

    VkMemoryRequirements needs;
    vkGetBufferMemoryRequirements(device_, buffer_, &needs);
    VkMemoryAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.allocationSize = needs.size;
    allocation.memoryTypeIndex = findMemoryType(context, needs.memoryTypeBits);
    check(vkAllocateMemory(device_, &allocation, nullptr, &memory_), "vkAllocateMemory");
    check(vkBindBufferMemory(device_, buffer_, memory_, 0), "vkBindBufferMemory");
    check(vkMapMemory(device_, memory_, 0, VK_WHOLE_SIZE, 0, &mapped_), "vkMapMemory");
  } catch (...) {
    destroy();
    throw;
  }
}

Buffer::~Buffer() { destroy(); }

void Buffer::destroy() {
  if (buffer_ != VK_NULL_HANDLE) vkDestroyBuffer(device_, buffer_, nullptr);
  if (memory_ != VK_NULL_HANDLE) vkFreeMemory(device_, memory_, nullptr);
}

void Buffer::checkRange(std::size_t bytes, std::size_t offset) const {
  if (offset > size_ || bytes > size_ - offset) {
    throw std::out_of_range("access outside a Vulkan buffer");
  }
}

void Buffer::write(const void* source, std::size_t bytes, std::size_t offset) {
  checkRange(bytes, offset);
  std::memcpy(static_cast<char*>(mapped_) + offset, source, bytes);
}

void Buffer::read(void* destination, std::size_t bytes, std::size_t offset) const {
  checkRange(bytes, offset);
  std::memcpy(destination, static_cast<const char*>(mapped_) + offset, bytes);
}

}  // namespace mlc::vk
