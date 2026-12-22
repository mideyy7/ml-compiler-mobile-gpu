#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <span>

#include "vulkan/context.h"

namespace mlc::vk {

// A compute shader whose set 0 holds `bufferCount` storage buffers at bindings
// 0, 1, 2..., plus an optional block of push constants.
class Pipeline {
 public:
  Pipeline(const Context& context, std::span<const uint32_t> spirv, uint32_t bufferCount,
           uint32_t pushConstantBytes);
  ~Pipeline();
  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;

  VkPipeline handle() const { return pipeline_; }
  VkPipelineLayout layout() const { return layout_; }
  VkDescriptorSetLayout setLayout() const { return setLayout_; }
  uint32_t bufferCount() const { return bufferCount_; }
  uint32_t pushConstantBytes() const { return pushConstantBytes_; }

 private:
  void destroy();

  VkDevice device_;
  uint32_t bufferCount_;
  uint32_t pushConstantBytes_;
  VkShaderModule module_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
};

}  // namespace mlc::vk
