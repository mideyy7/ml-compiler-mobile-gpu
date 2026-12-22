#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <span>
#include <vector>

#include "vulkan/buffer.h"
#include "vulkan/context.h"
#include "vulkan/pipeline.h"

namespace mlc::vk {

// Part of a buffer, bound to one shader binding. The offset must be a multiple
// of the device's minStorageBufferOffsetAlignment.
struct BufferRegion {
  const Buffer* buffer;
  VkDeviceSize offset = 0;
  VkDeviceSize bytes = VK_WHOLE_SIZE;
};

// Where to take GPU timestamps. Some GPUs must pause between dispatches to
// take one, which slows the whole run, so time per dispatch and total time are
// best measured in separate runs.
enum class Timestamps { Ends, EveryDispatch };

// Records a list of dispatches once, then runs it as often as needed.
class Commands {
 public:
  Commands(const Context& context, uint32_t maxDispatches,
           Timestamps timestamps = Timestamps::EveryDispatch);
  ~Commands();
  Commands(const Commands&) = delete;
  Commands& operator=(const Commands&) = delete;

  // Adds a dispatch followed by a barrier, so later dispatches and the CPU see
  // its writes. Regions are bound in order from binding 0.
  void dispatch(const Pipeline& pipeline, std::span<const BufferRegion> regions,
                const void* pushConstants, uint32_t groupsX, uint32_t groupsY = 1,
                uint32_t groupsZ = 1);

  // Ends recording. No dispatches can be added afterwards.
  void finish();

  // Submits the recorded work and blocks until the GPU is done.
  void run();

  // GPU time in the last run, in nanoseconds: one value per dispatch in
  // recording order, or a single value for the whole run with Timestamps::Ends.
  // Empty if the queue has no timestamp support.
  std::vector<double> gpuNanoseconds() const;

 private:
  void stamp(VkPipelineStageFlagBits stage);
  void destroy();

  VkDevice device_;
  VkQueue queue_;
  uint32_t maxDispatches_;
  uint32_t dispatches_ = 0;
  Timestamps mode_;
  uint32_t stamps_ = 0;  // Written so far, including the one at the start.
  uint32_t timestampValidBits_;
  double nanosecondsPerTick_;
  VkQueryPool queries_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptors_ = VK_NULL_HANDLE;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer commands_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
};

}  // namespace mlc::vk
