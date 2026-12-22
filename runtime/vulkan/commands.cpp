#include "vulkan/commands.h"

#include <stdexcept>
#include <string>

#include "vulkan/check.h"

namespace mlc::vk {
namespace {
constexpr uint32_t kMaxBuffersPerDispatch = 8;
}

Commands::Commands(const Context& context, uint32_t maxDispatches, Timestamps timestamps)
    : device_(context.device()), queue_(context.queue()), maxDispatches_(maxDispatches),
      mode_(timestamps),
      timestampValidBits_(context.timestampValidBits()),
      nanosecondsPerTick_(context.properties().limits.timestampPeriod),
      completed_(context, maxDispatches * sizeof(uint32_t)) {
  try {
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                              maxDispatches * kMaxBuffersPerDispatch};
    VkDescriptorPoolCreateInfo descriptors{};
    descriptors.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptors.maxSets = maxDispatches;
    descriptors.poolSizeCount = 1;
    descriptors.pPoolSizes = &size;
    check(vkCreateDescriptorPool(device_, &descriptors, nullptr, &descriptors_),
          "vkCreateDescriptorPool");

    VkCommandPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.queueFamilyIndex = context.queueFamily();
    check(vkCreateCommandPool(device_, &pool, nullptr, &pool_), "vkCreateCommandPool");

    VkFenceCreateInfo fence{};
    fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    check(vkCreateFence(device_, &fence, nullptr, &fence_), "vkCreateFence");

    begin();
    if (timestampValidBits_ > 0) {
      // One stamp before the first dispatch, then up to one after each.
      VkQueryPoolCreateInfo queries{};
      queries.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
      queries.queryCount = maxDispatches + 1;
      check(vkCreateQueryPool(device_, &queries, nullptr, &queries_), "vkCreateQueryPool");
      vkCmdResetQueryPool(commands_, queries_, 0, maxDispatches + 1);
      stamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }
  } catch (...) {
    destroy();
    throw;
  }
}

Commands::~Commands() { destroy(); }

void Commands::begin() {
  VkCommandBufferAllocateInfo allocation{};
  allocation.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocation.commandPool = pool_;
  allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocation.commandBufferCount = 1;
  check(vkAllocateCommandBuffers(device_, &allocation, &commands_), "vkAllocateCommandBuffers");
  submissions_.push_back(commands_);

  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  check(vkBeginCommandBuffer(commands_, &begin), "vkBeginCommandBuffer");
}

void Commands::end() {
  // The mark must come after the shaders, and be visible to the CPU.
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(commands_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
  vkCmdFillBuffer(commands_, completed_.handle(), (submissions_.size() - 1) * sizeof(uint32_t),
                  sizeof(uint32_t), 1);
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(commands_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                       &barrier, 0, nullptr, 0, nullptr);
  check(vkEndCommandBuffer(commands_), "vkEndCommandBuffer");
}

void Commands::split() {
  if (submissions_.size() == maxDispatches_) throw std::logic_error("too many submissions");
  end();
  begin();
}

void Commands::destroy() {
  if (queries_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, queries_, nullptr);
  if (fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, fence_, nullptr);
  if (pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, pool_, nullptr);
  if (descriptors_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, descriptors_, nullptr);
}

void Commands::dispatch(const Pipeline& pipeline, std::span<const BufferRegion> regions,
                        const void* pushConstants, uint32_t groupsX, uint32_t groupsY,
                        uint32_t groupsZ) {
  if (dispatches_ == maxDispatches_) throw std::logic_error("too many dispatches recorded");
  if (regions.size() != pipeline.bufferCount() || regions.size() > kMaxBuffersPerDispatch) {
    throw std::logic_error("wrong number of buffers for this pipeline");
  }

  VkDescriptorSetLayout setLayout = pipeline.setLayout();
  VkDescriptorSetAllocateInfo allocation{};
  allocation.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  allocation.descriptorPool = descriptors_;
  allocation.descriptorSetCount = 1;
  allocation.pSetLayouts = &setLayout;
  VkDescriptorSet set = VK_NULL_HANDLE;
  check(vkAllocateDescriptorSets(device_, &allocation, &set), "vkAllocateDescriptorSets");

  std::vector<VkDescriptorBufferInfo> infos(regions.size());
  std::vector<VkWriteDescriptorSet> writes(regions.size());
  for (uint32_t i = 0; i < regions.size(); ++i) {
    infos[i] = {regions[i].buffer->handle(), regions[i].offset, regions[i].bytes};
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

  vkCmdBindPipeline(commands_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
  vkCmdBindDescriptorSets(commands_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout(), 0, 1, &set,
                          0, nullptr);
  if (pipeline.pushConstantBytes() > 0) {
    vkCmdPushConstants(commands_, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       pipeline.pushConstantBytes(), pushConstants);
  }
  vkCmdDispatch(commands_, groupsX, groupsY, groupsZ);

  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask =
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(commands_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                       &barrier, 0, nullptr, 0, nullptr);
  ++dispatches_;
  if (mode_ == Timestamps::EveryDispatch) stamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

void Commands::stamp(VkPipelineStageFlagBits stage) {
  if (queries_ == VK_NULL_HANDLE) return;
  vkCmdWriteTimestamp(commands_, stage, queries_, stamps_++);
}

void Commands::finish() {
  if (mode_ == Timestamps::Ends) stamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  end();
}

void Commands::run() {
  std::vector<uint32_t> marks(submissions_.size(), 0);
  completed_.write(marks.data(), marks.size() * sizeof(uint32_t));
  for (const VkCommandBuffer& commands : submissions_) {
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commands;
    const bool last = &commands == &submissions_.back();
    check(vkQueueSubmit(queue_, 1, &submit, last ? fence_ : VK_NULL_HANDLE), "vkQueueSubmit");
  }
  check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
  completed_.read(marks.data(), marks.size() * sizeof(uint32_t));
  for (std::size_t i = 0; i < marks.size(); ++i) {
    if (marks[i] != 1) {
      throw std::runtime_error("the GPU gave up during submission " + std::to_string(i + 1) +
                               " of " + std::to_string(marks.size()) +
                               ", so the results are not valid");
    }
  }
}

std::vector<double> Commands::gpuNanoseconds() const {
  if (stamps_ < 2) return {};
  std::vector<uint64_t> ticks(stamps_);
  check(vkGetQueryPoolResults(device_, queries_, 0, stamps_,
                              ticks.size() * sizeof(uint64_t), ticks.data(), sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT),
        "vkGetQueryPoolResults");

  // Subtracting under the mask stays correct when a narrow counter wraps.
  const uint64_t mask =
      timestampValidBits_ >= 64 ? UINT64_MAX : (uint64_t{1} << timestampValidBits_) - 1;
  std::vector<double> result(stamps_ - 1);
  for (uint32_t i = 0; i < result.size(); ++i) {
    result[i] = static_cast<double>((ticks[i + 1] - ticks[i]) & mask) * nanosecondsPerTick_;
  }
  return result;
}

}  // namespace mlc::vk
