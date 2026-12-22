#pragma once

#include <memory>
#include <vector>

#include "model/bundle.h"
#include "vulkan/buffer.h"
#include "vulkan/commands.h"
#include "vulkan/context.h"
#include "vulkan/pipeline.h"

namespace mlc {

// A bundle on the GPU, ready to run. The commands are recorded once and
// submitted again for every run.
class Model {
 public:
  Model(const vk::Context& context, const Bundle& bundle);

  // Copies one input in. `data` must hold exactly that input's bytes.
  void setInput(std::size_t index, const std::vector<float>& data);

  // Runs every dispatch and waits for the GPU.
  void run();

  std::vector<float> output(std::size_t index) const;

  // GPU time of each dispatch in the last run. Empty without timestamps.
  std::vector<double> dispatchNanoseconds() const { return commands_.dispatchNanoseconds(); }

 private:
  Bundle bundle_;
  vk::Buffer weights_;
  vk::Buffer tensors_;
  std::vector<std::unique_ptr<vk::Pipeline>> pipelines_;
  vk::Commands commands_;
};

}  // namespace mlc
