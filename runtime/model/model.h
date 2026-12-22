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
  Model(const vk::Context& context, const Bundle& bundle,
        vk::Timestamps timestamps = vk::Timestamps::Ends);

  // Copies one input in. `data` must hold exactly that input's bytes.
  void setInput(std::size_t index, const std::vector<float>& data);

  // Runs every dispatch and waits for the GPU.
  void run();

  std::vector<float> output(std::size_t index) const;

  // Copies part of the weights buffer, for uses outside the shaders.
  void readWeights(int64_t offset, void* data, std::size_t bytes) const {
    weights_.read(data, bytes, static_cast<std::size_t>(offset));
  }

  // See vk::Commands::gpuNanoseconds.
  std::vector<double> gpuNanoseconds() const { return commands_.gpuNanoseconds(); }

 private:
  Bundle bundle_;
  vk::Buffer weights_;
  vk::Buffer tensors_;
  std::vector<std::unique_ptr<vk::Pipeline>> pipelines_;
  vk::Commands commands_;
};

}  // namespace mlc
