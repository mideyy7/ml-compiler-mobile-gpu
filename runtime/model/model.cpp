#include "model/model.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>

namespace mlc {
namespace {

// Copied in pieces, so a large file is never held in memory twice.
void upload(const std::filesystem::path& path, int64_t bytes, vk::Buffer& buffer) {
  std::ifstream file(path, std::ios::binary);
  std::vector<char> piece(std::size_t{1} << 20);
  for (int64_t done = 0; done < bytes;) {
    const int64_t size = std::min(bytes - done, static_cast<int64_t>(piece.size()));
    if (!file.read(piece.data(), size)) throw std::runtime_error("cannot read " + path.string());
    buffer.write(piece.data(), static_cast<std::size_t>(size), static_cast<std::size_t>(done));
    done += size;
  }
}

// Keeps every submission well under the time after which phones reset the GPU.
// The slowest one we use, an Adreno 610, does this much in about 0.2 seconds.
constexpr int64_t kWorkPerSubmission = int64_t{1} << 28;

}  // namespace

// Vulkan does not allow empty buffers, but a graph without weights is fine.
Model::Model(const vk::Context& context, const Bundle& bundle, vk::Timestamps timestamps)
    : bundle_(bundle),
      weights_(context, static_cast<VkDeviceSize>(std::max<int64_t>(bundle.weightsBytes, 4))),
      tensors_(context, static_cast<VkDeviceSize>(bundle.tensorsBytes)),
      commands_(context, static_cast<uint32_t>(bundle.dispatches.size()), timestamps) {
  upload(bundle_.weightsFile, bundle_.weightsBytes, weights_);

  pipelines_.resize(bundle_.shaders.size());
  int64_t work = 0;
  for (const Bundle::Dispatch& dispatch : bundle_.dispatches) {
    if (work > 0 && work + dispatch.work > kWorkPerSubmission) {
      commands_.split();
      work = 0;
    }
    work += dispatch.work;
    auto& pipeline = pipelines_[dispatch.shader];
    if (!pipeline) {
      pipeline = std::make_unique<vk::Pipeline>(context, bundle_.shaders[dispatch.shader],
                                                static_cast<uint32_t>(dispatch.bindings.size()), 0);
    }
    std::vector<vk::BufferRegion> regions;
    for (const Bundle::Region& region : dispatch.bindings) {
      regions.push_back({region.weights ? &weights_ : &tensors_,
                         static_cast<VkDeviceSize>(region.offset),
                         static_cast<VkDeviceSize>(region.bytes)});
    }
    commands_.dispatch(*pipeline, regions, nullptr, dispatch.groups[0], dispatch.groups[1],
                       dispatch.groups[2]);
  }
  commands_.finish();
}

void Model::setInput(std::size_t index, const std::vector<float>& data) {
  const Bundle::Port& input = bundle_.inputs.at(index);
  const std::size_t bytes = data.size() * sizeof(float);
  if (bytes != static_cast<std::size_t>(input.region.bytes)) {
    throw std::invalid_argument("input '" + input.name + "' needs " +
                                std::to_string(input.region.bytes) + " bytes, got " +
                                std::to_string(bytes));
  }
  tensors_.write(data.data(), bytes, static_cast<std::size_t>(input.region.offset));
}

void Model::run() { commands_.run(); }

std::vector<float> Model::output(std::size_t index) const {
  const Bundle::Region& region = bundle_.outputs.at(index).region;
  std::vector<float> data(static_cast<std::size_t>(region.bytes) / sizeof(float));
  tensors_.read(data.data(), static_cast<std::size_t>(region.bytes),
                static_cast<std::size_t>(region.offset));
  return data;
}

}  // namespace mlc
