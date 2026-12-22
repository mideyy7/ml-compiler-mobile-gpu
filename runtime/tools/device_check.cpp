// Milestone 0: can this device run our kind of shader, and can we time it?
//
// Usage: device_check [--validate] [--csv FILE]
// Exits with 0 only if the shader output is correct and timestamps work.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vulkan/buffer.h"
#include "vulkan/commands.h"
#include "vulkan/context.h"
#include "vulkan/pipeline.h"

namespace {

constexpr uint32_t kShader[] = {
#include "device_check.spv.inc"
};
constexpr uint32_t kCount = 1u << 20;
constexpr uint32_t kLocalSize = 64;  // Matches local_size_x in device_check.comp.

struct Params {
  uint32_t count;
  float scale;
};

using Report = std::vector<std::pair<std::string, std::string>>;

std::string version(uint32_t v) {
  return std::to_string(VK_API_VERSION_MAJOR(v)) + "." + std::to_string(VK_API_VERSION_MINOR(v)) +
         "." + std::to_string(VK_API_VERSION_PATCH(v));
}

void describeDevice(const mlc::vk::Context& context, Report& report) {
  const auto& properties = context.properties();
  const auto& limits = properties.limits;
  VkDeviceSize largestHeap = 0;
  for (uint32_t i = 0; i < context.memory().memoryHeapCount; ++i) {
    largestHeap = std::max(largestHeap, context.memory().memoryHeaps[i].size);
  }
  report.emplace_back("device", properties.deviceName);
  report.emplace_back("vulkan_api", version(properties.apiVersion));
  // Vendors pack this number differently, so it is kept raw.
  report.emplace_back("driver_version_raw", std::to_string(properties.driverVersion));
  report.emplace_back("timestamp_valid_bits", std::to_string(context.timestampValidBits()));
  report.emplace_back("timestamp_period_ns", std::to_string(limits.timestampPeriod));
  report.emplace_back("max_storage_buffer_bytes", std::to_string(limits.maxStorageBufferRange));
  report.emplace_back("storage_offset_alignment",
                      std::to_string(limits.minStorageBufferOffsetAlignment));
  report.emplace_back("max_push_constant_bytes", std::to_string(limits.maxPushConstantsSize));
  report.emplace_back("max_shared_memory_bytes",
                      std::to_string(limits.maxComputeSharedMemorySize));
  report.emplace_back("max_workgroup_invocations",
                      std::to_string(limits.maxComputeWorkGroupInvocations));
  for (int axis = 0; axis < 3; ++axis) {
    report.emplace_back(std::string("max_workgroup_size_") + "xyz"[axis],
                        std::to_string(limits.maxComputeWorkGroupSize[axis]));
  }
  report.emplace_back("largest_heap_bytes", std::to_string(largestHeap));
}

// Runs the shader, records the outcome and returns whether everything passed.
bool runShader(const mlc::vk::Context& context, Report& report) {
  std::vector<float> a(kCount), b(kCount), result(kCount, -1.0f);
  for (uint32_t i = 0; i < kCount; ++i) {
    a[i] = static_cast<float>(i % 1000);
    b[i] = static_cast<float>(i % 7);
  }
  const std::size_t bytes = kCount * sizeof(float);
  mlc::vk::Buffer bufferA(context, bytes), bufferB(context, bytes), bufferResult(context, bytes);
  bufferA.write(a.data(), bytes);
  bufferB.write(b.data(), bytes);
  // Start from values the shader never produces, so a skipped run is caught.
  bufferResult.write(result.data(), bytes);

  const Params params{kCount, 3.0f};
  const mlc::vk::Pipeline pipeline(context, kShader, 3, sizeof(Params));
  mlc::vk::Commands commands(context, 1);
  const mlc::vk::BufferRegion regions[] = {{&bufferA}, {&bufferB}, {&bufferResult}};
  commands.dispatch(pipeline, regions, &params, kCount / kLocalSize);
  commands.finish();

  const auto start = std::chrono::steady_clock::now();
  commands.run();
  const std::chrono::duration<double, std::nano> total = std::chrono::steady_clock::now() - start;

  bufferResult.read(result.data(), bytes);
  uint32_t wrong = 0;
  for (uint32_t i = 0; i < kCount; ++i) {
    if (result[i] != a[i] * params.scale + b[i]) ++wrong;
  }

  // A usable timestamp is above zero and fits inside the CPU's measurement.
  const std::vector<double> gpu = commands.dispatchNanoseconds();
  const bool timed = !gpu.empty() && gpu[0] > 0 && gpu[0] <= total.count();

  report.emplace_back("elements", std::to_string(kCount));
  report.emplace_back("wrong_elements", std::to_string(wrong));
  report.emplace_back("gpu_us", gpu.empty() ? "unsupported" : std::to_string(gpu[0] / 1000));
  report.emplace_back("total_us", std::to_string(total.count() / 1000));
  report.emplace_back("shader_correct", wrong == 0 ? "yes" : "no");
  report.emplace_back("timestamps_work", timed ? "yes" : "no");
  return wrong == 0 && timed;
}

}  // namespace

int main(int argc, char** argv) {
  bool validate = false;
  std::string csvPath;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--validate") == 0) {
      validate = true;
    } else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
      csvPath = argv[++i];
    } else {
      std::fprintf(stderr, "usage: device_check [--validate] [--csv FILE]\n");
      return 2;
    }
  }

  try {
    const mlc::vk::Context context(validate);
    Report report;
    describeDevice(context, report);
    bool passed = runShader(context, report);
    if (validate) {
      report.emplace_back("validation_errors", std::to_string(context.validationErrors()));
      passed = passed && context.validationErrors() == 0;
    }

    for (const auto& [key, value] : report) std::printf("%-26s %s\n", key.c_str(), value.c_str());
    if (!csvPath.empty()) {
      std::ofstream csv(csvPath);
      csv << "key,value\n";
      for (const auto& [key, value] : report) csv << key << ',' << value << '\n';
      csv.close();
      if (!csv) throw std::runtime_error("could not write " + csvPath);
    }
    std::printf("\n%s\n", passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
