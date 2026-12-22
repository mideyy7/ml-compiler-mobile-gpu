#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace mlc {

// The contents of a bundle folder, checked but not yet on the GPU.
struct Bundle {
  struct Region {
    bool weights;  // In the weights buffer, otherwise in the tensors buffer.
    int64_t offset;
    int64_t bytes;
  };
  struct Port {
    std::string name;
    Region region;
  };
  struct Weight {
    std::string name;
    std::string type;  // "f32" or "bf16".
    std::vector<int64_t> shape;
    Region region;
  };
  struct Dispatch {
    std::string name;    // The operation, for example "MatMul".
    std::string output;  // The tensor it computes.
    std::size_t shader;
    std::array<uint32_t, 3> groups;
    int64_t work;  // Roughly how many multiplications or element updates.
    std::vector<Region> bindings;
  };

  std::string name;
  int64_t tensorsBytes;
  // Only for reports: what the memory planner started from, and the least that
  // any plan could use.
  int64_t tensorsBytesWithoutReuse;
  int64_t tensorsBytesLowerBound;
  int64_t weightsBytes;
  std::vector<Port> inputs;
  std::vector<Port> outputs;
  std::vector<Weight> weights;  // For uses outside the shaders, such as embedding lookup.
  std::vector<std::vector<uint32_t>> shaders;
  std::vector<Dispatch> dispatches;
  std::filesystem::path weightsFile;
};

// Throws if a file is missing, damaged, or refers to something out of range.
Bundle loadBundle(const std::filesystem::path& directory);

}  // namespace mlc
