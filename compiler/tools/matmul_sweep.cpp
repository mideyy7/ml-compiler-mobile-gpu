// Writes a bundle that multiplies the same two matrices once per tiling, so that
// matmul_tune can compare tilings on a device.
//
// Usage: matmul_sweep BUNDLE_DIR BATCHxROWSxINNERxCOLUMNS f32|bf16 TILING...
//        e.g. matmul_sweep out 1x128x640x2048 bf16 4x4@8x8 4x8@8x8
//
// The first output comes from the naive MatMul, and the others are named after
// their tilings. A tiling that ends up as the same shader as an earlier one,
// because the matrix is smaller than its tile, is left out.

#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bundle/writer.h"
#include "codegen/kernel.h"
#include "ir/verifier.h"

namespace {

mlc::Shape parseShape(const std::string& text) {
  mlc::Shape shape(4);
  char x[3] = {};
  std::istringstream in(text);
  in >> shape[0] >> x[0] >> shape[1] >> x[1] >> shape[2] >> x[2] >> shape[3];
  std::string again;
  for (int64_t size : shape) again += (again.empty() ? "" : "x") + std::to_string(size);
  if (!in || again != text) throw std::runtime_error("'" + text + "' is not a shape");
  return shape;
}

// Random values of about the size of Gemma's weights.
void writeWeight(const std::filesystem::path& path, const mlc::Tensor& tensor) {
  std::ofstream file(path, std::ios::binary);
  std::mt19937 random(1);
  std::uniform_real_distribution<float> value(-0.1f, 0.1f);
  for (int64_t i = 0; i < mlc::elementCount(tensor.shape); ++i) {
    const float number = value(random);
    const char* bytes = reinterpret_cast<const char*>(&number);
    // A bf16 value is the upper half of an f32, which is the last two bytes.
    if (tensor.type == mlc::DataType::BF16) {
      file.write(bytes + 2, 2);
    } else {
      file.write(bytes, 4);
    }
  }
  file.close();
  if (!file) throw std::runtime_error("cannot write " + path.string());
}

void sweep(const std::filesystem::path& directory, const std::string& shapeText,
           const std::string& type, const std::vector<std::string>& tilings) {
  const mlc::Shape shape = parseShape(shapeText);
  mlc::Graph graph;
  graph.name = shapeText;
  const mlc::TensorId a = graph.addTensor(
      {.name = "a", .shape = {shape[0], shape[1], shape[2]}, .kind = mlc::TensorKind::Input});
  const mlc::TensorId b = graph.addTensor({.name = "b",
                                           .shape = {shape[2], shape[3]},
                                           .type = mlc::parseDataType(type),
                                           .kind = mlc::TensorKind::Weight});
  std::set<std::string> shaders;
  const auto add = [&](const std::string& name, std::optional<mlc::MatMulTiling> tiling) {
    mlc::Op op{.type = mlc::OpType::MatMul, .inputs = {a, b}, .attributes = {}, .tiling = tiling};
    op.output = graph.addTensor({.name = name,
                                 .shape = {shape[0], shape[1], shape[3]},
                                 .kind = mlc::TensorKind::Output});
    if (!shaders.insert(mlc::generateKernel(graph, op).glsl).second) {
      graph.tensors.pop_back();
      return;
    }
    graph.ops.push_back(op);
  };
  add("naive", std::nullopt);
  for (const std::string& tiling : tilings) add(tiling, mlc::parseTiling(tiling));
  mlc::verify(graph, "in matmul_sweep");

  std::filesystem::create_directories(directory);
  const std::filesystem::path weights = directory / "random.bin";
  writeWeight(weights, graph.tensor(b));
  mlc::writeBundle(graph, mlc::planWithoutReuse(graph), weights, directory);
  std::filesystem::remove(weights);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: matmul_sweep BUNDLE_DIR BATCHxROWSxINNERxCOLUMNS f32|bf16 TILING...\n");
    return 2;
  }
  try {
    sweep(argv[1], argv[2], argv[3], {argv + 4, argv + argc});
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "matmul_sweep: %s\n", error.what());
    return 1;
  }
}
