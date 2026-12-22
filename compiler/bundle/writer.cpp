#include "bundle/writer.h"

#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "codegen/kernel.h"
#include "codegen/spirv.h"

namespace mlc {
namespace {

std::ofstream create(const std::filesystem::path& path) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  if (!file) throw std::runtime_error("cannot write " + path.string());
  return file;
}

void finish(std::ofstream& file, const std::filesystem::path& path) {
  file.close();
  if (!file) throw std::runtime_error("could not finish writing " + path.string());
}

std::string quoted(const std::string& text) {
  std::string result = "\"";
  for (char c : text) {
    if (c == '"' || c == '\\') result += '\\';
    result += c;
  }
  return result + "\"";
}

// Copies the weights to their aligned places. Returns offsets by tensor id.
std::vector<int64_t> writeWeights(const Graph& graph, const std::filesystem::path& from,
                                  const std::filesystem::path& to, int64_t& totalBytes) {
  std::ifstream source(from, std::ios::binary);
  if (!source) throw std::runtime_error("cannot open " + from.string());
  std::ofstream target = create(to);

  std::vector<int64_t> offsets(graph.tensors.size(), -1);
  std::vector<char> data;
  totalBytes = 0;
  for (const Tensor& tensor : graph.tensors) {
    if (tensor.kind != TensorKind::Weight) continue;
    const int64_t bytes = tensor.bytes();
    data.assign(static_cast<std::size_t>(alignUp(bytes)), 0);
    source.seekg(tensor.weightOffset);
    if (!source.read(data.data(), bytes)) {
      throw std::runtime_error("cannot read weight '" + tensor.name + "'");
    }
    target.write(data.data(), static_cast<std::streamsize>(data.size()));
    offsets[static_cast<std::size_t>(tensor.id)] = totalBytes;
    totalBytes += static_cast<int64_t>(data.size());
  }
  finish(target, to);
  return offsets;
}

}  // namespace

void writeBundle(const Graph& graph, const MemoryPlan& plan,
                 const std::filesystem::path& weightsFile,
                 const std::filesystem::path& directory) {
  std::filesystem::create_directories(directory);
  int64_t weightsBytes = 0;
  const std::vector<int64_t> weightOffsets =
      writeWeights(graph, weightsFile, directory / "weights.bin", weightsBytes);

  const auto region = [&](TensorId id) {
    const Tensor& tensor = graph.tensor(id);
    const auto index = static_cast<std::size_t>(id);
    const bool weight = tensor.kind == TensorKind::Weight;
    std::ostringstream out;
    // Shaders read whole 32-bit words. Weights are padded, so there is room.
    out << "{\"buffer\": " << (weight ? "\"weights\"" : "\"tensors\"")
        << ", \"offset\": " << (weight ? weightOffsets : plan.offsets)[index]
        << ", \"bytes\": " << (tensor.bytes() + 3) / 4 * 4 << "}";
    return out.str();
  };

  // Operations that need the same shader share one copy of it.
  std::ofstream shaderFile = create(directory / "shaders.bin");
  std::map<std::string, std::size_t> shaderIndex;
  std::ostringstream shaders;
  std::ostringstream dispatches;
  int64_t shaderBytes = 0;
  for (std::size_t i = 0; i < graph.ops.size(); ++i) {
    const Op& op = graph.ops[i];
    const Kernel kernel = generateKernel(graph, op);
    const auto [found, isNew] = shaderIndex.emplace(kernel.glsl, shaderIndex.size());
    if (isNew) {
      const std::vector<uint32_t> spirv = compileToSpirv(kernel.glsl);
      const auto bytes = static_cast<int64_t>(spirv.size() * sizeof(uint32_t));
      shaderFile.write(reinterpret_cast<const char*>(spirv.data()), bytes);
      shaders << (found->second > 0 ? ",\n" : "") << "  {\"offset\": " << shaderBytes
              << ", \"bytes\": " << bytes << "}";
      shaderBytes += bytes;
    }

    dispatches << (i > 0 ? ",\n" : "") << "  {\"name\": " << quoted(op.label())
               << ", \"output\": " << quoted(graph.tensor(op.output).name)
               << ", \"shader\": " << found->second << ", \"groups\": [" << kernel.groups[0] << ", "
               << kernel.groups[1] << ", " << kernel.groups[2] << "], \"work\": " << kernel.work
               << ", \"bindings\": [";
    for (TensorId id : kernel.inputs) dispatches << region(id) << ", ";
    dispatches << region(kernel.output) << "]}";
  }
  finish(shaderFile, directory / "shaders.bin");

  const auto ports = [&](TensorKind kind) {
    std::ostringstream out;
    bool first = true;
    for (const Tensor& tensor : graph.tensors) {
      if (tensor.kind != kind) continue;
      out << (first ? "" : ",\n") << "  {\"name\": " << quoted(tensor.name)
          << ", \"region\": " << region(tensor.id) << "}";
      first = false;
    }
    return out.str();
  };

  std::ostringstream weights;
  for (const Tensor& tensor : graph.tensors) {
    if (tensor.kind != TensorKind::Weight) continue;
    weights << (weights.tellp() > 0 ? ",\n" : "") << "  {\"name\": " << quoted(tensor.name)
            << ", \"dtype\": " << quoted(toString(tensor.type)) << ", \"shape\": "
            << toString(tensor.shape) << ", \"region\": " << region(tensor.id) << "}";
  }

  std::ofstream json = create(directory / "bundle.json");
  json << "{\n\"format_version\": 1,\n\"name\": " << quoted(graph.name)
       << ",\n\"tensors_bytes\": " << plan.bytes
       << ",\n\"tensors_bytes_without_reuse\": " << planWithoutReuse(graph).bytes
       << ",\n\"tensors_bytes_lower_bound\": " << largestLiveBytes(graph) << ",\n\"weights_bytes\": " << weightsBytes
       << ",\n\"inputs\": [\n" << ports(TensorKind::Input) << "\n],\n\"outputs\": [\n"
       << ports(TensorKind::Output) << "\n],\n\"weights\": [\n" << weights.str() << "\n],\n\"shaders\": [\n" << shaders.str()
       << "\n],\n\"dispatches\": [\n" << dispatches.str() << "\n]\n}\n";
  finish(json, directory / "bundle.json");
}

}  // namespace mlc
