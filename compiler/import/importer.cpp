#include "import/importer.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ir/shape_inference.h"
#include "ir/verifier.h"
#include "support/json.h"

namespace mlc {
namespace {

constexpr int64_t kFormatVersion = 1;

std::vector<int64_t> integers(const Json& json) {
  std::vector<int64_t> result;
  for (const Json& item : json.asArray()) result.push_back(item.asInteger());
  return result;
}

Attribute attribute(const Json& json) {
  if (json.isInteger()) return json.asInteger();
  if (json.isString()) return json.asString();
  if (json.isArray()) return integers(json);
  return json.asNumber();
}

void checkWeight(const Tensor& tensor, int64_t weightsBytes) {
  const int64_t bytes = tensor.bytes();
  if (tensor.weightOffset < 0 || tensor.weightOffset % byteSize(tensor.type) != 0 ||
      bytes > weightsBytes || tensor.weightOffset > weightsBytes - bytes) {
    throw std::runtime_error("weight '" + tensor.name + "' needs " + std::to_string(bytes) +
                             " bytes at offset " + std::to_string(tensor.weightOffset) +
                             ", which does not fit weights.bin (" + std::to_string(weightsBytes) +
                             " bytes)");
  }
}

}  // namespace

Graph importModel(const std::string& text, int64_t weightsBytes) {
  const Json json = Json::parse(text);
  const int64_t version = json.at("format_version").asInteger();
  if (version != kFormatVersion) {
    throw std::runtime_error("model.json has format version " + std::to_string(version) +
                             ", but this compiler reads version " + std::to_string(kFormatVersion));
  }

  Graph graph{.name = json.at("name").asString(), .tensors = {}, .ops = {}};
  std::vector<bool> shapeKnown;
  for (const Json& item : json.at("tensors").asArray()) {
    Tensor tensor;
    tensor.name = item.at("name").asString();
    tensor.kind = parseTensorKind(item.at("kind").asString());
    tensor.type = parseDataType(item.at("dtype").asString());
    const bool computed =
        tensor.kind == TensorKind::Intermediate || tensor.kind == TensorKind::Output;
    // Inputs and weights must state their shape. Computed tensors may omit it.
    shapeKnown.push_back(!computed || item.has("shape"));
    if (shapeKnown.back()) tensor.shape = integers(item.at("shape"));
    if (tensor.kind == TensorKind::Weight) {
      tensor.weightOffset = item.at("offset").asInteger();
      checkWeight(tensor, weightsBytes);
    }
    graph.addTensor(std::move(tensor));
  }

  for (const Json& item : json.at("ops").asArray()) {
    Op op;
    op.type = parseOpType(item.at("type").asString());
    for (int64_t id : integers(item.at("inputs"))) op.inputs.push_back(static_cast<TensorId>(id));
    op.output = static_cast<TensorId>(item.at("output").asInteger());
    for (const auto& [name, value] : item.at("attributes").asObject()) {
      op.attributes.emplace(name, attribute(value));
    }

    Tensor& output = graph.tensor(op.output);
    if (!shapeKnown[static_cast<std::size_t>(op.output)]) {
      std::vector<Shape> shapes;
      for (TensorId id : op.inputs) shapes.push_back(graph.tensor(id).shape);
      output.shape = inferShape(op, shapes);
      shapeKnown[static_cast<std::size_t>(op.output)] = true;
    }
    graph.ops.push_back(std::move(op));
  }

  verify(graph, "after import");
  return graph;
}

Graph loadModel(const std::filesystem::path& directory) {
  const std::filesystem::path path = directory / "model.json";
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open " + path.string());
  std::ostringstream text;
  text << file.rdbuf();
  const auto weightsBytes = std::filesystem::file_size(directory / "weights.bin");
  return importModel(text.str(), static_cast<int64_t>(weightsBytes));
}

}  // namespace mlc
