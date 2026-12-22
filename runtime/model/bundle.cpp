#include "model/bundle.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "support/json.h"

namespace mlc {
namespace {

constexpr int64_t kFormatVersion = 1;

std::string readFile(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path.string());
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

void check(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("damaged bundle: " + what);
}

Bundle::Region parseRegion(const Json& json, const Bundle& bundle) {
  const std::string& buffer = json.at("buffer").asString();
  check(buffer == "weights" || buffer == "tensors", "unknown buffer '" + buffer + "'");
  const Bundle::Region region{buffer == "weights", json.at("offset").asInteger(),
                              json.at("bytes").asInteger()};
  const int64_t size = region.weights ? bundle.weightsBytes : bundle.tensorsBytes;
  check(region.offset >= 0 && region.bytes > 0 && region.bytes <= size &&
            region.offset <= size - region.bytes,
        "a region lies outside its buffer");
  return region;
}

std::vector<Bundle::Port> parsePorts(const Json& json, const Bundle& bundle) {
  std::vector<Bundle::Port> ports;
  for (const Json& item : json.asArray()) {
    ports.push_back({item.at("name").asString(), parseRegion(item.at("region"), bundle)});
    check(!ports.back().region.weights, "an input or output lies in the weights");
  }
  return ports;
}

}  // namespace

Bundle loadBundle(const std::filesystem::path& directory) {
  const Json json = Json::parse(readFile(directory / "bundle.json"));
  check(json.at("format_version").asInteger() == kFormatVersion, "unknown format version");

  Bundle bundle;
  bundle.name = json.at("name").asString();
  bundle.tensorsBytes = json.at("tensors_bytes").asInteger();
  bundle.tensorsBytesWithoutReuse = json.at("tensors_bytes_without_reuse").asInteger();
  bundle.tensorsBytesLowerBound = json.at("tensors_bytes_lower_bound").asInteger();
  bundle.weightsBytes = json.at("weights_bytes").asInteger();
  bundle.weightsFile = directory / "weights.bin";
  check(static_cast<int64_t>(std::filesystem::file_size(bundle.weightsFile)) == bundle.weightsBytes,
        "weights.bin has the wrong size");
  bundle.inputs = parsePorts(json.at("inputs"), bundle);
  bundle.outputs = parsePorts(json.at("outputs"), bundle);

  for (const Json& item : json.at("weights").asArray()) {
    Bundle::Weight weight{item.at("name").asString(), item.at("dtype").asString(), {},
                          parseRegion(item.at("region"), bundle)};
    int64_t elements = 1;
    for (const Json& size : item.at("shape").asArray()) {
      weight.shape.push_back(size.asInteger());
      elements *= weight.shape.back();
    }
    check(weight.type == "f32" || weight.type == "bf16", "a weight has an unknown type");
    check(elements > 0 && elements <= weight.region.bytes / (weight.type == "f32" ? 4 : 2),
          "a weight does not fit its region");
    bundle.weights.push_back(std::move(weight));
  }

  const std::string code = readFile(directory / "shaders.bin");
  for (const Json& item : json.at("shaders").asArray()) {
    const int64_t offset = item.at("offset").asInteger();
    const int64_t bytes = item.at("bytes").asInteger();
    const auto size = static_cast<int64_t>(code.size());
    check(offset >= 0 && bytes > 0 && bytes % 4 == 0 && bytes <= size && offset <= size - bytes,
          "a shader lies outside shaders.bin");
    std::vector<uint32_t> words(static_cast<std::size_t>(bytes) / 4);
    code.copy(reinterpret_cast<char*>(words.data()), static_cast<std::size_t>(bytes),
              static_cast<std::size_t>(offset));
    bundle.shaders.push_back(std::move(words));
  }

  for (const Json& item : json.at("dispatches").asArray()) {
    Bundle::Dispatch dispatch;
    dispatch.name = item.at("name").asString();
    dispatch.output = item.at("output").asString();
    const int64_t shader = item.at("shader").asInteger();
    check(shader >= 0 && static_cast<std::size_t>(shader) < bundle.shaders.size(),
          "a dispatch uses a missing shader");
    dispatch.shader = static_cast<std::size_t>(shader);
    const Json::Array& groups = item.at("groups").asArray();
    check(groups.size() == 3, "a dispatch needs 3 group counts");
    for (std::size_t i = 0; i < 3; ++i) {
      const int64_t count = groups[i].asInteger();
      check(count > 0 && count <= 65535, "a group count is out of range");
      dispatch.groups[i] = static_cast<uint32_t>(count);
    }
    dispatch.work = item.at("work").asInteger();
    check(dispatch.work > 0, "a dispatch does no work");
    for (const Json& binding : item.at("bindings").asArray()) {
      dispatch.bindings.push_back(parseRegion(binding, bundle));
    }
    bundle.dispatches.push_back(std::move(dispatch));
  }
  check(!bundle.dispatches.empty(), "there is nothing to run");
  return bundle;
}

}  // namespace mlc
