#include "model/bundle.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "bundle/writer.h"
#include "import/importer.h"
#include "test.h"

using namespace mlc;

namespace {

const std::filesystem::path kModel = MLC_MODELS_DIR "/digit_mlp";
const std::filesystem::path kBundle = MLC_TEMPORARY_DIR "/bundle_test_files";

void write() {
  const Graph graph = loadModel(kModel);
  writeBundle(graph, planWithoutReuse(graph), kModel / "weights.bin", kBundle);
}

// Rewrites bundle.json with one piece of text changed.
void damage(const std::string& from, const std::string& to) {
  write();
  std::ostringstream text;
  text << std::ifstream(kBundle / "bundle.json").rdbuf();
  std::string json = text.str();
  const std::size_t at = json.find(from);
  if (at == std::string::npos) throw std::logic_error("test text not found: " + from);
  std::ofstream(kBundle / "bundle.json") << json.replace(at, from.size(), to);
}

}  // namespace

TEST(loads_what_the_compiler_writes) {
  write();
  const Bundle bundle = loadBundle(kBundle);
  CHECK(bundle.name == "digit_mlp");
  CHECK(bundle.dispatches.size() == 9);
  CHECK(bundle.dispatches[0].name == "MatMul");
  CHECK(bundle.dispatches[0].bindings.size() == 3);
  CHECK(bundle.dispatches[0].bindings[1].weights);
  CHECK(bundle.inputs.size() == 1 && bundle.inputs[0].region.bytes == 784 * 4);
  CHECK(bundle.outputs.size() == 1 && bundle.outputs[0].region.bytes == 10 * 4);
  CHECK(bundle.weights.size() == 6);
  CHECK(bundle.weights[0].name == "hidden1.weight.T" && bundle.weights[0].type == "f32");
  CHECK((bundle.weights[0].shape == std::vector<int64_t>{784, 128}));
  for (const auto& shader : bundle.shaders) CHECK(shader[0] == 0x07230203);
}

TEST(rejects_damaged_bundles) {
  damage("\"offset\": 0, \"bytes\": 3136", "\"offset\": 9999, \"bytes\": 3136");
  CHECK_THROWS(loadBundle(kBundle), "outside its buffer");
  damage("\"shader\": 8", "\"shader\": 9");
  CHECK_THROWS(loadBundle(kBundle), "missing shader");
  damage("\"format_version\": 1", "\"format_version\": 7");
  CHECK_THROWS(loadBundle(kBundle), "unknown format version");
  write();
  std::ofstream(kBundle / "weights.bin", std::ios::app) << "x";
  CHECK_THROWS(loadBundle(kBundle), "weights.bin has the wrong size");
}
