// The compiler's command line.
//
// Usage: mlc print MODEL_DIR                 load a model, verify it and list its graph
//        mlc compile MODEL_DIR BUNDLE_DIR    compile a model into a bundle for a device

#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "bundle/writer.h"
#include "import/importer.h"
#include "ir/printer.h"
#include "passes/memory_plan.h"

namespace {

int usage() {
  std::fprintf(stderr,
               "usage: mlc print MODEL_DIR\n"
               "       mlc compile MODEL_DIR BUNDLE_DIR\n");
  return 2;
}

void compile(const std::filesystem::path& model, const std::filesystem::path& bundle) {
  // Writing over the source model would destroy its weights.
  if (std::filesystem::exists(bundle / "model.json")) {
    throw std::runtime_error(bundle.string() + " holds a model, choose another folder");
  }
  const mlc::Graph graph = mlc::loadModel(model);
  const mlc::MemoryPlan plan = mlc::planWithoutReuse(graph);
  mlc::writeBundle(graph, plan, model / "weights.bin", bundle);
  std::printf("%s: %zu dispatches, %lld bytes of tensors\n", graph.name.c_str(), graph.ops.size(),
              static_cast<long long>(plan.bytes));
}

}  // namespace

int main(int argc, char** argv) {
  const std::string command = argc > 1 ? argv[1] : "";
  try {
    if (command == "print" && argc == 3) {
      std::fputs(mlc::print(mlc::loadModel(argv[2])).c_str(), stdout);
    } else if (command == "compile" && argc == 4) {
      compile(argv[2], argv[3]);
    } else {
      return usage();
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mlc: %s\n", error.what());
    return 1;
  }
}
