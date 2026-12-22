// The compiler's command line.
//
// Usage: mlc print MODEL_DIR [--fusion]                      verify a model and list its graph
//        mlc compile MODEL_DIR BUNDLE_DIR [--fusion] [--memory]
//            [--matmul TILING]  compile a model for a device
//
// Passes are off unless they are named, so every combination can be measured.
// Every MatMul is naive unless --matmul gives a tiling, such as 4x8@8x8.

#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "bundle/writer.h"
#include "import/importer.h"
#include "ir/printer.h"
#include "ir/verifier.h"
#include "passes/fusion.h"
#include "passes/memory_plan.h"

namespace {

int usage() {
  std::fprintf(stderr,
               "usage: mlc print MODEL_DIR [--fusion]\n"
               "       mlc compile MODEL_DIR BUNDLE_DIR [--fusion] [--memory] [--matmul TILING]\n");
  return 2;
}

struct Options {
  std::vector<std::string> arguments;  // Everything that is not a switch.
  bool fusion = false;
  bool memory = false;
  std::optional<mlc::MatMulTiling> matmul;
};

mlc::Graph loadAndOptimise(const std::filesystem::path& model, const Options& options) {
  mlc::Graph graph = mlc::loadModel(model);
  if (options.fusion) {
    graph = mlc::fuse(graph);
    mlc::verify(graph, "after fusion");
  }
  for (mlc::Op& op : graph.ops) {
    if (op.type == mlc::OpType::MatMul) op.tiling = options.matmul;
  }
  return graph;
}

void compile(const Options& options) {
  const std::filesystem::path model = options.arguments[1];
  const std::filesystem::path bundle = options.arguments[2];
  // Writing over the source model would destroy its weights.
  if (std::filesystem::exists(bundle / "model.json")) {
    throw std::runtime_error(bundle.string() + " holds a model, choose another folder");
  }
  const mlc::Graph graph = loadAndOptimise(model, options);
  const mlc::MemoryPlan plan =
      options.memory ? mlc::planWithReuse(graph) : mlc::planWithoutReuse(graph);
  mlc::checkPlan(graph, plan);
  mlc::writeBundle(graph, plan, model / "weights.bin", bundle);
  std::printf("%s: %zu dispatches, %lld bytes of tensors (%lld without reuse, at least %lld)\n",
              graph.name.c_str(), graph.ops.size(), static_cast<long long>(plan.bytes),
              static_cast<long long>(mlc::planWithoutReuse(graph).bytes),
              static_cast<long long>(mlc::largestLiveBytes(graph)));
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if (argument == "--fusion") {
        options.fusion = true;
      } else if (argument == "--memory") {
        options.memory = true;
      } else if (argument == "--matmul" && i + 1 < argc) {
        options.matmul = mlc::parseTiling(argv[++i]);
      } else if (argument.rfind("--", 0) == 0) {
        return usage();
      } else {
        options.arguments.push_back(argument);
      }
    }
    const std::string command = options.arguments.empty() ? "" : options.arguments[0];
    if (command == "print" && options.arguments.size() == 2 && !options.memory) {
      std::fputs(mlc::print(loadAndOptimise(options.arguments[1], options)).c_str(), stdout);
    } else if (command == "compile" && options.arguments.size() == 3) {
      compile(options);
    } else {
      return usage();
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mlc: %s\n", error.what());
    return 1;
  }
}
