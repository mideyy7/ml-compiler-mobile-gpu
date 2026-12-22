// Compares MatMul tilings on this GPU, with a bundle written by matmul_sweep.
//
// Usage: matmul_tune BUNDLE_DIR --csv FILE [--warmup 1] [--runs 5] [--repeat 1]
//
// Every run times all the tilings one after another, so a change in the GPU's
// clock speed affects them alike. Appends one row per tiling to --csv. Fails if
// any tiling's result differs from the naive MatMul's by more than our limits.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/bundle.h"
#include "model/model.h"
#include "support/compare.h"
#include "support/stats.h"
#include "vulkan/context.h"

namespace {

using Options = std::map<std::string, std::string>;

bool tune(const std::string& directory, const Options& options) {
  const mlc::Bundle bundle = mlc::loadBundle(directory);
  const mlc::vk::Context context;
  if (context.timestampValidBits() == 0) throw std::runtime_error("this GPU has no timestamps");
  mlc::Model model(context, bundle, mlc::vk::Timestamps::EveryDispatch);

  // Any values do, as long as they differ. Wrong indexing would go unseen otherwise.
  std::mt19937 random(2);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  std::vector<float> input(static_cast<std::size_t>(bundle.inputs.at(0).region.bytes) / 4);
  for (float& x : input) x = value(random);
  model.setInput(0, input);

  const int warmup = std::stoi(options.at("--warmup"));
  const int runs = std::stoi(options.at("--runs"));
  std::vector<std::vector<double>> times(bundle.dispatches.size());
  for (int run = -warmup; run < runs; ++run) {
    model.run();
    if (run < 0) continue;
    const std::vector<double> gpu = model.gpuNanoseconds();
    for (std::size_t i = 0; i < times.size(); ++i) times[i].push_back(gpu.at(i) / 1000);
  }

  const std::string path = options.at("--csv");
  const bool isNew = !std::filesystem::exists(path);
  std::ofstream csv(path, std::ios::app);
  if (isNew) csv << "device,shape,tiling,repeat,runs,gpu_median_us,gpu_min_us,gpu_max_us,correct\n";
  const std::vector<float> expected = model.output(0);
  std::size_t wrong = 0;
  std::size_t best = 0;
  for (std::size_t i = 0; i < times.size(); ++i) {
    const bool correct = mlc::compare(model.output(i), expected).passed();
    if (!correct) {
      ++wrong;
      std::printf("WRONG: %s with %s\n", bundle.name.c_str(), bundle.outputs[i].name.c_str());
    }
    const auto [least, most] = std::minmax_element(times[i].begin(), times[i].end());
    csv << context.properties().deviceName << ',' << bundle.name << ',' << bundle.outputs[i].name
        << ',' << options.at("--repeat") << ',' << runs << ',' << mlc::percentile(times[i], 50)
        << ',' << *least << ',' << *most << ',' << (correct ? "yes" : "no") << '\n';
    if (mlc::percentile(times[i], 50) < mlc::percentile(times[best], 50)) best = i;
  }
  csv.close();
  if (!csv) throw std::runtime_error("could not finish writing " + path);
  std::printf("%-16s %zu settings, %zu wrong   naive %9.0f us   best %9.0f us with %s\n",
              bundle.name.c_str(), times.size(), wrong, mlc::percentile(times[0], 50),
              mlc::percentile(times[best], 50), bundle.outputs[best].name.c_str());
  return wrong == 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options = {{"--csv", ""}, {"--warmup", "1"}, {"--runs", "5"}, {"--repeat", "1"}};
  bool understood = argc >= 4 && argc % 2 == 0;
  for (int i = 2; understood && i < argc; i += 2) {
    understood = options.contains(argv[i]);
    if (understood) options[argv[i]] = argv[i + 1];
  }
  if (!understood || options["--csv"].empty()) {
    std::fprintf(stderr, "usage: matmul_tune BUNDLE_DIR --csv FILE [--warmup N] [--runs N] "
                         "[--repeat N]\n");
    return 2;
  }
  try {
    return tune(argv[1], options) ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "matmul_tune: %s\n", error.what());
    return 1;
  }
}
