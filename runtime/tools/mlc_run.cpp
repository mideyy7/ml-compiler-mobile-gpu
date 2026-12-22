// Runs a bundle and compares it with PyTorch's answers.
//
// Usage: mlc_run BUNDLE_DIR INPUTS EXPECTED [--validate] [--gemma-scores] [--save FILE]
//
// INPUTS holds one or more samples, each with every model input in order.
// EXPECTED holds the matching outputs. Both are raw 32-bit floats.
// --gemma-scores uses the error limits for the full Gemma model (support/compare.h).
// --save writes the outputs, laid out like EXPECTED, to look into a failure.
// Exits with 0 only if every element of every sample is within the limits.

#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "model/bundle.h"
#include "model/model.h"
#include "support/compare.h"
#include "vulkan/context.h"

namespace {

std::vector<float> readFloats(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  const auto bytes = static_cast<std::streamsize>(std::filesystem::file_size(path));
  std::vector<float> data(static_cast<std::size_t>(bytes) / sizeof(float));
  if (bytes % 4 != 0 || !file.read(reinterpret_cast<char*>(data.data()), bytes)) {
    throw std::runtime_error("cannot read floats from " + path.string());
  }
  return data;
}

std::size_t totalFloats(const std::vector<mlc::Bundle::Port>& ports) {
  std::size_t total = 0;
  for (const auto& port : ports) total += static_cast<std::size_t>(port.region.bytes) / 4;
  return total;
}

}  // namespace

int main(int argc, char** argv) {
  bool validate = false;
  mlc::Limits limits;
  const char* savePath = nullptr;
  bool understood = argc >= 4;
  for (int i = 4; i < argc; ++i) {
    if (std::strcmp(argv[i], "--validate") == 0) {
      validate = true;
    } else if (std::strcmp(argv[i], "--gemma-scores") == 0) {
      limits = mlc::kGemmaScoreLimits;
    } else if (std::strcmp(argv[i], "--save") == 0 && i + 1 < argc) {
      savePath = argv[++i];
    } else {
      understood = false;
    }
  }
  if (!understood) {
    std::fprintf(stderr,
                 "usage: mlc_run BUNDLE_DIR INPUTS EXPECTED [--validate] [--gemma-scores] [--save FILE]\n");
    return 2;
  }
  try {
    const mlc::Bundle bundle = mlc::loadBundle(argv[1]);
    const std::vector<float> inputs = readFloats(argv[2]);
    const std::vector<float> expected = readFloats(argv[3]);
    const std::size_t inputSize = totalFloats(bundle.inputs);
    const std::size_t outputSize = totalFloats(bundle.outputs);
    const std::size_t samples = inputs.size() / inputSize;
    if (samples == 0 || inputs.size() != samples * inputSize ||
        expected.size() != samples * outputSize) {
      throw std::runtime_error("the sample files do not fit this model");
    }

    const mlc::vk::Context context(validate);
    mlc::Model model(context, bundle);
    std::vector<float> actual;
    auto next = inputs.begin();
    for (std::size_t sample = 0; sample < samples; ++sample) {
      for (std::size_t i = 0; i < bundle.inputs.size(); ++i) {
        const auto end = next + bundle.inputs[i].region.bytes / 4;
        model.setInput(i, {next, end});
        next = end;
      }
      model.run();
      for (std::size_t i = 0; i < bundle.outputs.size(); ++i) {
        const std::vector<float> output = model.output(i);
        actual.insert(actual.end(), output.begin(), output.end());
      }
    }

    if (savePath != nullptr) {
      std::ofstream file(savePath, std::ios::binary);
      file.write(reinterpret_cast<const char*>(actual.data()),
                 static_cast<std::streamsize>(actual.size() * sizeof(float)));
      if (!file.flush()) throw std::runtime_error(std::string("cannot write ") + savePath);
    }

    const mlc::Comparison result = mlc::compare(actual, expected, limits);
    const bool passed = result.passed() && context.validationErrors() == 0;
    std::printf("%s: %s on %s, %zu samples, %zu of %zu values outside the limits, "
                "max absolute error %.3g, max relative error %.3g\n",
                bundle.name.c_str(), passed ? "PASS" : "FAIL", context.properties().deviceName,
                samples, result.failures, result.count, result.maxAbsolute, result.maxRelative);
    return passed ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mlc_run: %s\n", error.what());
    return 1;
  }
}
