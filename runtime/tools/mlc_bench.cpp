// Measures how long a bundle takes to run.
//
// Usage: mlc_bench BUNDLE_DIR --config NAME --csv FILE --ops-csv FILE
//                  [--warmup N] [--runs N] [--repeat N] [--os TEXT] [--power TEXT]
//
// Appends one summary row to --csv and one row per dispatch to --ops-csv.
// --config names the compiler passes that were on: none, fusion, memory, both.
// --os, --power and --repeat are recorded as they are given.
//
// "gpu" is the time between GPU timestamps at the start and end of the work.
// "total" is the CPU clock from submitting the work to the GPU being done.
// Time per dispatch comes from a second set of runs, because stamping every
// dispatch slows some GPUs down. Those times therefore add up to more than
// "gpu", and are for comparing dispatches with each other.

#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/bundle.h"
#include "model/model.h"
#include "support/stats.h"
#include "vulkan/context.h"

namespace {

using Options = std::map<std::string, std::string>;

Options parse(int argc, char** argv) {
  Options options = {{"--warmup", "20"}, {"--runs", "100"}, {"--repeat", "1"},
                     {"--os", "unknown"}, {"--power", "unknown"}, {"--config", ""},
                     {"--csv", ""},       {"--ops-csv", ""}};
  if (argc < 2 || argc % 2 != 0) throw std::invalid_argument("wrong number of arguments");
  for (int i = 2; i < argc; i += 2) {
    const auto option = options.find(argv[i]);
    if (option == options.end()) {
      throw std::invalid_argument(std::string("unknown option ") + argv[i]);
    }
    option->second = argv[i + 1];
    if (option->second.find_first_of(",\n\"") != std::string::npos) {
      throw std::invalid_argument(std::string(argv[i]) + " cannot contain commas or quotes");
    }
  }
  for (const char* needed : {"--config", "--csv", "--ops-csv"}) {
    if (options[needed].empty()) throw std::invalid_argument(std::string("missing ") + needed);
  }
  return options;
}

// Opens a CSV for appending and writes the header if the file is new.
std::ofstream openCsv(const std::string& path, const std::string& header) {
  const bool isNew = !std::filesystem::exists(path);
  std::ofstream file(path, std::ios::app);
  if (!file) throw std::runtime_error("cannot write " + path);
  if (isNew) file << header << '\n';
  return file;
}

struct Measurement {
  std::vector<double> total;             // One value per run.
  std::vector<std::vector<double>> gpu;  // One list per timed part, one value per run.
};

// Runs the bundle and returns times in microseconds, without the warm-up runs.
Measurement measure(const mlc::vk::Context& context, const mlc::Bundle& bundle,
                    mlc::vk::Timestamps timestamps, int warmup, int runs) {
  mlc::Model model(context, bundle, timestamps);
  for (std::size_t i = 0; i < bundle.inputs.size(); ++i) {
    const auto count = static_cast<std::size_t>(bundle.inputs[i].region.bytes) / sizeof(float);
    model.setInput(i, std::vector<float>(count, 0.5f));
  }

  Measurement result;
  for (int run = -warmup; run < runs; ++run) {
    const auto start = std::chrono::steady_clock::now();
    model.run();
    const std::chrono::duration<double, std::micro> elapsed =
        std::chrono::steady_clock::now() - start;
    if (run < 0) continue;
    const std::vector<double> times = model.gpuNanoseconds();
    result.gpu.resize(times.size());
    for (std::size_t i = 0; i < times.size(); ++i) result.gpu[i].push_back(times[i] / 1000);
    result.total.push_back(elapsed.count());
  }
  return result;
}

void bench(const std::string& directory, Options& options) {
  const mlc::Bundle bundle = mlc::loadBundle(directory);
  const mlc::vk::Context context;
  if (context.timestampValidBits() == 0) throw std::runtime_error("this GPU has no timestamps");
  const int warmup = std::stoi(options["--warmup"]);
  const int runs = std::stoi(options["--runs"]);
  const Measurement whole =
      measure(context, bundle, mlc::vk::Timestamps::Ends, warmup, runs);
  const std::vector<std::vector<double>> perDispatch =
      measure(context, bundle, mlc::vk::Timestamps::EveryDispatch, warmup, runs).gpu;
  const std::vector<double>& gpu = whole.gpu.at(0);
  const std::vector<double>& total = whole.total;

  const std::string device = context.properties().deviceName;
  const std::string key = device + "," + bundle.name + "," + options["--config"] + "," +
                          options["--repeat"];
  std::ofstream csv = openCsv(options["--csv"],
                              "device,model,config,repeat,driver_version_raw,os,power,warmup,runs,"
                              "dispatches,tensor_bytes,tensor_bytes_without_reuse,"
                              "tensor_bytes_lower_bound,gpu_median_us,gpu_p95_us,total_median_us,"
                              "total_p95_us");
  csv << key << ',' << context.properties().driverVersion << ',' << options["--os"] << ','
      << options["--power"] << ',' << warmup << ',' << runs << ',' << bundle.dispatches.size()
      << ',' << bundle.tensorsBytes << ',' << bundle.tensorsBytesWithoutReuse << ','
      << bundle.tensorsBytesLowerBound << ',' << mlc::percentile(gpu, 50) << ','
      << mlc::percentile(gpu, 95) << ',' << mlc::percentile(total, 50) << ','
      << mlc::percentile(total, 95) << '\n';

  std::ofstream ops = openCsv(options["--ops-csv"],
                              "device,model,config,repeat,index,op,output,gpu_median_us,gpu_p95_us");
  for (std::size_t i = 0; i < perDispatch.size(); ++i) {
    ops << key << ',' << i << ',' << bundle.dispatches[i].name << ','
        << bundle.dispatches[i].output << ',' << mlc::percentile(perDispatch[i], 50) << ','
        << mlc::percentile(perDispatch[i], 95) << '\n';
  }
  csv.close();
  ops.close();
  if (!csv || !ops) throw std::runtime_error("could not finish writing the results");

  std::printf("%-12s %-7s gpu %8.1f us (p95 %.1f)   total %8.1f us (p95 %.1f)   %zu dispatches, %lld bytes\n",
              bundle.name.c_str(), options["--config"].c_str(), mlc::percentile(gpu, 50),
              mlc::percentile(gpu, 95), mlc::percentile(total, 50), mlc::percentile(total, 95),
              bundle.dispatches.size(), static_cast<long long>(bundle.tensorsBytes));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Options options = parse(argc, argv);
    bench(argv[1], options);
    return 0;
  } catch (const std::invalid_argument& error) {
    std::fprintf(stderr, "mlc_bench: %s\n(usage is at the top of mlc_bench.cpp)\n", error.what());
    return 2;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mlc_bench: %s\n", error.what());
    return 1;
  }
}
