// Generates text with a compiled Gemma and checks it against Hugging Face's.
//
// Usage: gemma_generate BUNDLE_DIR REFERENCE.json [--validate] [--prompts N]
//                       [--only I] [--live]
//
// For each prompt in REFERENCE.json (see gemma_reference.py), runs the whole
// window once per new token and always picks the highest score. Prints the new
// tokens. --prompts uses only the first N, for slow devices, and --only just the one
// at index I. --live also prints "+ TOKEN MILLISECONDS" the moment each token is ready
// (see scripts/gemma_live.py). Exits with 0 only if every token is identical to the
// reference.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/bundle.h"
#include "model/model.h"
#include "support/json.h"
#include "support/stats.h"
#include "vulkan/context.h"

namespace {

using Tokens = std::vector<int64_t>;

Tokens integers(const mlc::Json& json) {
  Tokens result;
  for (const mlc::Json& item : json.asArray()) result.push_back(item.asInteger());
  return result;
}

// Looks up token embeddings on the CPU. The table is the output layer's weights,
// "embedding.0.T", "embedding.1.T" and so on, each [width, tokens in this piece].
class Embedding {
 public:
  Embedding(const mlc::Bundle& bundle, const mlc::Model& model) : model_(model) {
    for (std::size_t i = 0;; ++i) {
      const std::string name = "embedding." + std::to_string(i) + ".T";
      const auto found = std::find_if(bundle.weights.begin(), bundle.weights.end(),
                                      [&](const auto& weight) { return weight.name == name; });
      if (found == bundle.weights.end()) break;
      if (found->type != "bf16" || found->shape.size() != 2 ||
          (i > 0 && found->shape != shape_)) {
        throw std::runtime_error("the embedding table has an unexpected layout");
      }
      shape_ = found->shape;
      offsets_.push_back(found->region.offset);
    }
    if (offsets_.empty()) throw std::runtime_error("this bundle has no embedding table");
  }

  std::size_t width() const { return static_cast<std::size_t>(shape_[0]); }

  const std::vector<float>& operator[](int64_t token) {
    const auto [entry, isNew] = cache_.try_emplace(token);
    if (!isNew) return entry->second;
    const int64_t columns = shape_[1];
    if (token < 0 || token / columns >= static_cast<int64_t>(offsets_.size())) {
      throw std::out_of_range("token " + std::to_string(token) + " is not in the vocabulary");
    }
    const int64_t start = offsets_[static_cast<std::size_t>(token / columns)] + token % columns * 2;
    const auto scale = static_cast<float>(std::sqrt(static_cast<double>(width())));
    for (std::size_t row = 0; row < width(); ++row) {
      uint16_t half = 0;
      model_.readWeights(start + static_cast<int64_t>(row) * columns * 2, &half, sizeof(half));
      entry->second.push_back(std::bit_cast<float>(static_cast<uint32_t>(half) << 16) * scale);
    }
    return entry->second;
  }

 private:
  const mlc::Model& model_;
  std::vector<int64_t> shape_;
  std::vector<int64_t> offsets_;
  std::map<int64_t, std::vector<float>> cache_;
};

int64_t nextToken(mlc::Model& model, const mlc::Bundle& bundle, Embedding& embedding,
                  const Tokens& tokens, std::size_t window) {
  // Padding goes after the prompt, where the causal mask hides it.
  std::vector<float> values;
  values.reserve(window * embedding.width());
  for (std::size_t i = 0; i < window; ++i) {
    const std::vector<float>& row = embedding[i < tokens.size() ? tokens[i] : 0];
    values.insert(values.end(), row.begin(), row.end());
  }
  std::vector<float> select(window, 0.0f);
  select[tokens.size() - 1] = 1.0f;
  model.setInput(0, values);
  model.setInput(1, select);
  model.run();

  int64_t best = 0, first = 0;
  float highest = -INFINITY;
  for (std::size_t piece = 0; piece < bundle.outputs.size(); ++piece) {
    const std::vector<float> scores = model.output(piece);
    const auto top = std::max_element(scores.begin(), scores.end());
    if (*top > highest) {
      highest = *top;
      best = first + (top - scores.begin());
    }
    first += static_cast<int64_t>(scores.size());
  }
  return best;
}

bool generate(const char* directory, const char* referencePath, bool validate,
              std::size_t firstPrompt, std::size_t maxPrompts, bool live) {
  std::ifstream file(referencePath);
  if (!file) throw std::runtime_error(std::string("cannot open ") + referencePath);
  std::ostringstream text;
  text << file.rdbuf();
  const mlc::Json reference = mlc::Json::parse(text.str());
  const auto window = static_cast<std::size_t>(reference.at("window").asInteger());
  const Tokens stops = integers(reference.at("stop_tokens"));

  const mlc::Bundle bundle = mlc::loadBundle(directory);
  if (bundle.inputs.size() != 2 || bundle.inputs[0].name != "embeddings" ||
      bundle.inputs[1].name != "select") {
    throw std::runtime_error("this bundle is not a full Gemma");
  }
  const mlc::vk::Context context(validate);
  mlc::Model model(context, bundle);
  Embedding embedding(bundle, model);

  std::size_t matching = 0, sameTokens = 0, allTokens = 0;
  std::vector<double> milliseconds;
  const auto& prompts = reference.at("prompts").asArray();
  if (firstPrompt >= prompts.size()) throw std::runtime_error("there is no such prompt");
  const std::size_t count = std::min(prompts.size() - firstPrompt, maxPrompts);
  for (std::size_t p = firstPrompt; p < firstPrompt + count; ++p) {
    const mlc::Json& prompt = prompts[p];
    Tokens tokens = integers(prompt.at("tokens"));
    const Tokens expected = integers(prompt.at("answer_tokens"));
    if (tokens.empty() || tokens.size() + expected.size() > window) {
      throw std::runtime_error("a prompt does not fit the window");
    }
    // Stops by itself at a stop token, or when the reference ran out of length.
    Tokens answer;
    while (answer.size() < expected.size()) {
      const auto start = std::chrono::steady_clock::now();
      const int64_t token = nextToken(model, bundle, embedding, tokens, window);
      const std::chrono::duration<double, std::milli> elapsed =
          std::chrono::steady_clock::now() - start;
      milliseconds.push_back(elapsed.count());
      if (live) {
        std::printf("+ %lld %.1f\n", static_cast<long long>(token), elapsed.count());
        std::fflush(stdout);
      }
      answer.push_back(token);
      tokens.push_back(token);
      if (std::find(stops.begin(), stops.end(), token) != stops.end()) break;
    }
    const bool same = answer == expected;
    matching += same;
    allTokens += expected.size();
    for (std::size_t i = 0; i < answer.size(); ++i) sameTokens += answer[i] == expected[i];
    std::printf("%s ", same ? "same " : "DIFFERENT");
    for (int64_t token : answer) std::printf(" %lld", static_cast<long long>(token));
    std::printf("\n");
    std::fflush(stdout);
  }
  const bool passed = matching == count && count > 0 &&
                      context.validationErrors() == 0;
  std::printf("%s: %s on %s, %zu of %zu prompts and %zu of %zu tokens identical, "
              "median %.0f ms per token\n",
              bundle.name.c_str(), passed ? "PASS" : "FAIL", context.properties().deviceName,
              matching, count, sameTokens, allTokens, mlc::percentile(milliseconds, 50));
  return passed;
}

}  // namespace

int main(int argc, char** argv) {
  bool validate = false;
  bool live = false;
  std::size_t firstPrompt = 0;
  std::size_t maxPrompts = SIZE_MAX;
  bool understood = argc >= 3;
  for (int i = 3; i < argc; ++i) {
    if (std::strcmp(argv[i], "--validate") == 0) {
      validate = true;
    } else if (std::strcmp(argv[i], "--prompts") == 0 && i + 1 < argc) {
      maxPrompts = static_cast<std::size_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
      firstPrompt = static_cast<std::size_t>(std::strtoul(argv[++i], nullptr, 10));
      maxPrompts = 1;
    } else if (std::strcmp(argv[i], "--live") == 0) {
      live = true;
    } else {
      understood = false;
    }
  }
  if (!understood) {
    std::fprintf(stderr,
                 "usage: gemma_generate BUNDLE_DIR REFERENCE.json [--validate] [--prompts N] "
                 "[--only I] [--live]\n");
    return 2;
  }
  try {
    return generate(argv[1], argv[2], validate, firstPrompt, maxPrompts, live) ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "gemma_generate: %s\n", error.what());
    return 1;
  }
}
