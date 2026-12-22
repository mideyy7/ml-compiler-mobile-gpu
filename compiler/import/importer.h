#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#include "ir/graph.h"

namespace mlc {

// Builds a graph from the text of a model.json file. Shapes that the file
// leaves out are inferred, and the result is verified, so every shape PyTorch
// recorded is checked against our own shape inference.
// `weightsBytes` is the size of weights.bin, used to check every weight fits.
Graph importModel(const std::string& json, int64_t weightsBytes);

// Loads `directory`/model.json and checks it against `directory`/weights.bin.
Graph loadModel(const std::filesystem::path& directory);

}  // namespace mlc
