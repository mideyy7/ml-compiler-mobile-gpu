// The compiler's command line.
//
// Usage: mlc print MODEL_DIR     load a model, verify it and list its graph

#include <cstdio>
#include <exception>
#include <string>

#include "import/importer.h"
#include "ir/printer.h"

int main(int argc, char** argv) {
  if (argc != 3 || std::string(argv[1]) != "print") {
    std::fprintf(stderr, "usage: mlc print MODEL_DIR\n");
    return 2;
  }
  try {
    std::fputs(mlc::print(mlc::loadModel(argv[2])).c_str(), stdout);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mlc: %s\n", error.what());
    return 1;
  }
}
