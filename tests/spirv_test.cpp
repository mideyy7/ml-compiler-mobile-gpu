#include "codegen/spirv.h"

#include "test.h"

using namespace mlc;

TEST(compiles_a_shader) {
  const auto words = compileToSpirv(
      "#version 450\n"
      "layout(local_size_x = 4) in;\n"
      "layout(std430, binding = 0) buffer Out { float result[]; };\n"
      "void main() { result[gl_GlobalInvocationID.x] = 1.0; }\n");
  CHECK(words.size() > 5);
  CHECK(words[0] == 0x07230203);  // The SPIR-V magic number.
}

TEST(explains_a_broken_shader) {
  CHECK_THROWS(compileToSpirv("#version 450\nvoid main() { x = 1; }\n"), "'x' : undeclared");
  CHECK_THROWS(compileToSpirv("#version 450\nvoid main() { x = 1; }\n"), "2: void main()");
}
