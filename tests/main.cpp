#include <cstdio>
#include <exception>

#include "test.h"

int main() {
  int failures = 0;
  for (const auto& test : mlc::test::cases()) {
    try {
      test.body();
      std::printf("ok    %s\n", test.name);
    } catch (const std::exception& error) {
      ++failures;
      std::printf("FAIL  %s\n      %s\n", test.name, error.what());
    }
  }
  std::printf("%zu tests, %d failed\n", mlc::test::cases().size(), failures);
  return failures == 0 ? 0 : 1;
}
