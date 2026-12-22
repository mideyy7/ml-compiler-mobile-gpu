#pragma once

// A very small test framework, so the project needs no extra dependency.
//
//   TEST(name) { CHECK(x == 1); CHECK_THROWS(f(), "part of the message"); }
//
// Link a test file with tests/main.cpp.

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mlc::test {

struct Case {
  const char* name;
  std::function<void()> body;
};

inline std::vector<Case>& cases() {
  static std::vector<Case> all;
  return all;
}

struct Register {
  Register(const char* name, std::function<void()> body) { cases().push_back({name, body}); }
};

[[noreturn]] inline void fail(const char* file, int line, const std::string& what) {
  throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + what);
}

template <typename F>
void checkThrows(const char* file, int line, F&& call, const std::string& expected) {
  std::string message;
  try {
    call();
  } catch (const std::exception& error) {
    message = error.what();
    if (message.find(expected) != std::string::npos) return;
    fail(file, line, "expected an error with '" + expected + "' but got '" + message + "'");
  }
  fail(file, line, "expected an error with '" + expected + "' but nothing was thrown");
}

}  // namespace mlc::test

#define TEST(name)                                                  \
  static void test_##name();                                        \
  static const mlc::test::Register register_##name(#name, test_##name); \
  static void test_##name()

#define CHECK(condition) \
  do {                   \
    if (!(condition)) mlc::test::fail(__FILE__, __LINE__, "CHECK failed: " #condition); \
  } while (false)

#define CHECK_THROWS(expression, expected) \
  mlc::test::checkThrows(__FILE__, __LINE__, [&] { (void)(expression); }, expected)
