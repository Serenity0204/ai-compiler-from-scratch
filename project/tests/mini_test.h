// mini_test.h - The whole test framework of this project.
#pragma once

#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

struct TestCase {
  std::string name;
  std::function<void()> body;
};

// A path in the system's temporary directory.
inline std::string temp_path(const std::string& file) {
  return (std::filesystem::temp_directory_path() / file).string();
}

inline void expect(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("expectation failed: " + what);
}

// Passes when body() throws an exception whose message contains `text`.
inline void expect_error(const std::function<void()>& body, const std::string& text) {
  try {
    body();
  } catch (const std::exception& e) {
    expect(std::string(e.what()).find(text) != std::string::npos,
           "error containing '" + text + "', got '" + e.what() + "'");
    return;
  }
  expect(false, "an error containing '" + text + "', but nothing was thrown");
}

inline int run_tests(const std::vector<TestCase>& tests) {
  int failed = 0;
  for (const TestCase& t : tests) {
    try {
      t.body();
      std::printf("[ ok ] %s\n", t.name.c_str());
    } catch (const std::exception& e) {
      std::printf("[FAIL] %s\n       %s\n", t.name.c_str(), e.what());
      failed++;
    }
  }
  std::printf("%d of %d tests passed\n", static_cast<int>(tests.size()) - failed,
              static_cast<int>(tests.size()));
  return failed == 0 ? 0 : 1;
}
