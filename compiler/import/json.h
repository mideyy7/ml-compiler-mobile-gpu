#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace mlc {

// A parsed JSON value. The typed getters throw if the value has another type.
class Json {
 public:
  using Array = std::vector<Json>;
  using Object = std::map<std::string, Json>;

  // Throws an error that includes the line number if `text` is not valid JSON.
  static Json parse(std::string_view text);

  Json() = default;
  explicit Json(bool value) : value_(value) {}
  explicit Json(double value) : value_(value) {}
  explicit Json(int64_t value) : value_(value) {}
  explicit Json(std::string value) : value_(std::move(value)) {}
  explicit Json(Array value) : value_(std::move(value)) {}
  explicit Json(Object value) : value_(std::move(value)) {}

  bool isInteger() const { return std::holds_alternative<int64_t>(value_); }
  bool isString() const { return std::holds_alternative<std::string>(value_); }
  bool isArray() const { return std::holds_alternative<Array>(value_); }

  int64_t asInteger() const;
  double asNumber() const;  // Accepts integers too.
  const std::string& asString() const;
  const Array& asArray() const;
  const Object& asObject() const;

  // Object members. `at` throws and names the key if it is missing.
  bool has(const std::string& key) const;
  const Json& at(const std::string& key) const;

 private:
  std::variant<std::monostate, bool, int64_t, double, std::string, Array, Object> value_;
};

}  // namespace mlc
