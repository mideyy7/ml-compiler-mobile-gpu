#include "support/json.h"

#include <algorithm>
#include <stdexcept>

namespace mlc {
namespace {

class Parser {
 public:
  explicit Parser(std::string_view text) : text_(text) {}

  Json parseDocument() {
    Json result = parseValue(0);
    skipSpace();
    if (position_ != text_.size()) fail("unexpected text after the end");
    return result;
  }

 private:
  static constexpr int kMaxDepth = 64;

  [[noreturn]] void fail(const std::string& why) const {
    const auto end = text_.begin() + static_cast<std::ptrdiff_t>(std::min(position_, text_.size()));
    const auto line = 1 + std::count(text_.begin(), end, '\n');
    throw std::runtime_error("JSON line " + std::to_string(line) + ": " + why);
  }

  void skipSpace() {
    while (position_ < text_.size() &&
           std::string_view(" \t\r\n").find(text_[position_]) != std::string_view::npos) {
      ++position_;
    }
  }

  // The next character that is not a space, without consuming it.
  char peek() {
    skipSpace();
    if (position_ == text_.size()) fail("unexpected end");
    return text_[position_];
  }

  void expect(char wanted) {
    if (peek() != wanted) fail(std::string("expected '") + wanted + "'");
    ++position_;
  }

  bool consume(std::string_view word) {
    if (text_.substr(position_, word.size()) != word) return false;
    position_ += word.size();
    return true;
  }

  Json parseValue(int depth) {
    if (depth > kMaxDepth) fail("nested too deeply");
    switch (peek()) {
      case '{': return parseObject(depth);
      case '[': return parseArray(depth);
      case '"': return Json(parseString());
      default: break;
    }
    if (consume("true")) return Json(true);
    if (consume("false")) return Json(false);
    if (consume("null")) return Json();
    return parseNumber();
  }

  Json parseObject(int depth) {
    Json::Object object;
    expect('{');
    if (peek() == '}') {
      ++position_;
      return Json(std::move(object));
    }
    while (true) {
      if (peek() != '"') fail("expected a key in quotes");
      std::string key = parseString();
      expect(':');
      if (!object.emplace(key, parseValue(depth + 1)).second) fail("repeated key '" + key + "'");
      if (peek() == ',') {
        ++position_;
        continue;
      }
      expect('}');
      return Json(std::move(object));
    }
  }

  Json parseArray(int depth) {
    Json::Array array;
    expect('[');
    if (peek() == ']') {
      ++position_;
      return Json(std::move(array));
    }
    while (true) {
      array.push_back(parseValue(depth + 1));
      if (peek() == ',') {
        ++position_;
        continue;
      }
      expect(']');
      return Json(std::move(array));
    }
  }

  std::string parseString() {
    std::string result;
    ++position_;  // The opening quote.
    while (true) {
      if (position_ == text_.size()) fail("string is not closed");
      const char c = text_[position_++];
      if (c == '"') return result;
      if (static_cast<unsigned char>(c) < 0x20) fail("control character in a string");
      if (c != '\\') {
        result += c;
        continue;
      }
      if (position_ == text_.size()) fail("string is not closed");
      switch (text_[position_++]) {
        case '"': result += '"'; break;
        case '\\': result += '\\'; break;
        case '/': result += '/'; break;
        case 'n': result += '\n'; break;
        case 't': result += '\t'; break;
        case 'r': result += '\r'; break;
        // Our exporter writes plain UTF-8, so \u escapes never appear.
        default: fail("unsupported escape in a string");
      }
    }
  }

  Json parseNumber() {
    const std::size_t start = position_;
    while (position_ < text_.size() &&
           std::string_view("+-.0123456789eE").find(text_[position_]) != std::string_view::npos) {
      ++position_;
    }
    const std::string number(text_.substr(start, position_ - start));
    if (number.empty()) fail("unexpected character");
    std::size_t used = 0;
    try {
      const bool integer = number.find_first_of(".eE") == std::string::npos;
      const Json result = integer ? Json(static_cast<int64_t>(std::stoll(number, &used)))
                                  : Json(std::stod(number, &used));
      if (used == number.size()) return result;
    } catch (const std::exception&) {
      // Fall through to the error below.
    }
    fail("invalid number '" + number + "'");
  }

  std::string_view text_;
  std::size_t position_ = 0;
};

template <typename T, typename Variant>
const T& get(const Variant& value, const char* wanted) {
  const T* found = std::get_if<T>(&value);
  if (found == nullptr) throw std::runtime_error(std::string("JSON value is not ") + wanted);
  return *found;
}

}  // namespace

Json Json::parse(std::string_view text) { return Parser(text).parseDocument(); }

int64_t Json::asInteger() const { return get<int64_t>(value_, "a whole number"); }
double Json::asNumber() const {
  return isInteger() ? static_cast<double>(asInteger()) : get<double>(value_, "a number");
}
const std::string& Json::asString() const { return get<std::string>(value_, "a string"); }
const Json::Array& Json::asArray() const { return get<Array>(value_, "a list"); }
const Json::Object& Json::asObject() const { return get<Object>(value_, "an object"); }

bool Json::has(const std::string& key) const { return asObject().count(key) > 0; }

const Json& Json::at(const std::string& key) const {
  const auto found = asObject().find(key);
  if (found == asObject().end()) throw std::runtime_error("JSON object has no '" + key + "'");
  return found->second;
}

}  // namespace mlc
