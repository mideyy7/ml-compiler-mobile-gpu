#include "ir/shape.h"

#include <limits>
#include <stdexcept>

namespace mlc {

int64_t elementCount(const Shape& shape) {
  int64_t total = 1;
  for (int64_t size : shape) {
    if (size <= 0) throw std::invalid_argument("shape " + toString(shape) + " has an empty dimension");
    if (total > std::numeric_limits<int64_t>::max() / size) {
      throw std::invalid_argument("shape " + toString(shape) + " is too large");
    }
    total *= size;
  }
  return total;
}

std::string toString(const Shape& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) text += ", ";
    text += std::to_string(shape[i]);
  }
  return text + "]";
}

}  // namespace mlc
