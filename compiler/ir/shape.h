#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mlc {

// Sizes from the outermost dimension to the innermost. Always static.
using Shape = std::vector<int64_t>;

// Number of elements. Throws if a dimension is not positive or the total
// does not fit in 64 bits.
int64_t elementCount(const Shape& shape);

// For example "[1, 28, 28]".
std::string toString(const Shape& shape);

}  // namespace mlc
