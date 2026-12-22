#pragma once

#include <string>

#include "ir/shape.h"

namespace mlc {

// A GLSL expression for where an operand's element lives, given `index`, the
// flat position in the output. `operand` must broadcast to `output`.
//
// Same shape gives "i". A bias of [128] added to [4, 128] gives "(i % 128u)".
std::string broadcastIndex(const Shape& operand, const Shape& output, const std::string& index);

}  // namespace mlc
