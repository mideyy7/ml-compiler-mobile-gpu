#pragma once

#include <vector>

#include "ir/graph.h"

namespace mlc {

// The shape that NumPy-style broadcasting gives. Throws if the shapes clash.
Shape broadcast(const Shape& a, const Shape& b);

// The output shape of `op` for the given input shapes. Also checks the number
// of inputs and the attributes, and throws a clear error if anything is wrong.
Shape inferShape(const Op& op, const std::vector<Shape>& inputs);

}  // namespace mlc
