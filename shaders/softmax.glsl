#version 450
// Softmax over the last dimension. Each invocation handles one whole row.
layout(local_size_x = 16) in;

$BINDINGS$
const uint ROWS = $ROWS$;
const uint SIZE = $SIZE$;

$FINISH$
void main() {
  uint row = gl_GlobalInvocationID.x;
  if (row >= ROWS) return;
  uint start = row * SIZE;

  // Subtracting the largest value keeps exp() from overflowing.
  float largest = in0(start);
  for (uint k = 1u; k < SIZE; ++k) largest = max(largest, in0(start + k));
  float total = 0.0;
  for (uint k = 0u; k < SIZE; ++k) total += exp(in0(start + k) - largest);

  for (uint i = start; i < start + SIZE; ++i) {
    result[i] = finish(exp(in0(i) - largest) / total, i);
  }
}
