#version 450
// RMSNorm over the last dimension: divides each row by the root of its mean
// square, then multiplies by a learned scale. Each invocation handles one row.
layout(local_size_x = 16) in;

$BINDINGS$
const uint ROWS = $ROWS$;
const uint SIZE = $SIZE$;
const float EPS = $EPS$;

$FINISH$
void main() {
  uint row = gl_GlobalInvocationID.x;
  if (row >= ROWS) return;
  uint start = row * SIZE;

  float total = 0.0;
  for (uint k = 0u; k < SIZE; ++k) total += in0[start + k] * in0[start + k];
  float root = sqrt(total / float(SIZE) + EPS);

  for (uint k = 0u; k < SIZE; ++k) {
    uint i = start + k;
    result[i] = finish(in0[i] / root * in1[k], i);
  }
}
