#version 450
// The naive MatMul: each invocation computes one output element as the dot
// product of a row of A and a column of B.
layout(local_size_x = 8, local_size_y = 8) in;

$BINDINGS$
const uint ROWS = $ROWS$;
const uint COLUMNS = $COLUMNS$;
const uint INNER = $INNER$;

$FINISH$
void main() {
  uint column = gl_GlobalInvocationID.x;
  uint row = gl_GlobalInvocationID.y;
  uint batch = gl_GlobalInvocationID.z;
  if (row >= ROWS || column >= COLUMNS) return;

  uint a = (($BATCH_A$) * ROWS + row) * INNER;
  uint b = ($BATCH_B$) * INNER * COLUMNS + column;
  float value = 0.0;
  for (uint k = 0u; k < INNER; ++k) {
    value += in0(a + k) * in1(b + k * COLUMNS);
  }

  uint i = (batch * ROWS + row) * COLUMNS + column;
  result[i] = finish(value, i);
}
