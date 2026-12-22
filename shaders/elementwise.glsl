#version 450
// Applies a chain of element-wise operations, one output element per invocation.
layout(local_size_x = 64) in;

$BINDINGS$
$FINISH$
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= $COUNT$) return;
  result[i] = finish(in0[$SOURCE$], i);
}
