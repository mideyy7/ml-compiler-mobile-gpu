#version 450
// One output element per invocation: reads one input element, then applies any
// element-wise steps. Also copies for Reshape and Transpose, where only the
// place to read from differs.
layout(local_size_x = 64) in;

$BINDINGS$
$FINISH$
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= $COUNT$) return;
  result[i] = finish(in0[$SOURCE$], i);
}
