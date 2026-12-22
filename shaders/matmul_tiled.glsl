#version 450
// The tiled MatMul: each invocation computes a small tile of the output, so
// every value it reads is used for several output elements. The compiler writes
// the body out in full, because not every driver unrolls loops over arrays.
//
// Each sum adds the same products in the same order as the naive MatMul.
layout(local_size_x = $GROUP_COLUMNS$, local_size_y = $GROUP_ROWS$) in;

$BINDINGS$
const uint ROWS = $ROWS$;
const uint COLUMNS = $COLUMNS$;
const uint INNER = $INNER$;

$FINISH$
void main() {
  uint column = gl_GlobalInvocationID.x * $TILE_COLUMNS$;
  uint row = gl_GlobalInvocationID.y * $TILE_ROWS$;
  uint batch = gl_GlobalInvocationID.z;
  if (row >= ROWS || column >= COLUMNS) return;

  uint a = ($BATCH_A$) * ROWS * INNER;
  uint b = ($BATCH_B$) * INNER * COLUMNS;
$SETUP$
  uint k = 0u;
  for (; k + 4u <= INNER; k += 4u) {
$BODY$  }
  for (; k < INNER; ++k) {
$TAIL$  }

  uint start = batch * ROWS * COLUMNS;
$WRITE$}
