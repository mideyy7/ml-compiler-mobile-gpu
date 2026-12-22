#version 450
// Rotary position embedding. Each value in the first half of a row is paired
// with one in the second half, and the pair is rotated by an angle that depends
// on the row's position. in1 holds the cosines and sines, worked out in advance
// because Vulkan lets a GPU's own sin() and cos() be quite inaccurate.
layout(local_size_x = 64) in;

$BINDINGS$
const uint COUNT = $COUNT$;
const uint POSITIONS = $POSITIONS$;
const uint SIZE = $SIZE$;
const uint HALF = SIZE / 2u;

$FINISH$
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= COUNT) return;
  uint k = i % SIZE;
  uint angle = (i / SIZE) % POSITIONS * SIZE + k % HALF;
  float cosine = in1(angle);
  float sine = in1(angle + HALF);
  float value = k < HALF ? in0(i) * cosine - in0(i + HALF) * sine
                         : in0(i) * cosine + in0(i - HALF) * sine;
  result[i] = finish(value, i);
}
