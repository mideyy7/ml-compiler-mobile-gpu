#include "passes/memory_plan.h"

#include "test.h"

using namespace mlc;

TEST(aligns_sizes) {
  CHECK(alignUp(0) == 0);
  CHECK(alignUp(1) == 256);
  CHECK(alignUp(256) == 256);
  CHECK(alignUp(257) == 512);
}

TEST(gives_every_tensor_its_own_memory) {
  Graph graph;
  graph.addTensor({.name = "x", .shape = {65}, .kind = TensorKind::Input});  // 260 bytes
  graph.addTensor({.name = "w", .shape = {1000}, .kind = TensorKind::Weight});
  graph.addTensor({.name = "y", .shape = {1}, .kind = TensorKind::Output});
  const MemoryPlan plan = planWithoutReuse(graph);
  CHECK((plan.offsets == std::vector<int64_t>{0, -1, 512}));
  CHECK(plan.bytes == 768);
}
