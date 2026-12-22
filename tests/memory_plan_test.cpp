#include "passes/memory_plan.h"

#include <algorithm>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "test.h"

using namespace mlc;

namespace {

// Tensor sizes are given in blocks of 256 bytes.
TensorId add(Graph& graph, int64_t blocks, TensorKind kind = TensorKind::Intermediate) {
  return graph.addTensor({.name = "t" + std::to_string(graph.tensors.size()),
                          .shape = {blocks * 64},
                          .kind = kind});
}

// Only the tensors matter to the planner, so every operation is an Add.
TensorId compute(Graph& graph, std::vector<TensorId> inputs, int64_t blocks,
                 TensorKind kind = TensorKind::Intermediate) {
  const TensorId output = add(graph, blocks, kind);
  graph.ops.push_back(
      {.type = OpType::Add, .inputs = std::move(inputs), .output = output, .attributes = {}});
  return output;
}

}  // namespace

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

TEST(chain_reuses_memory) {
  Graph graph;
  TensorId value = add(graph, 1, TensorKind::Input);
  for (int i = 0; i < 6; ++i) value = compute(graph, {value}, 4);
  compute(graph, {value}, 1, TensorKind::Output);
  const MemoryPlan plan = planWithReuse(graph);
  checkPlan(graph, plan);
  // Two big neighbours at a time, plus the input that is always kept.
  CHECK(planWithoutReuse(graph).bytes == 26 * 256);
  CHECK(plan.bytes == 9 * 256);
  CHECK(largestLiveBytes(graph) == 9 * 256);
}

TEST(finds_lifetimes) {
  Graph graph;
  const TensorId x = add(graph, 1, TensorKind::Input);
  const TensorId early = compute(graph, {x}, 1);
  const TensorId unread = compute(graph, {x}, 1);
  const TensorId out = compute(graph, {early}, 1, TensorKind::Output);
  compute(graph, {out}, 1, TensorKind::Output);
  const std::vector<Lifetime> live = lifetimes(graph);
  const auto is = [&](TensorId id, int first, int last) {
    const Lifetime& l = live[static_cast<std::size_t>(id)];
    return l.first == first && l.last == last;
  };
  CHECK(is(x, 0, 3));  // Kept to the end, although last read by operation 1.
  CHECK(is(early, 0, 2));
  CHECK(is(unread, 1, 1));
  CHECK(is(out, 2, 3));
}

TEST(checker_finds_bad_plans) {
  Graph graph;
  const TensorId x = add(graph, 1, TensorKind::Input);
  const TensorId a = compute(graph, {x}, 1);
  const TensorId b = compute(graph, {a}, 1);
  compute(graph, {a, b}, 1, TensorKind::Output);
  const auto check = [&](std::vector<int64_t> offsets, int64_t bytes) {
    checkPlan(graph, {.offsets = std::move(offsets), .bytes = bytes});
  };
  check({0, 256, 512, 768}, 1024);
  CHECK_THROWS(check({0, 256, 256, 768}, 1024), "'t1' is overwritten before 't2'");
  CHECK_THROWS(check({0, 256, 512, 256}, 1024), "'t1' is overwritten before 't3'");
  CHECK_THROWS(check({0, 256, 512, 0}, 1024), "'t0' is overwritten before the end");
  CHECK_THROWS(check({0, 256, 512, 768}, 768), "'t3' is outside the buffer");
  CHECK_THROWS(check({0, 256, 512, 700}, 1024), "'t3' is not aligned");
}

TEST(random_graphs_never_overlap) {
  std::mt19937 random(1);
  const auto pick = [&](int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(random);
  };
  int64_t saved = 0;
  for (int round = 0; round < 500; ++round) {
    Graph graph;
    for (int i = pick(1, 3); i > 0; --i) add(graph, pick(1, 20), TensorKind::Input);
    add(graph, 50, TensorKind::Weight);
    for (int i = pick(1, 40); i > 0; --i) {
      const int count = static_cast<int>(graph.tensors.size());
      // Mostly recent tensors, sometimes one from long ago.
      const TensorId near = pick(std::max(0, count - 3), count - 1), far = pick(0, count - 1);
      const bool output = i == 1 || pick(0, 9) == 0;
      compute(graph, {near, far}, pick(1, 20),
              output ? TensorKind::Output : TensorKind::Intermediate);
    }
    const MemoryPlan plan = planWithReuse(graph);
    checkPlan(graph, plan);
    checkPlan(graph, planWithoutReuse(graph));
    CHECK(plan.bytes >= largestLiveBytes(graph));
    CHECK(plan.bytes <= planWithoutReuse(graph).bytes);
    saved += planWithoutReuse(graph).bytes - plan.bytes;
  }
  CHECK(saved > 0);
}
