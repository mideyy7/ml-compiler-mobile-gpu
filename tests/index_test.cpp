#include "codegen/index.h"

#include "test.h"

using namespace mlc;

TEST(writes_simple_indices) {
  CHECK(broadcastIndex({4, 128}, {4, 128}, "i") == "i");
  CHECK(broadcastIndex({128}, {1, 128}, "i") == "i");
  CHECK(broadcastIndex({1}, {4, 128}, "i") == "0u");
  CHECK(broadcastIndex({}, {4, 128}, "i") == "0u");
}

TEST(writes_broadcast_indices) {
  CHECK(broadcastIndex({128}, {4, 128}, "i") == "(i % 128u)");
  CHECK(broadcastIndex({4, 1}, {4, 128}, "i") == "(i / 128u)");
  CHECK(broadcastIndex({5, 1, 3}, {5, 4, 3}, "i") == "(i / 12u) * 3u + (i % 3u)");
  CHECK(broadcastIndex({4, 1}, {5, 4, 3}, "i") == "((i / 3u) % 4u)");
}

TEST(rejects_operands_that_do_not_fit) {
  CHECK_THROWS(broadcastIndex({4, 128}, {128}, "i"), "cannot index");
  CHECK_THROWS(broadcastIndex({3}, {4}, "i"), "cannot broadcast");
}
