// Unit tests for the chunk walk: takeChunkExtents, which takes digits whole
// and then the major part of the last, and chunkDigitsFrom, which reads them
// from a tile's local order.

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"

#include "gtest/gtest.h"

namespace mlir::enzyme::distributed {
namespace {

using Extents = SmallVector<int64_t>;

// The extents taken, failing the test when the walk refuses.
Extents taken(ArrayRef<int64_t> extents, int64_t count) {
  std::variant<Extents, std::string> result = takeChunkExtents(extents, count);
  if (auto *reason = std::get_if<std::string>(&result)) {
    ADD_FAILURE() << "refused: " << *reason;
    return {};
  }
  return std::get<Extents>(result);
}

// Whether the walk refuses `count` over `extents`.
bool refuses(ArrayRef<int64_t> extents, int64_t count) {
  return std::holds_alternative<std::string>(takeChunkExtents(extents, count));
}

// A digit whose extent is the count is taken whole.
TEST(TakeChunkExtentsTest, CountEqualToDigit) {
  EXPECT_EQ(taken({4}, 4), (Extents{4}));
}

// The last digit gives its major part when what is left divides it.
TEST(TakeChunkExtentsTest, SplitsLastDigit) {
  EXPECT_EQ(taken({6}, 2), (Extents{2}));
  EXPECT_EQ(taken({6}, 3), (Extents{3}));
  EXPECT_EQ(taken({2, 2, 4}, 4), (Extents{2, 2}));
  EXPECT_EQ(taken({4, 4}, 8), (Extents{4, 2}));
  EXPECT_EQ(taken({2, 8}, 8), (Extents{2, 4}));
}

// Digits after the count is reached are not read.
TEST(TakeChunkExtentsTest, StopsAtCount) {
  EXPECT_EQ(taken({2, 3, 5}, 2), (Extents{2}));
  EXPECT_EQ(taken({2, 3, 5}, 6), (Extents{2, 3}));
}

// No digit is recut: a count that neither divides nor is divided by what is
// left is refused.
TEST(TakeChunkExtentsTest, RefusesRecut) {
  EXPECT_TRUE(refuses({6}, 4));
  EXPECT_TRUE(refuses({2, 3}, 3));
  EXPECT_TRUE(refuses({3, 2}, 2));
  EXPECT_TRUE(refuses({2, 3}, 4));
  EXPECT_TRUE(refuses({4}, 3));
}

// Digits that run out before the count are refused.
TEST(TakeChunkExtentsTest, RefusesRunningOut) {
  EXPECT_TRUE(refuses({2, 2}, 8));
  EXPECT_TRUE(refuses({}, 2));
}

// A tensor of one dimension per entry of `dims`, the digits at `held` held by
// mesh digits in order, in natural local order.
TensorAssignment tensorOf(SmallVector<SmallVector<int64_t>> dims,
                          SmallVector<std::optional<DigitPlace>> held = {}) {
  TensorAssignment tensor;
  tensor.dims = std::move(dims);
  tensor.layout = std::move(held);
  tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  return tensor;
}

using Walk = SmallVector<std::pair<DigitPlace, int64_t>>;

// The digits taken, failing the test when the walk refuses.
Walk walked(const TensorAssignment &tensor, DigitPlace place, int64_t count) {
  std::variant<SmallVector<ChunkDigit>, std::string> result =
      chunkDigitsFrom(tensor, place, count);
  if (auto *reason = std::get_if<std::string>(&result)) {
    ADD_FAILURE() << "refused: " << *reason;
    return {};
  }
  Walk digits;
  for (const ChunkDigit &digit : std::get<SmallVector<ChunkDigit>>(result))
    digits.push_back({digit.place, digit.extent});
  return digits;
}

// The walk starts at its place, not at the unheld digits before it.
TEST(ChunkDigitsFromTest, StartsAtPlace) {
  TensorAssignment tensor = tensorOf({{2, 2, 4}});
  EXPECT_EQ(walked(tensor, {0, 1}, 4),
            (Walk{{DigitPlace{0, 1}, 2}, {DigitPlace{0, 2}, 2}}));
}

// The walk continues into the following local dimensions, passing over
// digits of extent 1.
TEST(ChunkDigitsFromTest, CrossesDimensionsAndSkipsUnitDigits) {
  TensorAssignment tensor = tensorOf({{2, 1}, {1, 3}});
  EXPECT_EQ(walked(tensor, {0, 0}, 6),
            (Walk{{DigitPlace{0, 0}, 2}, {DigitPlace{1, 1}, 3}}));
}

// A count equal to the whole tile takes every unheld digit.
TEST(ChunkDigitsFromTest, CountOfWholeTile) {
  TensorAssignment tensor = tensorOf({{2, 3}, {4}}, {DigitPlace{0, 0}});
  EXPECT_EQ(walked(tensor, {0, 1}, 12),
            (Walk{{DigitPlace{0, 1}, 3}, {DigitPlace{1, 0}, 4}}));
}

// The walk follows the local order, not digit order, and stops at the count.
TEST(ChunkDigitsFromTest, FollowsLocalOrder) {
  TensorAssignment tensor = tensorOf({{4, 2}});
  tensor.localOrder = {{DigitPlace{0, 1}, DigitPlace{0, 0}}};
  EXPECT_EQ(walked(tensor, {0, 1}, 4),
            (Walk{{DigitPlace{0, 1}, 2}, {DigitPlace{0, 0}, 2}}));
}

// A count the tile's digits don't reach exactly is refused.
TEST(ChunkDigitsFromTest, RefusesUnreachedCount) {
  TensorAssignment tensor = tensorOf({{2, 3}});
  EXPECT_TRUE(
      std::holds_alternative<std::string>(chunkDigitsFrom(tensor, {0, 0}, 4)));
  EXPECT_TRUE(
      std::holds_alternative<std::string>(chunkDigitsFrom(tensor, {0, 0}, 12)));
}

// chunkCountOf multiplies a debug attribute's extents, refusing an empty
// list, an extent below 2 and a product past 64 bits.
TEST(ChunkCountOfTest, ProductOrRefusal) {
  EXPECT_EQ(std::get<int64_t>(chunkCountOf({2, 3})), 6);
  EXPECT_TRUE(std::holds_alternative<std::string>(chunkCountOf({})));
  EXPECT_TRUE(std::holds_alternative<std::string>(chunkCountOf({2, 1})));
  EXPECT_TRUE(
      std::holds_alternative<std::string>(chunkCountOf({int64_t{1} << 62, 4})));
}

} // namespace
} // namespace mlir::enzyme::distributed
