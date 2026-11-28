// Value-level tests of the collective memo (CollectiveMemo.h): the canonical
// key, the frontier built from plan(), and its evaluation against plan().

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveMemo.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveDecomposer.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::enzyme::distributed {
namespace {

// Builds a NormalizedCollective out of gadgets that are each a row of the
// normal form, one mesh atom per axis so that axis i holds atom i.
class CollectiveBuilder {
public:
  explicit CollectiveBuilder(int64_t payloadElements,
                             int64_t elementBytes = 4) {
    collective.elementBytes = elementBytes;
    collective.payloadBytes = payloadElements * elementBytes;
  }

  // (Tile, Replicate): all-gather of a tile atom of `extent`.
  size_t allGather(uint64_t extent) {
    size_t mesh = addAtom(extent);
    size_t dim = outDims++;
    collective.tileAtoms.push_back({false, dim, 0, extent, meshLabel(mesh)});
    collective.meshAtoms[mesh].in = {AtomRole::Tile,
                                     AtomLabel{AtomSpace::OutTile, dim, 0}};
    return mesh;
  }

  // (Tile, Tile): all-to-all of a tile atom of `extent`.
  size_t allToAll(uint64_t extent) {
    size_t mesh = allGather(extent);
    size_t dim = inDims++;
    collective.tileAtoms.push_back({true, dim, 0, extent, meshLabel(mesh)});
    collective.meshAtoms[mesh].out = {AtomRole::Tile,
                                      AtomLabel{AtomSpace::InTile, dim, 0}};
    return mesh;
  }

  // (Reduced, Replicate): all-reduce.
  size_t allReduce(uint64_t extent) {
    size_t mesh = addAtom(extent);
    collective.meshAtoms[mesh].in = {AtomRole::Reduced};
    collective.reductionKind = ReductionKind::Add;
    return mesh;
  }

  // (Reduced, Tile): reduce-scatter, whose result is the digit's slice of an
  // input tile atom of `extent`.
  size_t reduceScatter(uint64_t extent) {
    size_t mesh = addAtom(extent);
    size_t dim = inDims++;
    collective.tileAtoms.push_back({true, dim, 0, extent, meshLabel(mesh)});
    collective.meshAtoms[mesh].in = {AtomRole::Reduced};
    collective.meshAtoms[mesh].out = {AtomRole::Tile,
                                      AtomLabel{AtomSpace::InTile, dim, 0}};
    collective.reductionKind = ReductionKind::Add;
    return mesh;
  }

  // (Replicate, Replicate): a digit nothing happens on.
  size_t idle(uint64_t extent) { return addAtom(extent); }

  // The mesh costs: per-axis bandwidth and round latency.
  MeshCostParams params(std::vector<double> bandwidth,
                        std::vector<int64_t> roundLatency,
                        int64_t launch) const {
    std::vector<uint64_t> extents;
    for (const MeshAtom &atom : collective.meshAtoms)
      extents.push_back(atom.extent);
    return MeshCostParams(extents, std::move(bandwidth),
                          std::move(roundLatency), launch);
  }

  NormalizedCollective collective;

private:
  AtomLabel meshLabel(size_t index) const {
    return {AtomSpace::Mesh, collective.meshAtoms[index].axis, 0};
  }
  size_t addAtom(uint64_t extent) {
    size_t axis = collective.meshAtoms.size();
    collective.meshAtoms.push_back(
        {axis, 0, extent, 1, {AtomRole::Replicate}, {AtomRole::Replicate}});
    return axis;
  }
  size_t inDims = 0, outDims = 0;
};

int64_t planned(const NormalizedCollective &collective,
                const MeshCostParams &params) {
  std::string reason;
  std::optional<std::vector<PrimitiveStep>> chain =
      plan(collective, params, reason);
  EXPECT_TRUE(chain) << reason;
  return chain ? totalDuration(*chain) : 0;
}

TEST(CollectiveMemoKey, DigitOrderDoesNotChangeTheKey) {
  CollectiveBuilder first(1024);
  first.allGather(2);
  first.allToAll(4);
  first.allReduce(2);
  CollectiveBuilder second(1024);
  second.allReduce(2);
  second.allToAll(4);
  second.allGather(2);
  EXPECT_EQ(canonical(maskFromNormalized(first.collective)),
            canonical(maskFromNormalized(second.collective)));
}

TEST(CollectiveMemoKey, TiedDigitsInEitherOrderShareAKey) {
  CollectiveBuilder first(1024);
  first.allToAll(2);
  first.allToAll(2);
  CollectiveBuilder second(1024);
  second.allToAll(2);
  second.allToAll(2);
  // Swap the two digits' tile labels: the second all-to-all's tile atoms come
  // first.
  std::swap(second.collective.tileAtoms[0], second.collective.tileAtoms[2]);
  std::swap(second.collective.tileAtoms[1], second.collective.tileAtoms[3]);
  EXPECT_EQ(canonical(maskFromNormalized(first.collective)),
            canonical(maskFromNormalized(second.collective)));
}

TEST(CollectiveMemoKey, DifferentStructureGivesADifferentKey) {
  auto keyOf = [](auto build, int64_t elements = 1024, int64_t bytes = 4) {
    CollectiveBuilder builder(elements, bytes);
    build(builder);
    return canonical(maskFromNormalized(builder.collective));
  };
  Key gather = keyOf([](auto &b) { b.allGather(2); });
  EXPECT_NE(gather, keyOf([](auto &b) { b.allGather(4); }));
  EXPECT_NE(gather, keyOf([](auto &b) { b.allToAll(2); }));
  EXPECT_NE(gather, keyOf([](auto &b) { b.allReduce(2); }));
  EXPECT_NE(gather, keyOf([](auto &b) {
              b.allGather(2);
              b.allGather(2);
            }));
  // The element width and the payload's divisibility class are in the key.
  EXPECT_NE(gather, keyOf([](auto &b) { b.allGather(2); }, 1024, 2));
  EXPECT_NE(gather, keyOf([](auto &b) { b.allGather(2); }, 1025));
  // The payload's size beyond its class is not.
  EXPECT_EQ(gather, keyOf([](auto &b) { b.allGather(2); }, 4096));
}

// A digit that feeds itself communicates nothing, so it is not in the mask.
TEST(CollectiveMemoKey, ASelfFeedingDigitIsNotInTheKey) {
  CollectiveBuilder base(1024), withSelfFeeding(1024);
  base.allGather(2);
  withSelfFeeding.allGather(2);
  size_t digit = withSelfFeeding.idle(8);
  MeshAtom &atom = withSelfFeeding.collective.meshAtoms[digit];
  atom.in = {AtomRole::Mesh, AtomLabel{AtomSpace::Mesh, atom.axis, atom.atom}};
  atom.out = atom.in;
  Mask mask = maskFromNormalized(withSelfFeeding.collective);
  EXPECT_EQ(mask.digits.size(), 1u);
  EXPECT_EQ(canonical(maskFromNormalized(base.collective)), canonical(mask));
}

// A reduce-scatter then an all-to-all over digits of extent 2 needs the payload
// to divide by 4, which 6 elements do not and 8 do, although both are 0 modulo
// the lcm of the extents. The memo must tell the two apart and price each as
// plan() does.
TEST(CollectiveMemoKey, DivisibilityIsByTheProductOfTheExtents) {
  auto build = [](int64_t elements) {
    CollectiveBuilder builder(elements);
    builder.reduceScatter(2);
    builder.allToAll(2);
    return builder;
  };
  CollectiveBuilder six = build(6), eight = build(8);
  Mask sixMask = maskFromNormalized(six.collective);
  Mask eightMask = maskFromNormalized(eight.collective);
  EXPECT_NE(canonical(sixMask), canonical(eightMask));

  CostCache cache;
  CollectiveMemo memo(cache, "test");
  for (CollectiveBuilder *builder : {&six, &eight}) {
    MeshCostParams params = builder->params({725, 725}, {2000, 2000}, 2000);
    Mask mask = maskFromNormalized(builder->collective);
    ASSERT_FALSE(isGreedyClass(mask));
    std::optional<int64_t> price =
        memo.price(mask, bindingOf(builder->collective, params),
                   builder->collective.payloadBytes);
    ASSERT_TRUE(price);
    EXPECT_EQ(*price, planned(builder->collective, params));
  }
}

TEST(CollectiveMemoKey, ReductionKindIsInTheKey) {
  CollectiveBuilder add(1024), maximum(1024);
  add.allReduce(2);
  maximum.allReduce(2);
  maximum.collective.reductionKind = ReductionKind::Max;
  EXPECT_NE(canonical(maskFromNormalized(add.collective)),
            canonical(maskFromNormalized(maximum.collective)));
}

TEST(CollectiveMemoMask, IdleDigitsAreDroppedUnlessAConjugationCouldUseThem) {
  CollectiveBuilder base(1024), withSmallIdle(1024), withLargeIdle(1024);
  base.allGather(4);
  withSmallIdle.allGather(4);
  withSmallIdle.idle(2);
  withLargeIdle.allGather(4);
  withLargeIdle.idle(4);
  EXPECT_EQ(maskFromNormalized(withSmallIdle.collective).digits.size(), 1u);
  EXPECT_EQ(canonical(maskFromNormalized(base.collective)),
            canonical(maskFromNormalized(withSmallIdle.collective)));
  EXPECT_EQ(maskFromNormalized(withLargeIdle.collective).digits.size(), 2u);
}

TEST(CollectiveMemoMask, GreedyClass) {
  CollectiveBuilder oneReduction(1024), twoReductions(1024), freeDigit(1024),
      relayout(1024);
  oneReduction.allReduce(2);
  twoReductions.allReduce(2);
  twoReductions.allReduce(2);
  freeDigit.allGather(4);
  freeDigit.idle(4);
  relayout.allToAll(2);
  relayout.allToAll(4);
  EXPECT_FALSE(isGreedyClass(maskFromNormalized(oneReduction.collective)));
  EXPECT_TRUE(isGreedyClass(maskFromNormalized(twoReductions.collective)));
  EXPECT_TRUE(isGreedyClass(maskFromNormalized(freeDigit.collective)));
  EXPECT_FALSE(isGreedyClass(maskFromNormalized(relayout.collective)));
}

TEST(CollectiveMemoFrontier, AnAllGatherHasOnePlan) {
  CollectiveBuilder builder(1 << 14);
  builder.allGather(4);
  Frontier frontier =
      buildFrontier(canonicalize(maskFromNormalized(builder.collective)).mask);
  ASSERT_EQ(frontier.size(), 1u);
  ASSERT_EQ(frontier.front().steps.size(), 1u);
  EXPECT_EQ(frontier.front().steps.front().kind, PrimitiveKind::AllGather);
}

TEST(CollectiveMemoFrontier,
     AnAllToAllIsOneChainWhoseAlgorithmIsChosenWhenPriced) {
  // Pairwise exchange and Bruck trade rounds for volume (N9): the chain is one
  // step, and the footprint picks the algorithm at the binding.
  CollectiveBuilder builder(1 << 14);
  builder.allToAll(4);
  Frontier frontier =
      buildFrontier(canonicalize(maskFromNormalized(builder.collective)).mask);
  EXPECT_EQ(frontier.size(), 1u);
}

// The memo price against plan() on bindings and payloads other than the ones
// the frontier was sampled at.
TEST(CollectiveMemoEvaluate, MatchesPlanOutsideTheSample) {
  CostCache cache;
  CollectiveMemo memo(cache, "test");
  struct Net {
    std::vector<double> bandwidth;
    std::vector<int64_t> latency;
    int64_t launch;
  };
  const Net nets[] = {{{50, 50}, {1000, 1000}, 5000},
                      {{300, 17}, {2500, 9000}, 1700},
                      {{23, 411}, {12000, 800}, 9000},
                      {{90, 90}, {4000, 300}, 400}};
  for (int64_t elements : {1 << 12, 3 << 15, 1 << 20})
    for (const Net &net : nets) {
      CollectiveBuilder builder(elements);
      builder.allToAll(4);
      builder.allGather(2);
      MeshCostParams params =
          builder.params(net.bandwidth, net.latency, net.launch);
      Mask mask = maskFromNormalized(builder.collective);
      ASSERT_FALSE(isGreedyClass(mask));
      std::optional<int64_t> price =
          memo.price(mask, bindingOf(builder.collective, params),
                     builder.collective.payloadBytes);
      ASSERT_TRUE(price);
      EXPECT_EQ(*price, planned(builder.collective, params));
    }
  // One mask: built once, then answered from the cache.
  EXPECT_EQ(memo.stats().builds, 1u);
  EXPECT_EQ(memo.stats().hits, 11u);
}

TEST(CollectiveMemoEvaluate, SharedAxisBinding) {
  CostCache cache;
  CollectiveMemo memo(cache, "test");
  CollectiveBuilder builder(1 << 16);
  builder.allGather(2);
  builder.allToAll(2);
  MeshCostParams params = builder.params({80, 30}, {1500, 6000}, 3000);
  Mask mask = maskFromNormalized(builder.collective);
  CostBinding binding = bindingOf(builder.collective, params);
  std::optional<int64_t> price =
      memo.price(mask, binding, builder.collective.payloadBytes);
  ASSERT_TRUE(price);
  EXPECT_EQ(*price, planned(builder.collective, params));
}

// A conjugation (a swap onto an idle digit, then the step there) is only
// offered by plan() onto a strictly faster axis, so a plan stored from a sample
// where it won must not be priced where the idle digit's axis is not faster.
TEST(CollectiveMemoEvaluate, ConjugationNeedsAFasterAxis) {
  CostCache cache;
  CollectiveMemo memo(cache, "test");
  CollectiveBuilder builder(32);
  builder.allReduce(3);
  builder.idle(3);
  Mask mask = maskFromNormalized(builder.collective);
  ASSERT_FALSE(isGreedyClass(mask));
  int64_t payloadBytes = builder.collective.payloadBytes;

  // Axis 0 holds the reduced digit, axis 1 the idle one.
  MeshCostParams faster = builder.params({50, 725}, {15000, 2000}, 2000);
  MeshCostParams slower = builder.params({725, 50}, {15000, 2000}, 2000);
  CostBinding fasterBinding = bindingOf(builder.collective, faster);
  CostBinding slowerBinding = bindingOf(builder.collective, slower);
  // The frontier is over the canonical mask's digits.
  CanonicalMask canonicalMask = canonicalize(mask);
  auto inCanonicalOrder = [&](CostBinding binding) {
    CostBinding reordered = binding;
    for (auto [position, original] : llvm::enumerate(canonicalMask.digitOrder))
      reordered.axisOf[position] = binding.axisOf[original];
    return reordered;
  };
  std::optional<SymbolicPlan> conjugated = sampledPlan(
      canonicalMask.mask, inCanonicalOrder(fasterBinding), payloadBytes);
  ASSERT_TRUE(conjugated);
  ASSERT_EQ(conjugated->guards.size(), 1u);
  Frontier frontier = {*conjugated};

  std::optional<int64_t> atSample =
      evaluate(frontier, inCanonicalOrder(fasterBinding), payloadBytes);
  ASSERT_TRUE(atSample);
  EXPECT_EQ(*atSample, planned(builder.collective, faster));
  EXPECT_FALSE(
      evaluate(frontier, inCanonicalOrder(slowerBinding), payloadBytes));

  // Through the memo, a frontier with nothing legal falls back to
  // greedyPrice().
  cache.insertCollectiveFrontier("test", canonicalMask.key, frontier);
  std::optional<int64_t> price = memo.price(mask, slowerBinding, payloadBytes);
  ASSERT_TRUE(price);
  EXPECT_EQ(*price, greedyPrice(mask, slowerBinding, payloadBytes));
  EXPECT_EQ(memo.stats().greedyPrices, 1u);
}

TEST(CollectiveMemoEvaluate, GreedyClassUsesTheGreedyOrderer) {
  CostCache cache;
  CollectiveMemo memo(cache, "test");
  CollectiveBuilder builder(1 << 16);
  builder.allReduce(2);
  builder.allReduce(4);
  MeshCostParams params = builder.params({80, 30}, {1500, 6000}, 3000);
  Mask mask = maskFromNormalized(builder.collective);
  ASSERT_TRUE(isGreedyClass(mask));
  CostBinding binding = bindingOf(builder.collective, params);
  std::optional<int64_t> price =
      memo.price(mask, binding, builder.collective.payloadBytes);
  ASSERT_TRUE(price);
  EXPECT_EQ(*price,
            greedyPrice(mask, binding, builder.collective.payloadBytes));
  int64_t reference = planned(builder.collective, params);
  EXPECT_NEAR(double(*price), double(reference), 1e-3 * reference);
  EXPECT_EQ(memo.stats().greedyPrices, 1u);
  EXPECT_EQ(memo.stats().builds, 0u);
}

TEST(CollectiveMemoCache, FrontiersAreKeyedByTarget) {
  CostCache cache;
  Frontier frontier(1);
  cache.insertCollectiveFrontier("gpu", "key", frontier);
  EXPECT_TRUE(cache.lookupCollectiveFrontier("gpu", "key"));
  EXPECT_FALSE(cache.lookupCollectiveFrontier("cpu", "key"));
  EXPECT_FALSE(cache.lookupCollectiveFrontier("gpu", "other"));
}

} // namespace
} // namespace mlir::enzyme::distributed
