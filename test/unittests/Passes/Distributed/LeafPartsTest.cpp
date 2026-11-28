// Unit tests for the leaf resolver and the comparison check-parts relies on:
// the kernel parts read from an unbound program through a leaf's decisions
// must equal the parts read from the program with the decisions applied, and
// any mutated decision must be reported.

#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "gtest/gtest.h"

namespace mlir::enzyme::distributed {
namespace {

// A kernel of a 4x2 tensor with two slots: one per dimension. The mesh has two
// physical axes of 2. The kernel is read from IR in two forms:
// - unbound: dimension 0's slot is the logical axis A (extent 4) and
//   dimension 1's is the logical axis B (extent 2);
// - bound: A is a physical factor of axis 0 (2) then a device-local factor (2),
//   and B is a physical factor of axis 1 (2), which is the decision the tests
//   below give the resolver.
constexpr const char *kPrelude = R"mlir(
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %mesh_axes:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
)mlir";

constexpr const char *kKernelTail = R"mlir(
  %input = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  %result = distributed.DistributedKernel (%input : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<4>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x2xf32>):
    %negated = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x2xf32>
    distributed.DistributedYield (%negated : tensor<4x2xf32>)
  }
)mlir";

constexpr const char *kUnboundSlots = R"mlir(
  %logical_a = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %logical_b = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %factor_a = axis.factor %logical_a : !distributed.logical_mesh_axis<4> <4, 1>
  %factor_b = axis.factor %logical_b : !distributed.logical_mesh_axis<2> <2, 1>
  %slot_a = axis.product (%factor_a : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %slot_b = axis.product (%factor_b : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
)mlir";

constexpr const char *kBoundSlots = R"mlir(
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local_factor = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %physical_a = axis.factor %mesh_axes#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %physical_b = axis.factor %mesh_axes#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot_a = axis.product (%physical_a : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %local_factor : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_b = axis.product (%physical_b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
)mlir";

class LeafPartsTest : public ::testing::Test {
protected:
  LeafPartsTest() {
    context.loadDialect<DistributedDialect, axis::AxisDialect,
                        stablehlo::StablehloDialect, func::FuncDialect>();
  }

  OwningOpRef<ModuleOp> parse(const std::string &text) {
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(text, &context);
    EXPECT_TRUE(module) << "the test module must parse and verify";
    return module;
  }

  static DistributedKernelOp getKernel(ModuleOp module) {
    DistributedKernelOp kernel;
    module.walk([&](DistributedKernelOp op) { kernel = op; });
    return kernel;
  }

  // Passed as `physicalAxisOfA` to leave A without a physical factor.
  static constexpr size_t kNoPhysicalAxis = static_cast<size_t>(-1);

  // The decided factors of the two logical axes, built in `module`: a physical
  // factor of `physicalAxisOfA` (unless kNoPhysicalAxis) and a device-local
  // factor of `localExtent` for A, and a physical factor of `physicalAxisOfB`
  // for B.
  struct Decisions {
    LeafBindings bindings;
    // The detached ops the factors are built from.
    SmallVector<OwningOpRef<Operation *>> owned;
  };

  Decisions decide(ModuleOp module, size_t physicalAxisOfA, int64_t localExtent,
                   size_t physicalAxisOfB) {
    Decisions decisions;
    GetPhysicalMeshAxesOp meshAxes;
    SmallVector<Value> logical;
    module.walk([&](GetPhysicalMeshAxesOp op) { meshAxes = op; });
    module.walk([&](LogicalMeshAxesOp op) { logical.push_back(op.getAxis()); });
    OpBuilder builder(&context);
    Location loc = module.getLoc();
    auto factorOf = [&](Value axisValue, int64_t extent) {
      auto factor =
          builder.create<axis::AxisFactorOp>(loc, axisValue, extent, 1);
      decisions.owned.emplace_back(factor);
      return cast<TypedValue<axis::AxisFactorType>>(factor.getResult());
    };
    auto physical = [&](size_t axisIndex) {
      return factorOf(meshAxes->getResult(axisIndex), 2);
    };
    auto local = builder.create<DeviceLocalAxisOp>(loc, localExtent);
    decisions.owned.emplace_back(local);
    auto localFactor = factorOf(local.getResult(), localExtent);
    if (physicalAxisOfA == kNoPhysicalAxis)
      decisions.bindings[logical[0]] = {localFactor};
    else
      decisions.bindings[logical[0]] = {physical(physicalAxisOfA), localFactor};
    decisions.bindings[logical[1]] = {physical(physicalAxisOfB)};
    return decisions;
  }

  // The kernel part the leaf's decisions give the unbound kernel.
  FailureOr<KernelPart> readLeaf(DistributedKernelOp kernel,
                                 const LeafBindings &bindings) {
    auto resolve = leafResolver(bindings);
    return readKernelPart(kernel, /*multiplicity=*/1, resolve, meshOf(kernel));
  }

  // The reference part of the kernel as the bound IR states it.
  FailureOr<KernelPart> readBound(DistributedKernelOp kernel) {
    return readKernelPart(kernel, /*multiplicity=*/1, readSlotFactors,
                          meshOf(kernel));
  }

  static PhysicalMeshOp meshOf(DistributedKernelOp kernel) {
    return *findUniquePhysicalMesh(kernel->getParentOfType<ModuleOp>());
  }

  std::string unbound() {
    return std::string("module {") + kPrelude + kUnboundSlots + kKernelTail +
           "}";
  }
  std::string bound() {
    return std::string("module {") + kPrelude + kBoundSlots + kKernelTail + "}";
  }

  MLIRContext context;
};

// The decisions that match the bound IR give the same factors as reading the
// bound IR, so nothing is reported.
TEST_F(LeafPartsTest, MatchingDecisionsAgreeWithBoundReading) {
  OwningOpRef<ModuleOp> unboundModule = parse(unbound());
  OwningOpRef<ModuleOp> boundModule = parse(bound());
  Decisions decisions = decide(*unboundModule, 0, 2, 1);

  FailureOr<KernelPart> leaf =
      readLeaf(getKernel(*unboundModule), decisions.bindings);
  FailureOr<KernelPart> reference = readBound(getKernel(*boundModule));
  ASSERT_TRUE(succeeded(leaf));
  ASSERT_TRUE(succeeded(reference));

  // Slot A: physical axis 0 (2) then local (2); slot B: physical axis 1 (2).
  ASSERT_EQ(leaf->slots.size(), 2u);
  ASSERT_EQ(leaf->slots[0].size(), 2u);
  EXPECT_EQ(leaf->slots[0][0].kind, SlotFactor::Kind::Physical);
  EXPECT_EQ(leaf->slots[0][0].axis, 0u);
  EXPECT_EQ(leaf->slots[0][0].extent, 2);
  EXPECT_EQ(leaf->slots[0][1].kind, SlotFactor::Kind::DeviceLocal);
  EXPECT_EQ(leaf->slots[0][1].extent, 2);
  ASSERT_EQ(leaf->slots[1].size(), 1u);
  EXPECT_EQ(leaf->slots[1][0].axis, 1u);

  EXPECT_TRUE(describeKernelMismatch(*leaf, *reference).empty());
}

// Decided factors of other extents that still multiply to the axis extent
// change the kernel's slots.
TEST_F(LeafPartsTest, WrongExtentIsReported) {
  OwningOpRef<ModuleOp> unboundModule = parse(unbound());
  OwningOpRef<ModuleOp> boundModule = parse(bound());
  // A is one device-local factor of extent 4 instead of a physical factor of 2
  // and a device-local factor of 2.
  Decisions decisions =
      decide(*unboundModule, kNoPhysicalAxis, /*localExtent=*/4, 1);

  FailureOr<KernelPart> leaf =
      readLeaf(getKernel(*unboundModule), decisions.bindings);
  FailureOr<KernelPart> reference = readBound(getKernel(*boundModule));
  ASSERT_TRUE(succeeded(leaf));
  ASSERT_TRUE(succeeded(reference));

  SmallVector<std::string> mismatches =
      describeKernelMismatch(*leaf, *reference);
  ASSERT_FALSE(mismatches.empty());
  EXPECT_NE(mismatches.front().find("slot factors"), std::string::npos);
}

// Swapping which physical axis the two slots hold keeps the canonical slots
// (they drop which axis holds a digit), so only the slot factors themselves
// show the difference.
TEST_F(LeafPartsTest, SwappedDigitIsReported) {
  OwningOpRef<ModuleOp> unboundModule = parse(unbound());
  OwningOpRef<ModuleOp> boundModule = parse(bound());
  Decisions decisions = decide(*unboundModule, /*physicalAxisOfA=*/1,
                               /*localExtent=*/2, /*physicalAxisOfB=*/0);

  FailureOr<KernelPart> leaf =
      readLeaf(getKernel(*unboundModule), decisions.bindings);
  FailureOr<KernelPart> reference = readBound(getKernel(*boundModule));
  ASSERT_TRUE(succeeded(leaf));
  ASSERT_TRUE(succeeded(reference));
  EXPECT_EQ(leaf->canonicalSlots, reference->canonicalSlots);

  SmallVector<std::string> mismatches =
      describeKernelMismatch(*leaf, *reference);
  ASSERT_FALSE(mismatches.empty());
  EXPECT_NE(mismatches.front().find("slot factors"), std::string::npos);
}

} // namespace
} // namespace mlir::enzyme::distributed
