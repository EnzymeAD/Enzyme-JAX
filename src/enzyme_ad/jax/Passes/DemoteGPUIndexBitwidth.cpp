//===- DemoteGPUIndexBitwidth.cpp - Use a 32-bit index in GPU modules -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file sets a 32-bit index in the data layout of each GPU module whose
// `index` values provably fit in a signed 32-bit integer. The module is then
// lowered with 32-bit address arithmetic, which is cheaper on GPUs than 64-bit
// arithmetic.
//
// With a 32-bit index, every operation on `index` computes the low 32 bits of
// its 64-bit result. For the operations the pass accepts, this is the
// sign-extension of the 64-bit result whenever all their `index` operands and
// results fit in a signed 32-bit integer, so the module computes the same
// values with either bitwidth. An integer range analysis bounds these values.
// The pass only looks at the module itself: the launch sizes of a kernel are
// bounded by its `known_block_size` and `known_grid_size` attributes, which
// gpu-kernel-outlining sets from constant launch sizes, and its integer
// arguments are unbounded.
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Analysis/DataFlow/Utils.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_DEMOTEGPUINDEXBITWIDTHPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using dataflow::IntegerValueRangeLattice;

namespace {

/// The index bitwidth the pass demotes GPU modules to.
constexpr unsigned kDemotedBitwidth = 32;

/// The largest magnitude a demoted `index` holds, as an unsigned number.
constexpr uint64_t kDemotedMax = std::numeric_limits<int32_t>::max();

bool isIndexLike(Type type) {
  return isa<IndexType>(getElementTypeOrSelf(type));
}

bool touchesIndex(Operation *op) {
  return llvm::any_of(op->getOperandTypes(), isIndexLike) ||
         llvm::any_of(op->getResultTypes(), isIndexLike);
}

/// Decides whether a GPU module computes the same values with a 32-bit index,
/// and if not, records the first operation that may not.
class DemotionChecker {
public:
  DemotionChecker(DataFlowSolver &solver, gpu::GPUModuleOp gpuModule)
      : solver(solver), gpuModule(gpuModule),
        dataLayout(DataLayout::closest(gpuModule)) {}

  /// Returns true if `gpuModule` can be demoted. Otherwise, `getBlocker` and
  /// `getReason` describe why not.
  bool check() {
    WalkResult result = gpuModule.getBodyRegion().walk([&](Operation *op) {
      if (failed(checkOp(op)))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });
    return !result.wasInterrupted();
  }

  Operation *getBlocker() const { return blocker; }
  StringRef getReason() const { return reason; }

private:
  LogicalResult fail(Operation *op, const Twine &message) {
    blocker = op;
    reason = message.str();
    return failure();
  }

  /// Returns the range of `value`, or nullptr if no execution computes it.
  const ConstantIntRanges *getRange(Value value) const {
    auto *lattice = solver.lookupState<IntegerValueRangeLattice>(value);
    if (!lattice || lattice->getValue().isUninitialized())
      return nullptr;
    return &lattice->getValue().getValue();
  }

  static bool fitsDemoted(const ConstantIntRanges &range) {
    unsigned width = range.smin().getBitWidth();
    if (width <= kDemotedBitwidth)
      return true;
    return range.smin().sge(
               APInt::getSignedMinValue(kDemotedBitwidth).sext(width)) &&
           range.smax().sle(
               APInt::getSignedMaxValue(kDemotedBitwidth).sext(width));
  }

  /// Returns the largest magnitude `value` takes, saturated to UINT64_MAX.
  uint64_t getMaxMagnitude(const ConstantIntRanges &range) const {
    uint64_t low = range.smin().abs().getLimitedValue();
    uint64_t high = range.smax().abs().getLimitedValue();
    return std::max(low, high);
  }

  LogicalResult checkValue(Operation *op, Value value) {
    if (failed(checkType(op, value.getType())))
      return failure();
    if (!isIndexLike(value.getType()) || value.use_empty())
      return success();
    const ConstantIntRanges *range = getRange(value);
    if (!range || fitsDemoted(*range))
      return success();
    std::string text;
    llvm::raw_string_ostream os(text);
    os << "index value in [" << range->smin() << ", " << range->smax()
       << "] may not fit in i32";
    return fail(op, text);
  }

  /// Checks the parts of `type` whose lowering depends on the index bitwidth.
  LogicalResult checkType(Operation *op, Type type) {
    auto memref = dyn_cast<MemRefType>(type);
    if (!memref)
      return success();
    // An index in memory may be shared with the host, which reads it as i64.
    if (isIndexLike(memref.getElementType()))
      return fail(op, "memref of index elements");
    for (int64_t size : memref.getShape())
      if (!ShapedType::isDynamic(size) &&
          static_cast<uint64_t>(size) > kDemotedMax)
        return fail(op, "memref dimension may not fit in i32");
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(memref.getStridesAndOffset(strides, offset)))
      return success();
    strides.push_back(offset);
    for (int64_t stride : strides)
      if (!ShapedType::isDynamic(stride) &&
          static_cast<uint64_t>(std::abs(stride)) > kDemotedMax)
        return fail(op, "memref stride or offset may not fit in i32");
    return success();
  }

  /// Returns the largest magnitude `value` takes, or std::nullopt if no
  /// execution computes it.
  std::optional<uint64_t> getMaxMagnitude(OpFoldResult value) const {
    if (std::optional<int64_t> constant = getConstantIntValue(value))
      return static_cast<uint64_t>(std::abs(*constant));
    const ConstantIntRanges *range = getRange(cast<Value>(value));
    if (!range)
      return std::nullopt;
    return getMaxMagnitude(*range);
  }

  /// Returns the largest magnitude of the element offset of `memref`, which a
  /// memref lowered to a descriptor holds in the index type, or failure if it
  /// is unknown.
  FailureOr<uint64_t> getMaxOffset(Value memref) const {
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(cast<MemRefType>(memref.getType())
                   .getStridesAndOffset(strides, offset)))
      return failure();
    if (!ShapedType::isDynamic(offset))
      return static_cast<uint64_t>(std::abs(offset));
    auto subview = memref.getDefiningOp<memref::SubViewOp>();
    SmallVector<int64_t> sourceStrides;
    if (!subview ||
        failed(subview.getSourceType().getStridesAndOffset(sourceStrides,
                                                           offset)) ||
        llvm::any_of(sourceStrides, ShapedType::isDynamic))
      return failure();
    FailureOr<uint64_t> bound = getMaxOffset(subview.getSource());
    if (failed(bound))
      return failure();
    for (auto [subviewOffset, stride] :
         llvm::zip_equal(subview.getMixedOffsets(), sourceStrides)) {
      std::optional<uint64_t> maxOffset = getMaxMagnitude(subviewOffset);
      // The subview is dead, and so are the accesses through it.
      if (!maxOffset)
        return uint64_t(0);
      *bound = llvm::SaturatingMultiplyAdd(
          *maxOffset, static_cast<uint64_t>(std::abs(stride)), *bound);
    }
    return bound;
  }

  /// Checks a memory access. A memref lowered to a descriptor linearizes the
  /// indices of the access into an element offset in the index type, so the
  /// offset has to fit as well.
  LogicalResult checkAccess(Operation *op, Value memref, ValueRange indices) {
    SmallVector<int64_t> strides;
    int64_t offset;
    FailureOr<uint64_t> bound = getMaxOffset(memref);
    if (failed(bound) ||
        failed(cast<MemRefType>(memref.getType())
                   .getStridesAndOffset(strides, offset)) ||
        llvm::any_of(strides, ShapedType::isDynamic))
      return fail(op, "memory access with a dynamic layout");
    for (auto [index, stride] : llvm::zip_equal(indices, strides)) {
      const ConstantIntRanges *range = getRange(index);
      // The access is dead.
      if (!range)
        return success();
      *bound = llvm::SaturatingMultiplyAdd(
          getMaxMagnitude(*range), static_cast<uint64_t>(std::abs(stride)),
          *bound);
    }
    if (*bound > kDemotedMax)
      return fail(op, "linearized memory access offset may not fit in i32");
    return success();
  }

  /// Checks a subview, whose lowering computes the offset of its result, and
  /// the strides of its result if they are dynamic, in the index type.
  LogicalResult checkSubView(memref::SubViewOp subview) {
    if (llvm::any_of(subview.getStaticStrides(), ShapedType::isDynamic))
      return fail(subview, "subview with dynamic strides");
    FailureOr<uint64_t> bound = getMaxOffset(subview.getResult());
    if (failed(bound))
      return fail(subview, "subview of a memref with a dynamic layout");
    if (*bound > kDemotedMax)
      return fail(subview, "subview offset may not fit in i32");
    return success();
  }

  /// Checks an allocation, whose lowering computes its size in bytes in the
  /// index type.
  LogicalResult checkAlloc(Operation *op, MemRefType type,
                           ValueRange dynamicSizes) {
    if (failed(checkType(op, type)))
      return failure();
    if (!type.getLayout().isIdentity())
      return fail(op, "allocation with a non-identity layout");
    Type elementType = type.getElementType();
    if (!elementType.isIntOrFloat() && !isa<VectorType>(elementType) &&
        !LLVM::isCompatibleType(elementType))
      return fail(op, "allocation of an element type of unknown size");
    llvm::TypeSize elementSize = dataLayout.getTypeSize(elementType);
    if (elementSize.isScalable())
      return fail(op, "allocation of a scalable element type");
    uint64_t bytes = elementSize.getFixedValue();
    auto dynamicSize = dynamicSizes.begin();
    for (int64_t size : type.getShape()) {
      uint64_t maxSize;
      if (ShapedType::isDynamic(size)) {
        const ConstantIntRanges *range = getRange(*dynamicSize++);
        // The allocation is dead.
        if (!range)
          return success();
        maxSize = getMaxMagnitude(*range);
      } else {
        maxSize = size;
      }
      bytes = llvm::SaturatingMultiply(bytes, maxSize);
    }
    if (bytes > kDemotedMax)
      return fail(op, "allocation size may not fit in i32");
    return success();
  }

  /// Checks the induction variable increment of a loop lowered to a CFG, which
  /// computes `iv + step` once past the last iteration.
  LogicalResult checkLoop(Operation *op, Value lowerBound, Value upperBound,
                          Value step, bool unsignedCmp) {
    if (!isIndexLike(step.getType()))
      return success();
    const ConstantIntRanges *lowerRange = getRange(lowerBound);
    const ConstantIntRanges *upperRange = getRange(upperBound);
    const ConstantIntRanges *stepRange = getRange(step);
    // The loop is dead.
    if (!lowerRange || !upperRange || !stepRange)
      return success();
    if (!stepRange->smin().isStrictlyPositive())
      return fail(op, "loop step may not be positive");
    if (unsignedCmp &&
        (lowerRange->smin().isNegative() || upperRange->smin().isNegative()))
      return fail(op, "unsigned loop bound may be negative");
    bool overflow = false;
    APInt last = upperRange->smax().sadd_ov(stepRange->smax(), overflow);
    if (overflow || last.sgt(kDemotedMax + 1))
      return fail(op, "loop induction variable increment may not fit in i32");
    return success();
  }

  /// Checks an arith op with an index operand or result.
  LogicalResult checkArith(Operation *op) {
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::DivUIOp, arith::RemSIOp, arith::RemUIOp, arith::CeilDivSIOp,
             arith::CeilDivUIOp, arith::FloorDivSIOp, arith::MinSIOp,
             arith::MaxSIOp, arith::MinUIOp, arith::MaxUIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRSIOp,
             arith::ShRUIOp, arith::CmpIOp, arith::SelectOp, arith::ConstantOp,
             arith::IndexCastOp, arith::IndexCastUIOp, arith::SIToFPOp,
             arith::UIToFPOp>(op))
      return fail(op, "unsupported operation on index");

    // Unsigned operations read a negative operand as a different number in
    // 32 and 64 bits.
    if (isa<arith::DivUIOp, arith::RemUIOp, arith::CeilDivUIOp, arith::ShRUIOp,
            arith::IndexCastUIOp, arith::UIToFPOp>(op))
      for (Value operand : op->getOperands())
        if (isIndexLike(operand.getType()))
          if (const ConstantIntRanges *range = getRange(operand);
              range && range->smin().isNegative())
            return fail(op, "unsigned operation on a possibly negative index");

    // A shift by the bitwidth or more is poison.
    if (isa<arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp>(op))
      if (const ConstantIntRanges *range = getRange(op->getOperand(1));
          range &&
          (range->smin().isNegative() || range->smax().uge(kDemotedBitwidth)))
        return fail(op, "index shift amount may be 32 or more");

    // INT32_MIN / -1 overflows in 32 bits only.
    if (isa<arith::DivSIOp, arith::RemSIOp, arith::CeilDivSIOp,
            arith::FloorDivSIOp>(op)) {
      const ConstantIntRanges *lhs = getRange(op->getOperand(0));
      const ConstantIntRanges *rhs = getRange(op->getOperand(1));
      if (lhs && rhs) {
        unsigned width = lhs->smin().getBitWidth();
        APInt minusOne = APInt::getAllOnes(width);
        if (lhs->smin().sle(
                APInt::getSignedMinValue(kDemotedBitwidth).sext(width)) &&
            rhs->smin().sle(minusOne) && rhs->smax().sge(minusOne))
          return fail(op, "signed division may overflow in i32");
      }
    }
    return success();
  }

  /// Checks the operation-specific parts of `op` whose lowering depends on the
  /// index bitwidth.
  LogicalResult checkSemantics(Operation *op) {
    return TypeSwitch<Operation *, LogicalResult>(op)
        .Case([&](memref::LoadOp load) {
          return checkAccess(op, load.getMemRef(), load.getIndices());
        })
        .Case([&](memref::StoreOp store) {
          return checkAccess(op, store.getMemRef(), store.getIndices());
        })
        .Case([&](memref::AtomicRMWOp rmw) {
          return checkAccess(op, rmw.getMemref(), rmw.getIndices());
        })
        .Case([&](memref::GenericAtomicRMWOp rmw) {
          return checkAccess(op, rmw.getMemref(), rmw.getIndices());
        })
        .Case([&](enzyme::AtomicRMWOp rmw) {
          return checkAccess(op, rmw.getMemref(), rmw.getIndices());
        })
        .Case([&](memref::PrefetchOp prefetch) {
          return checkAccess(op, prefetch.getMemref(), prefetch.getIndices());
        })
        .Case([&](memref::SubViewOp subview) { return checkSubView(subview); })
        .Case([&](memref::AllocaOp alloca) {
          return checkAlloc(op, alloca.getType(), alloca.getDynamicSizes());
        })
        .Case([&](memref::AllocOp alloc) {
          return checkAlloc(op, alloc.getType(), alloc.getDynamicSizes());
        })
        .Case<memref::DimOp, memref::CastOp, memref::GetGlobalOp,
              memref::DeallocOp, memref::AtomicYieldOp, memref::AllocaScopeOp,
              memref::AllocaScopeReturnOp, memref::AssumeAlignmentOp,
              memref::MemorySpaceCastOp>([](Operation *) { return success(); })
        .Case([&](memref::GlobalOp global) {
          return checkType(op, global.getType());
        })
        .Case([&](scf::ForOp loop) {
          return checkLoop(op, loop.getLowerBound(), loop.getUpperBound(),
                           loop.getStep(), loop.getUnsignedCmp());
        })
        .Case([&](scf::ParallelOp loop) {
          for (auto [lowerBound, upperBound, step] : llvm::zip_equal(
                   loop.getLowerBound(), loop.getUpperBound(), loop.getStep()))
            if (failed(checkLoop(op, lowerBound, upperBound, step,
                                 /*unsignedCmp=*/false)))
              return failure();
          return success();
        })
        .Case([&](func::FuncOp func) {
          // The definition of a declared function uses its own index type.
          if (func.isExternal() &&
              (llvm::any_of(func.getArgumentTypes(), isIndexLike) ||
               llvm::any_of(func.getResultTypes(), isIndexLike)))
            return fail(op, "declared function with an index in its signature");
          return success();
        })
        .Case([&](func::CallOp call) {
          auto callee = gpuModule.lookupSymbol<func::FuncOp>(call.getCallee());
          if ((!callee || callee.isExternal()) && touchesIndex(op))
            return fail(op, "call to an unknown function with an index");
          return success();
        })
        .Default([&](Operation *op) -> LogicalResult {
          if (isa<memref::MemRefDialect>(op->getDialect()))
            return fail(op, "unsupported memref operation");
          if (isa<LoopLikeOpInterface>(op) && !isa<scf::WhileOp>(op) &&
              llvm::any_of(op->getRegions(), [](Region &region) {
                return llvm::any_of(region.getArgumentTypes(), isIndexLike);
              }))
            return fail(op, "unsupported loop over an index");
          if (!touchesIndex(op))
            return success();
          if (isa<arith::ArithDialect>(op->getDialect()))
            return checkArith(op);
          if (isa<scf::SCFDialect, cf::ControlFlowDialect>(op->getDialect()) ||
              isa<func::ReturnOp, gpu::ThreadIdOp, gpu::BlockIdOp,
                  gpu::BlockDimOp, gpu::GridDimOp, gpu::GlobalIdOp,
                  gpu::LaneIdOp, gpu::SubgroupIdOp, gpu::NumSubgroupsOp,
                  gpu::SubgroupSizeOp, gpu::ClusterIdOp, gpu::ClusterDimOp,
                  gpu::ClusterBlockIdOp, gpu::ClusterDimBlocksOp, gpu::ReturnOp,
                  gpu::YieldOp, enzymexla::BarrierOp>(op))
            return success();
          return fail(op, "unsupported operation on index");
        });
  }

  LogicalResult checkOp(Operation *op) {
    if (failed(checkSemantics(op)))
      return failure();
    for (Value result : op->getResults())
      if (failed(checkValue(op, result)))
        return failure();
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (BlockArgument argument : block.getArguments())
          if (failed(checkValue(op, argument)))
            return failure();
    return success();
  }

  DataFlowSolver &solver;
  gpu::GPUModuleOp gpuModule;
  DataLayout dataLayout;
  Operation *blocker = nullptr;
  std::string reason;
};

/// Sets the bitwidth of `index` in the data layout of `gpuModule`, keeping its
/// other entries.
void setIndexBitwidth(gpu::GPUModuleOp gpuModule, unsigned bitwidth) {
  MLIRContext *ctx = gpuModule.getContext();
  SmallVector<DataLayoutEntryInterface> entries;
  if (auto spec = gpuModule->getAttrOfType<DataLayoutSpecInterface>(
          DLTIDialect::kDataLayoutAttrName)) {
    for (DataLayoutEntryInterface entry : spec.getEntries()) {
      auto type = dyn_cast_if_present<Type>(entry.getKey());
      if (!type || !isa<IndexType>(type))
        entries.push_back(entry);
    }
  }
  entries.push_back(DataLayoutEntryAttr::get(
      IndexType::get(ctx),
      IntegerAttr::get(IntegerType::get(ctx, 64), bitwidth)));
  gpuModule->setAttr(DLTIDialect::kDataLayoutAttrName,
                     DataLayoutSpecAttr::get(ctx, entries));
}

struct DemoteGPUIndexBitwidthPass
    : public enzyme::impl::DemoteGPUIndexBitwidthPassBase<
          DemoteGPUIndexBitwidthPass> {
  using Base::Base;

  void runOnOperation() override {
    gpu::GPUModuleOp gpuModule = getOperation();
    if (DataLayout::closest(gpuModule).getTypeSizeInBits(
            IndexType::get(&getContext())) <= kDemotedBitwidth)
      return markAllAnalysesPreserved();

    DataFlowSolver solver;
    dataflow::loadBaselineAnalyses(solver);
    solver.load<dataflow::IntegerRangeAnalysis>();
    if (failed(solver.initializeAndRun(gpuModule)))
      return signalPassFailure();

    DemotionChecker checker(solver, gpuModule);
    if (checker.check()) {
      setIndexBitwidth(gpuModule, kDemotedBitwidth);
      return;
    }
    if (emitRemarks)
      checker.getBlocker()->emitRemark()
          << "GPU module '" << gpuModule.getName()
          << "' keeps its index bitwidth: " << checker.getReason();
    markAllAnalysesPreserved();
  }
};

} // namespace
