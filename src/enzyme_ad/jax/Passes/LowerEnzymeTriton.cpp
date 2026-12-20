//===- LowerEnzymeTriton.cpp - Lower TTIR tapes --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/BuiltinOps.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

#if ENZYME_JAX_ENABLE_TRITON
#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Analysis/DataFlow/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#endif

namespace mlir::enzyme {
#define GEN_PASS_DEF_LOWERENZYMETRITONPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace mlir::enzyme

using namespace mlir;

namespace {
#if ENZYME_JAX_ENABLE_TRITON
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

constexpr int32_t scratchAlignment = 16;

struct Tape {
  memref::AllocOp alloc;
  Type storageType;
  int32_t elements;
  int32_t bytes;
  Operation *firstRead;
};

// Annotated Enzyme accesses can have dynamic sizes after the indices.
Value tapeIndex(Operation *op) {
  return llvm::TypeSwitch<Operation *, Value>(op)
      .Case<memref::StoreOp, memref::LoadOp, enzyme::StoreOp, enzyme::LoadOp>(
          [](auto access) -> Value {
            auto indices = access.getIndices();
            return indices.size() == 1 ? indices.front() : Value();
          })
      .Default(Value());
}

// A tape has one slot per iteration. A slot is a scalar or a TTIR tile,
// stored in logical row-major order regardless of the eventual GPU layout.
FailureOr<Tape> planTape(memref::AllocOp alloc, DataFlowSolver &solver) {
  MemRefType type = alloc.getType();
  if (type.getRank() != 1 || !type.getLayout().isIdentity() ||
      type.getMemorySpace())
    return alloc.emitOpError(
        "expected a one-dimensional contiguous Triton tape");

  int64_t slots = type.getDimSize(0);
  if (ShapedType::isDynamic(slots)) {
    auto *lattice = solver.lookupState<dataflow::IntegerValueRangeLattice>(
        alloc.getDynamicSizes().front());
    if (!lattice || lattice->getValue().isUninitialized() ||
        !lattice->getValue().getValue().smax().isSignedIntN(32) ||
        lattice->getValue().getValue().smax() == INT32_MAX)
      return alloc.emitOpError(
          "cannot prove a constant upper bound for Triton tape length");
    slots = lattice->getValue().getValue().smax().getSExtValue();
  }
  if (slots < 0)
    return alloc.emitOpError("negative Triton tape length");

  Type entry = type.getElementType();
  int64_t elements = 1;
  if (auto tensor = dyn_cast<RankedTensorType>(entry)) {
    if (!tensor.hasStaticShape() || tensor.getEncoding() ||
        tensor.getRank() == 0)
      return alloc.emitOpError("expected a statically shaped TTIR tile");
    for (int64_t dim : tensor.getShape()) {
      if (!llvm::isPowerOf2_64(dim) || dim > INT32_MAX / elements)
        return alloc.emitOpError("invalid Triton tape tile shape");
      elements *= dim;
    }
  }

  // Store predicates as bytes and global addresses as 64-bit integers.
  Type storage = entry;
  if (auto tile = dyn_cast<RankedTensorType>(entry))
    storage = tile.getElementType();
  if (isa<tt::PointerType>(storage))
    storage = IntegerType::get(alloc.getContext(), 64);
  else if (storage.isInteger(1))
    storage = IntegerType::get(alloc.getContext(), 8);
  if (!storage.isIntOrFloat() ||
      !llvm::is_contained({8u, 16u, 32u, 64u}, storage.getIntOrFloatBitWidth()))
    return alloc.emitOpError("unsupported Triton tape element type ") << entry;

  int64_t stride = elements * (storage.getIntOrFloatBitWidth() / 8);
  // Triton's scratch offsets are signed i32. A zero-byte allocation gets
  // no offset, so give an empty tape a nonzero reservation.
  if (slots > INT32_MAX / stride)
    return alloc.emitOpError("Triton tape exceeds the scratch offset range");
  int64_t bytes = std::max<int64_t>(1, slots * stride);

  Operation *lastWrite = nullptr, *firstRead = nullptr;
  for (Operation *user : alloc->getUsers()) {
    if (isa<memref::DeallocOp>(user))
      continue;
    Operation *phase = alloc->getBlock()->findAncestorOpInBlock(*user);
    if (!phase)
      return user->emitOpError("Triton tape escapes its defining block");
    if (isa<memref::StoreOp, enzyme::StoreOp>(user) &&
        user->getOperand(1) == alloc.getResult()) {
      if (!lastWrite || lastWrite->isBeforeInBlock(phase))
        lastWrite = phase;
    } else if (isa<memref::LoadOp, enzyme::LoadOp>(user)) {
      if (!firstRead || phase->isBeforeInBlock(firstRead))
        firstRead = phase;
    } else {
      return user->emitOpError("unsupported use of a Triton tape");
    }
    if (!tapeIndex(user))
      return user->emitOpError("expected exactly one Triton tape index");
  }
  if (lastWrite && firstRead && !lastWrite->isBeforeInBlock(firstRead))
    return alloc.emitOpError(
        "expected separate forward and reverse tape accesses");
  // The seed read often already provides the required synchronization.
  if (lastWrite && firstRead)
    for (auto *op = lastWrite->getNextNode(); op != firstRead;
         op = op->getNextNode())
      if (isa<gpu::BarrierOp>(op)) {
        firstRead = nullptr;
        break;
      }
  return Tape{alloc, storage, static_cast<int32_t>(elements),
              static_cast<int32_t>(bytes), firstRead};
}

Value address(OpBuilder &b, Location loc, const Tape &tape, Value base,
              Value index, Type entry) {
  // Both index casts preserve the low 32 bits of an i32 or i64 counter.
  // Use those directly so TTIR needs no intermediate index values.
  Value slot;
  if (auto *cast = index.getDefiningOp();
      isa_and_nonnull<arith::IndexCastOp, arith::IndexCastUIOp>(cast)) {
    Value counter = cast->getOperand(0);
    if (counter.getType().isInteger(32))
      slot = counter;
    else if (counter.getType().isInteger(64))
      slot = arith::TruncIOp::create(b, loc, b.getI32Type(), counter);
  }
  if (!slot)
    slot = b.createOrFold<arith::IndexCastOp>(loc, b.getI32Type(), index);
  if (tape.elements != 1) {
    Value stride = arith::ConstantIntOp::create(b, loc, tape.elements, 32);
    slot = arith::MulIOp::create(b, loc, slot, stride);
  }
  Value ptr = tt::AddPtrOp::create(b, loc, base.getType(), base, slot);
  auto tile = dyn_cast<RankedTensorType>(entry);
  if (!tile)
    return ptr;

  auto offsetsType = RankedTensorType::get({tape.elements}, b.getI32Type());
  Value offsets =
      tt::MakeRangeOp::create(b, loc, offsetsType, 0, tape.elements);
  if (tile.getRank() > 1)
    offsets = tt::ReshapeOp::create(b, loc, tile.clone(b.getI32Type()), offsets,
                                    false);
  Type ptrsType = tile.clone(ptr.getType());
  Value ptrs = tt::SplatOp::create(b, loc, ptrsType, ptr);
  return tt::AddPtrOp::create(b, loc, ptrsType, ptrs, offsets);
}

void lowerTape(IRRewriter &b, Tape tape) {
  auto alloc = tape.alloc;
  b.setInsertionPoint(alloc);
  Type entry = alloc.getType().getElementType();
  Type scalar = getElementTypeOrSelf(entry);
  Type storage = tape.storageType;
  if (auto tensor = dyn_cast<RankedTensorType>(entry))
    storage = tensor.clone(storage);
  Value base = ttg::GlobalScratchAllocOp::create(
      b, alloc.getLoc(), tt::PointerType::get(tape.storageType), tape.bytes,
      scratchAlignment, UnitAttr());

  // A different warp may consume the saved value. Synchronize once at the
  // transition to the reverse loop, even when several tapes share the loop.
  if (tape.firstRead &&
      !isa_and_nonnull<gpu::BarrierOp>(tape.firstRead->getPrevNode())) {
    b.setInsertionPoint(tape.firstRead);
    gpu::BarrierOp::create(b, tape.firstRead->getLoc());
  }
  for (Operation *op : llvm::make_early_inc_range(alloc->getUsers())) {
    if (isa<memref::DeallocOp>(op)) {
      b.eraseOp(op);
      continue;
    }
    b.setInsertionPoint(op);
    Location loc = op->getLoc();
    Value ptr = address(b, loc, tape, base, tapeIndex(op), entry);
    if (isa<memref::StoreOp, enzyme::StoreOp>(op)) {
      Value v = op->getOperand(0);
      if (isa<tt::PointerType>(scalar))
        v = tt::PtrToIntOp::create(b, loc, storage, v);
      else if (scalar.isInteger(1))
        v = arith::ExtUIOp::create(b, loc, storage, v);
      tt::StoreOp::create(b, loc, ptr, v);
      b.eraseOp(op);
    } else {
      Value v = tt::LoadOp::create(b, loc, ptr);
      if (isa<tt::PointerType>(scalar))
        v = tt::IntToPtrOp::create(b, loc, entry, v);
      else if (scalar.isInteger(1))
        v = arith::TruncIOp::create(b, loc, entry, v);
      b.replaceOp(op, v);
    }
  }
  b.eraseOp(alloc);
}
#endif

struct LowerEnzymeTritonPass final
    : enzyme::impl::LowerEnzymeTritonPassBase<LowerEnzymeTritonPass> {
#if ENZYME_JAX_ENABLE_TRITON
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, gpu::GPUDialect, tt::TritonDialect,
                    ttg::TritonGPUDialect>();
  }
#endif

  void runOnOperation() override {
#if ENZYME_JAX_ENABLE_TRITON
    SmallVector<Tape> tapes;
    // Resolve all bounds before changing IR or invalidating dataflow facts.
    auto result = getOperation().walk([&](tt::FuncOp fn) -> WalkResult {
      SmallVector<memref::AllocOp> allocs;
      fn.walk([&](memref::AllocOp alloc) { allocs.push_back(alloc); });
      if (allocs.empty())
        return WalkResult::advance();
      DataFlowSolver solver;
      if (llvm::any_of(allocs, [](memref::AllocOp op) {
            return !op.getType().hasStaticShape();
          })) {
        dataflow::loadBaselineAnalyses(solver);
        solver.load<dataflow::IntegerRangeAnalysis>();
        if (failed(solver.initializeAndRun(fn)))
          return WalkResult::interrupt();
      }
      int64_t total = 0;
      for (auto alloc : allocs) {
        auto tape = planTape(alloc, solver);
        if (failed(tape))
          return WalkResult::interrupt();
        total += llvm::alignTo(tape->bytes, scratchAlignment);
        if (total > INT32_MAX) {
          alloc.emitOpError(
              "combined Triton tapes exceed the scratch offset range");
          return WalkResult::interrupt();
        }
        tapes.push_back(*tape);
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return signalPassFailure();
    IRRewriter rewriter(&getContext());
    for (Tape tape : tapes)
      lowerTape(rewriter, tape);
#else
    getOperation().emitError("Triton is disabled in this build");
    signalPassFailure();
#endif
  }
};
} // namespace
