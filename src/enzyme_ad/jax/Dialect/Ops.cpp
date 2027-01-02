//===- EnzymeXLAOps.cpp - EnzymeXLA dialect ops -----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Dialect/Ops.h"
#include "Dialect.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Interfaces/Utils.h"
#include "Ops.h"
#include "src/enzyme_ad/jax/Dialect/Canonicalizers.h"
#include "src/enzyme_ad/jax/Dialect/Utils.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/MemorySlotInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/CommandLine.h"

#include "mlir/Analysis/DataLayoutAnalysis.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/IntegerSet.h"

#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"

#include "llvm/ADT/TypeSwitch.h"

#include <limits>
#include <numeric>

#define DEBUG_TYPE "enzymexla"

using namespace mlir;
using namespace mlir::enzyme;
using namespace enzymexla;
using namespace mlir::arith;

using namespace mlir::LLVM;
using namespace mlir::stablehlo;

static std::optional<int64_t> getConstant(Operation *op) {
  if (auto cst = dyn_cast_or_null<arith::ConstantIntOp>(op)) {
    return cst.value();
  } else if (auto cst = dyn_cast_or_null<arith::ConstantIndexOp>(op)) {
    return cst.value();
  } else if (auto cst = dyn_cast_or_null<LLVM::ConstantOp>(op)) {
    if (auto intAttr = dyn_cast<IntegerAttr>(cst.getValue()))
      return intAttr.getValue().getSExtValue();
  }
  return {};
}

static std::optional<int64_t> getConstant(Value v) {
  Operation *op = v.getDefiningOp();
  if (op)
    return getConstant(op);
  return {};
}

LogicalResult
GPUOccupancyOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  // TODO: Verify that the result type is same as the type of the referenced
  // func.func op.
  auto global = symbolTable.lookupNearestSymbolFrom<FunctionOpInterface>(
      *this, getFnAttr());
  if (!global)
    return emitOpError("'")
           << getFn() << "' does not reference a valid global funcOp";

  return success();
}

LogicalResult
GPUKernelAddressOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  // TODO: Verify that the result type is same as the type of the referenced
  // func.func op.
  auto global = symbolTable.lookupNearestSymbolFrom<FunctionOpInterface>(
      *this, getFnAttr());
  if (!global)
    return emitOpError("'")
           << getFn() << "' does not reference a valid global funcOp";

  return success();
}

LogicalResult
KernelCallOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  // TODO: Verify that the result type is same as the type of the referenced
  // func.func op.
  auto global = symbolTable.lookupNearestSymbolFrom<FunctionOpInterface>(
      *this, getFnAttr());
  if (!global)
    return emitOpError("'")
           << getFn() << "' does not reference a valid global funcOp";

  return success();
}

void KernelCallOp::setCalleeFromCallable(CallInterfaceCallable callee) {
  setFnAttr(cast<SymbolRefAttr>(callee));
}

CallInterfaceCallable KernelCallOp::getCallableForCallee() {
  auto attr = getFnAttr();
  return SymbolRefAttr::get(getContext(), attr.getRootReference(),
                            attr.getNestedReferences());
}

Operation::operand_range KernelCallOp::getArgOperands() { return getInputs(); }

MutableOperandRange KernelCallOp::getArgOperandsMutable() {
  return getInputsMutable();
}

void KernelCallOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  ModuleOp moduleOp = (*this)->getParentOfType<ModuleOp>();
  assert(moduleOp && "KernelCallOp must be inside a ModuleOp");

  auto callee = moduleOp.lookupSymbol<FunctionOpInterface>(getFnAttr());
  assert(callee && "KernelCallOp must have a valid function");

  auto effectsAttr =
      callee->getAttrOfType<ArrayAttr>("enzymexla.memory_effects");
  if (!effectsAttr) {
    addAllMemoryEffects(effects);
    return;
  }

  addMemoryEffectsFromAttr(effects, effectsAttr);
}

LogicalResult JITCallOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  // TODO: Verify that the result type is same as the type of the referenced
  // func.func op.
  auto global = symbolTable.lookupNearestSymbolFrom<FunctionOpInterface>(
      *this, getFnAttr());
  if (!global)
    return emitOpError("'")
           << getFn() << "' does not reference a valid global funcOp";

  return success();
}

void JITCallOp::setCalleeFromCallable(CallInterfaceCallable callee) {
  setFnAttr(cast<SymbolRefAttr>(callee));
}

CallInterfaceCallable JITCallOp::getCallableForCallee() {
  auto attr = getFnAttr();
  return SymbolRefAttr::get(getContext(), attr.getRootReference(),
                            attr.getNestedReferences());
}

MutableOperandRange JITCallOp::getArgOperandsMutable() {
  return getInputsMutable();
}

Operation::operand_range JITCallOp::getArgOperands() { return getInputs(); }

void JITCallOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  ModuleOp moduleOp = (*this)->getParentOfType<ModuleOp>();
  assert(moduleOp && "JITCallOp must be inside a ModuleOp");

  auto callee = moduleOp.lookupSymbol<FunctionOpInterface>(getFnAttr());
  assert(callee && "JITCallOp must have a valid function");

  auto effectsAttr =
      callee->getAttrOfType<ArrayAttr>("enzymexla.memory_effects");
  if (!effectsAttr) {
    addAllMemoryEffects(effects);
    return;
  }

  addMemoryEffectsFromAttr(effects, effectsAttr);
}

LogicalResult KernelCallOp::verify() {
  return verifyResultsAliasOperands(getOperation(), getOutputOperandAliases(),
                                    getInputs().size());
}

LogicalResult JITCallOp::verify() {
  return verifyResultsAliasOperands(getOperation(), getOutputOperandAliases(),
                                    getInputs().size());
}

template <>
enzymexla::KernelCallOp ReadOnlyArg<enzymexla::KernelCallOp>::create(
    PatternRewriter &rewriter, enzymexla::KernelCallOp launchOp,
    ArrayRef<Type> resTys, ArrayAttr outputAliases) const {
  return enzymexla::KernelCallOp::create(
      rewriter, launchOp.getLoc(), resTys, launchOp.getFn(),
      launchOp.getGridx(), launchOp.getGridy(), launchOp.getGridz(),
      launchOp.getBlockx(), launchOp.getBlocky(), launchOp.getBlockz(),
      launchOp.getShmem(), launchOp.getClusterx(), launchOp.getClustery(),
      launchOp.getClusterz(), launchOp.getInputs(),
      launchOp.getBackendConfigAttr(), launchOp.getOperandLayoutsAttr(),
      launchOp.getArgAttrsAttr(), launchOp.getResAttrsAttr(), outputAliases,
      launchOp.getXlaSideEffectFreeAttr());
}

template <>
enzymexla::JITCallOp ReadOnlyArg<enzymexla::JITCallOp>::create(
    PatternRewriter &rewriter, enzymexla::JITCallOp launchOp,
    ArrayRef<Type> resTys, ArrayAttr outputAliases) const {
  auto newOp = enzymexla::JITCallOp::create(
      rewriter, launchOp.getLoc(), resTys, launchOp.getFn(),
      launchOp.getInputs(), launchOp.getBackendConfigAttr(),
      launchOp.getOperandLayoutsAttr(), launchOp.getArgAttrsAttr(),
      launchOp.getResAttrsAttr(), outputAliases,
      launchOp.getXlaSideEffectFreeAttr());
  newOp->setDiscardableAttrs(launchOp->getDiscardableAttrDictionary());
  return newOp;
}

template <>
void ReadNoneArg<KernelCallOp>::updateOperandSegmentSizes(
    KernelCallOp call, int32_t numLiveOperands,
    PatternRewriter &rewriter) const {
  call->setAttr("operandSegmentSizes",
                rewriter.getDenseI32ArrayAttr(
                    {1, 1, 1, 1, 1, 1, 1, call.getClusterx() ? 1 : 0,
                     call.getClustery() ? 1 : 0, call.getClusterz() ? 1 : 0,
                     numLiveOperands}));
}

template <>
void ReadNoneArg<JITCallOp>::updateOperandSegmentSizes(
    JITCallOp call, int32_t numLiveOperands, PatternRewriter &rewriter) const {}

void KernelCallOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                               MLIRContext *context) {
  results.insert<ReadOnlyArg<KernelCallOp>, ReadNoneArg<KernelCallOp>>(context);
}

void JITCallOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  results.insert<ReadOnlyArg<JITCallOp>, ReadNoneArg<JITCallOp>>(context);
}

/// Simplify pointer2memref(memref2pointer(x)) to a view of x
class Memref2Pointer2MemrefCast final
    : public OpRewritePattern<Pointer2MemrefOp> {
public:
  using OpRewritePattern<Pointer2MemrefOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(Pointer2MemrefOp op,
                                PatternRewriter &rewriter) const override {
    auto src = op.getSource().getDefiningOp<Memref2PointerOp>();
    if (!src)
      return failure();
    auto smt = cast<MemRefType>(src.getSource().getType());
    auto omt = cast<MemRefType>(op.getType());
    if (smt.getElementType() != omt.getElementType())
      return failure();
    // A strided source is not the flat view the pointer handed out, and a
    // rank change is what delinearization rebuilds into typed accesses.
    if (!smt.getLayout().isIdentity() || !omt.getLayout().isIdentity() ||
        smt.getRank() != omt.getRank())
      return failure();

    // The memory space changes on the source's own shape, so the shape cast
    // lands last, closest to the accesses, where it folds into them.
    auto inDstSpace =
        MemRefType::get(smt.getShape(), smt.getElementType(),
                        MemRefLayoutAttrInterface{}, omt.getMemorySpace());
    if (inDstSpace != omt &&
        !memref::CastOp::areCastCompatible(inDstSpace, omt))
      return failure();
    Value v = src.getSource();
    if (smt.getMemorySpace() != omt.getMemorySpace())
      v = memref::MemorySpaceCastOp::create(rewriter, op.getLoc(), inDstSpace,
                                            v)
              .getResult();
    if (inDstSpace != omt)
      v = memref::CastOp::create(rewriter, op.getLoc(), omt, v).getResult();
    rewriter.replaceOp(op, v);
    return success();
  }
};

#if 0
/// Simplify pointer2memref(memref2pointer(x)) to cast(x)
class Memref2PointerIndex final : public OpRewritePattern<Memref2PointerOp> {
public:
  using OpRewritePattern<Memref2PointerOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(Memref2PointerOp op,
                                PatternRewriter &rewriter) const override {
    auto src = op.getSource().getDefiningOp<SubIndexOp>();
    if (!src)
      return failure();

    if (cast<MemRefType>(src.getSource().getType()).getShape().size() != 1)
      return failure();

    Value idx[] = {src.getIndex()};
    auto PET = cast<LLVM::LLVMPointerType>(op.getType()).getElementType();
    auto MET = cast<MemRefType>(src.getSource().getType()).getElementType();
    if (PET != MET) {
      Value ps;
      if (PET)
        // non-opaque pointer
        ps = enzymexla::TypeSizeOp::create(rewriter, 
            op.getLoc(), rewriter.getIndexType(), mlir::TypeAttr::get(PET));
      else
        // opaque pointer
        ps = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 1);
      auto ms = enzymexla::TypeSizeOp::create(rewriter, 
          op.getLoc(), rewriter.getIndexType(), mlir::TypeAttr::get(MET));
      idx[0] = MulIOp::create(rewriter, op.getLoc(), idx[0], ms);
      idx[0] = DivUIOp::create(rewriter, op.getLoc(), idx[0], ps);
    }
    idx[0] = arith::IndexCastOp::create(rewriter, op.getLoc(),
                                                 rewriter.getI64Type(), idx[0]);
    if (PET)
      // non-opaque pointer
      rewriter.replaceOpWithNewOp<LLVM::GEPOp>(
          op, op.getType(),
          Memref2PointerOp::create(rewriter, op.getLoc(), op.getType(),
                                            src.getSource()),
          idx);
    else
      // opaque pointer
      rewriter.replaceOpWithNewOp<LLVM::GEPOp>(
          op, op.getType(), rewriter.getI8Type(),
          Memref2PointerOp::create(rewriter, op.getLoc(), op.getType(),
                                            src.getSource()),
          idx);
    return success();
  }
};
#endif

/// Simplify memref2pointer(pointer2memref(x)) to cast(x)
class Memref2PointerBitCast final : public OpRewritePattern<LLVM::BitcastOp> {
public:
  using OpRewritePattern<LLVM::BitcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(LLVM::BitcastOp op,
                                PatternRewriter &rewriter) const override {
    auto src = op.getOperand().getDefiningOp<Memref2PointerOp>();
    if (!src)
      return failure();

    rewriter.replaceOpWithNewOp<Memref2PointerOp>(op, op.getType(),
                                                  src.getOperand());
    return success();
  }
};

/// Simplify pointer2memref(memref2pointer(x)) to cast(x)
template <typename T>
class CopySimplification final : public OpRewritePattern<T> {
public:
  using OpRewritePattern<T>::OpRewritePattern;

  LogicalResult matchAndRewrite(T op,
                                PatternRewriter &rewriter) const override {

    Value dstv = op.getDst();
    auto dst = dstv.getDefiningOp<enzymexla::Memref2PointerOp>();
    if (!dst)
      return failure();

    auto dstTy = cast<MemRefType>(dst.getSource().getType());

    Value srcv = op.getSrc();
    auto src = srcv.getDefiningOp<enzymexla::Memref2PointerOp>();
    if (!src)
      return failure();
    auto srcTy = cast<MemRefType>(src.getSource().getType());
    if (srcTy.getShape().size() != dstTy.getShape().size())
      return failure();

    if (dstTy.getElementType() != srcTy.getElementType())
      return failure();
    Type elTy = dstTy.getElementType();

    size_t width = 1;
    if (auto IT = dyn_cast<IntegerType>(elTy))
      width = IT.getWidth() / 8;
    else if (auto FT = dyn_cast<FloatType>(elTy))
      width = FT.getWidth() / 8;
    else {
      // TODO extend to llvm compatible type
      return failure();
    }
    bool first = true;
    SmallVector<size_t> bounds;
    for (auto pair : llvm::zip(dstTy.getShape(), srcTy.getShape())) {
      if (first) {
        first = false;
        continue;
      }
      if (std::get<0>(pair) != std::get<1>(pair))
        return failure();
      bounds.push_back(std::get<0>(pair));
      width *= std::get<0>(pair);
    }

    SmallVector<Value> todo = {op.getLen()};
    size_t factor = 1;
    while (factor % width != 0 && todo.size()) {
      Value len = todo.back();
      todo.pop_back();
      IntegerAttr constValue;
      if (auto ext = len.getDefiningOp<arith::ExtUIOp>())
        todo.push_back(ext.getIn());
      else if (auto ext = len.getDefiningOp<arith::ExtSIOp>())
        todo.push_back(ext.getIn());
      else if (auto ext = len.getDefiningOp<arith::TruncIOp>()) {
        if (APInt(64, width).isPowerOf2() &&
            ext.getType().getIntOrFloatBitWidth() >
                APInt(64, width).nearestLogBase2())
          todo.push_back(ext.getIn());
      } else if (auto ext = len.getDefiningOp<arith::IndexCastOp>())
        todo.push_back(ext.getIn());
      else if (auto mul = len.getDefiningOp<arith::MulIOp>()) {
        todo.push_back(mul.getLhs());
        todo.push_back(mul.getRhs());
      } else if (matchPattern(len, m_Constant(&constValue))) {
        factor *= constValue.getValue().getLimitedValue();
      } else
        continue;
    }

    if (factor % width != 0)
      return failure();

    Value c0 = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 1);
    SmallVector<Value> idxs;
    Value lenIdx = arith::IndexCastOp::create(
        rewriter, op.getLoc(), rewriter.getIndexType(), op.getLen());
    Value widthCst =
        arith::ConstantIndexOp::create(rewriter, op.getLoc(), width);
    auto forOp = scf::ForOp::create(
        rewriter, op.getLoc(), c0,
        arith::DivUIOp::create(rewriter, op.getLoc(), lenIdx, widthCst), c1);

    rewriter.setInsertionPointToStart(&forOp.getRegion().getBlocks().front());
    idxs.push_back(forOp.getInductionVar());

    for (auto bound : bounds) {
      auto forOp = scf::ForOp::create(
          rewriter, op.getLoc(), c0,
          ConstantIndexOp::create(rewriter, op.getLoc(), bound), c1);
      rewriter.setInsertionPointToStart(&forOp.getRegion().getBlocks().front());
      idxs.push_back(forOp.getInductionVar());
    }

    memref::StoreOp::create(
        rewriter, op.getLoc(),
        memref::LoadOp::create(rewriter, op.getLoc(), src.getSource(), idxs),
        dst.getSource(), idxs);

    rewriter.eraseOp(op);
    return success();
  }
};

template <typename T>
class SetSimplification final : public OpRewritePattern<T> {
public:
  using OpRewritePattern<T>::OpRewritePattern;

  LogicalResult matchAndRewrite(T op,
                                PatternRewriter &rewriter) const override {

    Value dstv = op.getDst();
    auto dst = dstv.getDefiningOp<enzymexla::Memref2PointerOp>();
    if (!dst)
      return failure();

    auto dstTy = cast<MemRefType>(dst.getSource().getType());
    Type elTy = dstTy.getElementType();

    if (!isa<IntegerType, FloatType>(elTy))
      return failure();

    size_t width = 1;
    if (auto IT = dyn_cast<IntegerType>(elTy))
      width = IT.getWidth() / 8;
    else if (auto FT = dyn_cast<FloatType>(elTy))
      width = FT.getWidth() / 8;
    else {
      // TODO extend to llvm compatible type
      return failure();
    }
    bool first = true;
    SmallVector<size_t> bounds;
    for (auto pair : dstTy.getShape()) {
      if (first) {
        first = false;
        continue;
      }
      bounds.push_back(pair);
      width *= pair;
    }

    SmallVector<Value> todo = {op.getLen()};
    size_t factor = 1;
    while (factor % width != 0 && todo.size()) {
      Value len = todo.back();
      todo.pop_back();
      IntegerAttr constValue;
      if (auto ext = len.getDefiningOp<arith::ExtUIOp>())
        todo.push_back(ext.getIn());
      else if (auto ext = len.getDefiningOp<arith::ExtSIOp>())
        todo.push_back(ext.getIn());
      else if (auto ext = len.getDefiningOp<arith::TruncIOp>()) {
        if (APInt(64, width).isPowerOf2() &&
            ext.getType().getIntOrFloatBitWidth() >
                APInt(64, width).nearestLogBase2())
          todo.push_back(ext.getIn());
      } else if (auto ext = len.getDefiningOp<arith::IndexCastOp>())
        todo.push_back(ext.getIn());
      else if (auto mul = len.getDefiningOp<arith::MulIOp>()) {
        todo.push_back(mul.getLhs());
        todo.push_back(mul.getRhs());
      } else if (matchPattern(len, m_Constant(&constValue))) {
        factor *= constValue.getValue().getLimitedValue();
      } else
        continue;
    }

    if (factor % width != 0)
      return failure();

    Value c0 = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 1);
    SmallVector<Value> idxs;
    Value val = cast<mlir::enzyme::AutoDiffTypeInterface>(elTy).createNullValue(
        rewriter, op.getLoc());

    Value lenIdx = arith::IndexCastOp::create(
        rewriter, op.getLoc(), rewriter.getIndexType(), op.getLen());
    Value widthCst =
        arith::ConstantIndexOp::create(rewriter, op.getLoc(), width);
    auto forOp = scf::ForOp::create(
        rewriter, op.getLoc(), c0,
        arith::DivUIOp::create(rewriter, op.getLoc(), lenIdx, widthCst), c1);

    rewriter.setInsertionPointToStart(&forOp.getRegion().getBlocks().front());
    idxs.push_back(forOp.getInductionVar());

    for (auto bound : bounds) {
      auto forOp = scf::ForOp::create(
          rewriter, op.getLoc(), c0,
          ConstantIndexOp::create(rewriter, op.getLoc(), bound), c1);
      rewriter.setInsertionPointToStart(&forOp.getRegion().getBlocks().front());
      idxs.push_back(forOp.getInductionVar());
    }

    memref::StoreOp::create(rewriter, op.getLoc(), val, dst.getSource(), idxs);

    rewriter.eraseOp(op);
    return success();
  }
};

void Memref2PointerOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                   MLIRContext *context) {
  results.insert<
      // Memref2Pointer2MemrefCast, Memref2PointerIndex,
      // Memref2PointerBitCast,
      Memref2Pointer2MemrefCast, Memref2PointerBitCast,

      SetSimplification<LLVM::MemsetOp>, CopySimplification<LLVM::MemcpyOp>,
      CopySimplification<LLVM::MemmoveOp>>(context);
}

OpFoldResult Memref2PointerOp::fold(FoldAdaptor adaptor) {
#if 0
  if (auto subindex = getSource().getDefiningOp<SubIndexOp>()) {
    if (auto cop = subindex.getIndex().getDefiningOp<ConstantIndexOp>()) {
      if (cop.getValue() == 0) {
        getSourceMutable().assign(subindex.getSource());
        return getResult();
      }
    }
  }
#endif
  /// Simplify memref2pointer(cast(x)) to memref2pointer(x)
  if (auto mc = getSource().getDefiningOp<memref::CastOp>()) {
    getSourceMutable().assign(mc.getSource());
    return getResult();
  }
  if (auto mc = getSource().getDefiningOp<enzymexla::Pointer2MemrefOp>()) {
    if (mc.getSource().getType() == getType()) {
      return mc.getSource();
    }
  }
  return nullptr;
}

/// Simplify cast(pointer2memref(x)) to pointer2memref(x)
class Pointer2MemrefCast final : public OpRewritePattern<memref::CastOp> {
public:
  using OpRewritePattern<memref::CastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CastOp op,
                                PatternRewriter &rewriter) const override {
    auto src = op.getSource().getDefiningOp<Pointer2MemrefOp>();
    if (!src)
      return failure();

    rewriter.replaceOpWithNewOp<enzymexla::Pointer2MemrefOp>(op, op.getType(),
                                                             src.getSource());
    return success();
  }
};

/// Simplify memref2pointer(pointer2memref(x)) to cast(x)
class Pointer2Memref2PointerCast final
    : public OpRewritePattern<Memref2PointerOp> {
public:
  using OpRewritePattern<Memref2PointerOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(Memref2PointerOp op,
                                PatternRewriter &rewriter) const override {
    auto src = op.getSource().getDefiningOp<Pointer2MemrefOp>();
    if (!src)
      return failure();

    rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, op.getType(),
                                                 src.getSource());
    return success();
  }
};

/// Simplify load(pointer2memref(gep(...(x)))) to load(x, idx)
template <typename T>
class LoadStorePointer2MemrefGEP final : public OpRewritePattern<T> {
public:
  using OpRewritePattern<T>::OpRewritePattern;

  SmallVector<Value> newIndex(T op, Value toAdd,
                              PatternRewriter &rewriter) const;

  void createNewOp(T op, Value baseMemref, SmallVector<Value> vals,
                   PatternRewriter &rewriter) const;

  Value getMemref(T op) const;

  LogicalResult matchAndRewrite(T op,
                                PatternRewriter &rewriter) const override {
    // The accessed memref is the one this op names, whether or not the op
    // itself spells out a type accessor for it.
    auto accessedType = cast<MemRefType>(getMemref(op).getType());

    // FIXME: Only handle memref.load with single index for now
    if (accessedType.getRank() != 1)
      return failure();

    // Match pointer2memref -> load pattern
    auto src =
        getMemref(op).template getDefiningOp<enzymexla::Pointer2MemrefOp>();
    if (!src)
      return failure();

    // Get the element type and size of the final memref
    Type elementType = accessedType.getElementType();
    if (!elementType.isIntOrFloat() &&
        !isa<DataLayoutTypeInterface>(elementType))
      return failure();
    DataLayout dl = DataLayout::closest(op);
    unsigned elementSize = dl.getTypeSize(elementType);
    if (elementSize == 0)
      return failure();

    // Collect all GEPs in the chain
    SmallVector<std::pair<LLVM::GEPOp, unsigned>> gepOps;
    Value ptr = src.getSource();

    while (auto gep = ptr.getDefiningOp<LLVM::GEPOp>()) {
      // FIXME: Only handle GEPs with single index for now
      if (gep.getIndices().size() != 1)
        return failure();

      // Get element type size in bytes
      unsigned gepElemSize = 1;
      auto elemTy = gep.getElemType();
      if (elemTy.isIntOrFloat()) {
        gepElemSize = elemTy.getIntOrFloatBitWidth() / 8;
      } else if (auto arrayTy = dyn_cast<LLVM::LLVMArrayType>(elemTy)) {
        auto baseTy = arrayTy.getElementType();
        if (baseTy.isIntOrFloat()) {
          gepElemSize =
              (baseTy.getIntOrFloatBitWidth() / 8) * arrayTy.getNumElements();
        } else {
          // Nested arrays not supported yet, or other types
          break;
        }
      } else {
        // Unknown type to get size from, bail early.
        break;
      }

      gepOps.emplace_back(gep, gepElemSize);
      ptr = gep.getBase();
    }

    if (gepOps.empty())
      return failure();

    Location loc = op.getLoc();
    auto baseMemref = Pointer2MemrefOp::create(
        rewriter, loc, cast<MemRefType>(src.getType()), ptr);

    // Start with the original load offset
    Value finalIndex = nullptr;
    // Process GEPs in reverse order
    for (auto [gep, gepElemSize] : llvm::reverse(gepOps)) {
      PointerUnion<IntegerAttr, Value> rawIdx = gep.getIndices()[0];
      Value idx = dyn_cast_if_present<Value>(rawIdx);
      if (!idx)
        idx = arith::ConstantIndexOp::create(
            rewriter, loc, cast<IntegerAttr>(rawIdx).getValue().getSExtValue());
      // TODO: verify the total byte offset will be element-aligned for dynamic
      // indices by inserting runtime check
      if (auto constIdx = idx.getDefiningOp<arith::ConstantIndexOp>()) {
        // For constant indices, static check and reject unaligned access
        if ((constIdx.value() * gepElemSize) % elementSize != 0) {
          return failure();
        }
      }

      // Convert index to the right type if needed
      if (!idx.getType().isIndex()) {
        idx = arith::IndexCastOp::create(rewriter, loc, rewriter.getIndexType(),
                                         idx);
      }

      // Calculate byte offset: idx * gepElemSize / elementSize
      unsigned gcd = std::gcd(gepElemSize, elementSize);
      unsigned scaledGep = gepElemSize / gcd;
      unsigned scaledElement = elementSize / gcd;

      // Multiply first if needed
      Value scaledIdx =
          (scaledGep != 1)
              ? arith::MulIOp::create(
                    rewriter, loc, idx,
                    arith::ConstantIndexOp::create(rewriter, loc, scaledGep))
              : idx;

      // Then divide if needed
      Value elemOffset =
          (scaledElement != 1)
              ? arith::DivSIOp::create(rewriter, loc, scaledIdx,
                                       arith::ConstantIndexOp::create(
                                           rewriter, loc, scaledElement))
              : scaledIdx;

      // Add to total offset
      if (finalIndex)
        finalIndex =
            arith::AddIOp::create(rewriter, loc, finalIndex, elemOffset);
      else
        finalIndex = elemOffset;
    }

    // Replace the load with a direct load from the base memref
    createNewOp(op, baseMemref, newIndex(op, finalIndex, rewriter), rewriter);
    return success();
  }
};

template <>
Value LoadStorePointer2MemrefGEP<memref::LoadOp>::getMemref(
    memref::LoadOp op) const {
  return op.getMemref();
}

template <>
Value LoadStorePointer2MemrefGEP<memref::StoreOp>::getMemref(
    memref::StoreOp op) const {
  return op.getMemref();
}

template <>
Value LoadStorePointer2MemrefGEP<affine::AffineLoadOp>::getMemref(
    affine::AffineLoadOp op) const {
  return op.getMemref();
}

template <>
Value LoadStorePointer2MemrefGEP<affine::AffineStoreOp>::getMemref(
    affine::AffineStoreOp op) const {
  return op.getMemref();
}

template <>
SmallVector<Value> LoadStorePointer2MemrefGEP<memref::LoadOp>::newIndex(
    memref::LoadOp op, Value finalIndex, PatternRewriter &rewriter) const {
  auto operands = llvm::to_vector(op.getIndices());
  operands[0] =
      arith::AddIOp::create(rewriter, op.getLoc(), operands[0], finalIndex);
  return operands;
}

template <>
SmallVector<Value> LoadStorePointer2MemrefGEP<affine::AffineLoadOp>::newIndex(
    affine::AffineLoadOp op, Value finalIndex,
    PatternRewriter &rewriter) const {
  auto apply = affine::AffineApplyOp::create(
      rewriter, op.getLoc(), op.getAffineMap(), op.getMapOperands());

  SmallVector<Value> operands;
  for (auto op : apply->getResults())
    operands.push_back(op);
  operands[0] =
      arith::AddIOp::create(rewriter, op.getLoc(), operands[0], finalIndex);
  return operands;
}

template <>
SmallVector<Value> LoadStorePointer2MemrefGEP<memref::StoreOp>::newIndex(
    memref::StoreOp op, Value finalIndex, PatternRewriter &rewriter) const {
  auto operands = llvm::to_vector(op.getIndices());
  operands[0] =
      arith::AddIOp::create(rewriter, op.getLoc(), operands[0], finalIndex);
  return operands;
}

template <>
SmallVector<Value> LoadStorePointer2MemrefGEP<affine::AffineStoreOp>::newIndex(
    affine::AffineStoreOp op, Value finalIndex,
    PatternRewriter &rewriter) const {
  auto apply = affine::AffineApplyOp::create(
      rewriter, op.getLoc(), op.getAffineMap(), op.getMapOperands());

  SmallVector<Value> operands;
  for (auto op : apply->getResults())
    operands.push_back(op);
  operands[0] =
      arith::AddIOp::create(rewriter, op.getLoc(), operands[0], finalIndex);
  return operands;
}

template <>
void LoadStorePointer2MemrefGEP<memref::LoadOp>::createNewOp(
    memref::LoadOp op, Value baseMemref, SmallVector<Value> idxs,
    PatternRewriter &rewriter) const {
  // The same address through another base: the alignment the access
  // promised of it holds, and without it the access would be emitted at the
  // element's ABI alignment (a 16-byte run behind an 8-aligned pointer).
  rewriter.replaceOpWithNewOp<memref::LoadOp>(
      op, baseMemref, idxs, /*nontemporal=*/false, op.getMaybeAlign());
}

template <>
void LoadStorePointer2MemrefGEP<affine::AffineLoadOp>::createNewOp(
    affine::AffineLoadOp op, Value baseMemref, SmallVector<Value> idxs,
    PatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<memref::LoadOp>(
      op, baseMemref, idxs, /*nontemporal=*/false, op.getMaybeAlign());
}

template <>
void LoadStorePointer2MemrefGEP<memref::StoreOp>::createNewOp(
    memref::StoreOp op, Value baseMemref, SmallVector<Value> idxs,
    PatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<memref::StoreOp>(op, op.getValue(), baseMemref,
                                               idxs, /*nontemporal=*/false,
                                               op.getMaybeAlign());
}

template <>
void LoadStorePointer2MemrefGEP<affine::AffineStoreOp>::createNewOp(
    affine::AffineStoreOp op, Value baseMemref, SmallVector<Value> idxs,
    PatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<memref::StoreOp>(op, op.getValue(), baseMemref,
                                               idxs, /*nontemporal=*/false,
                                               op.getMaybeAlign());
}

template <>
Value LoadStorePointer2MemrefGEP<enzyme::AtomicRMWOp>::getMemref(
    enzyme::AtomicRMWOp op) const {
  return op.getMemref();
}

template <>
SmallVector<Value> LoadStorePointer2MemrefGEP<enzyme::AtomicRMWOp>::newIndex(
    enzyme::AtomicRMWOp op, Value finalIndex, PatternRewriter &rewriter) const {
  auto operands = llvm::to_vector(op.getIndices());
  operands[0] =
      arith::AddIOp::create(rewriter, op.getLoc(), operands[0], finalIndex);
  return operands;
}

template <>
void LoadStorePointer2MemrefGEP<enzyme::AtomicRMWOp>::createNewOp(
    enzyme::AtomicRMWOp op, Value baseMemref, SmallVector<Value> idxs,
    PatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<enzyme::AtomicRMWOp>(
      op, op.getResult().getType(), op.getKindAttr(), op.getOrderingAttr(),
      op.getValue(), baseMemref, idxs, op.getAlignmentAttr(),
      op.getFastmathAttr(), op.getIgnoreDenormalModeAttr());
}

template <>
Value LoadStorePointer2MemrefGEP<memref::AtomicRMWOp>::getMemref(
    memref::AtomicRMWOp op) const {
  return op.getMemref();
}

template <>
SmallVector<Value> LoadStorePointer2MemrefGEP<memref::AtomicRMWOp>::newIndex(
    memref::AtomicRMWOp op, Value finalIndex, PatternRewriter &rewriter) const {
  auto operands = llvm::to_vector(op.getIndices());
  operands[0] =
      arith::AddIOp::create(rewriter, op.getLoc(), operands[0], finalIndex);
  return operands;
}

template <>
void LoadStorePointer2MemrefGEP<memref::AtomicRMWOp>::createNewOp(
    memref::AtomicRMWOp op, Value baseMemref, SmallVector<Value> idxs,
    PatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<memref::AtomicRMWOp>(
      op, op.getKind(), op.getValue(), baseMemref, idxs);
}

template <>
Value LoadStorePointer2MemrefGEP<enzyme::AffineAtomicRMWOp>::getMemref(
    enzyme::AffineAtomicRMWOp op) const {
  return op.getMemref();
}

template <>
SmallVector<Value>
LoadStorePointer2MemrefGEP<enzyme::AffineAtomicRMWOp>::newIndex(
    enzyme::AffineAtomicRMWOp op, Value finalIndex,
    PatternRewriter &rewriter) const {
  auto apply = affine::AffineApplyOp::create(rewriter, op.getLoc(), op.getMap(),
                                             op.getIndices());

  SmallVector<Value> operands;
  for (auto res : apply->getResults())
    operands.push_back(res);
  operands[0] =
      arith::AddIOp::create(rewriter, op.getLoc(), operands[0], finalIndex);
  return operands;
}

template <>
void LoadStorePointer2MemrefGEP<enzyme::AffineAtomicRMWOp>::createNewOp(
    enzyme::AffineAtomicRMWOp op, Value baseMemref, SmallVector<Value> idxs,
    PatternRewriter &rewriter) const {
  // As the affine load and store do, this leaves the non-affine form: the
  // index it is given is a value, not a map. What the op says beyond the
  // address -- its kind, its ordering, its alignment -- comes with it.
  rewriter.replaceOpWithNewOp<enzyme::AtomicRMWOp>(
      op, op.getResult().getType(), op.getKindAttr(),
      enzyme::OrderingAttr::get(op.getContext(), op.getOrdering()),
      op.getValue(), baseMemref, idxs, op.getAlignmentAttr(),
      op.getFastmathAttr(), op.getIgnoreDenormalModeAttr());
}

/// Simplify load (pointer2memref(x)) to llvm.load x
template <typename Op>
class MetaPointer2Memref final : public OpRewritePattern<Op> {
public:
  using OpRewritePattern<Op>::OpRewritePattern;

  Value computeIndex(Op op, size_t idx, PatternRewriter &rewriter) const;

  void rewriteInternal(Op op, Value ptr, PatternRewriter &rewriter) const;

  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    Value opPtr = op.getMemref();
    Pointer2MemrefOp src = opPtr.getDefiningOp<enzymexla::Pointer2MemrefOp>();
    if (!src)
      return failure();

    auto mt = cast<MemRefType>(src.getType());

    // Fantastic optimization, disabled for now to make a hard debug case
    // easier to find.
    if (auto before =
            src.getSource().getDefiningOp<enzymexla::Memref2PointerOp>()) {
      auto mt0 = cast<MemRefType>(before.getSource().getType());
      if (mt0.getElementType() == mt.getElementType()) {
        auto sh0 = mt0.getShape();
        auto sh = mt.getShape();
        if (sh.size() == sh0.size()) {
          bool eq = true;
          for (size_t i = 1; i < sh.size(); i++) {
            if (sh[i] != sh0[i]) {
              eq = false;
              break;
            }
          }
          if (eq) {
            op.getMemrefMutable().assign(before.getSource());
            return success();
          }
        }
      }
    }

    for (size_t i = 1; i < mt.getShape().size(); i++)
      if (mt.getShape()[i] == ShapedType::kDynamic)
        return failure();

    Value val = src.getSource();

    Value idx = nullptr;
    auto shape = mt.getShape();
    for (size_t i = 0; i < shape.size(); i++) {
      auto off = computeIndex(op, i, rewriter);
      auto cur = arith::IndexCastOp::create(rewriter, op.getLoc(),
                                            rewriter.getI32Type(), off);
      if (idx == nullptr) {
        idx = cur;
      } else {
        idx = AddIOp::create(
            rewriter, op.getLoc(),
            MulIOp::create(rewriter, op.getLoc(), idx,
                           arith::ConstantIntOp::create(rewriter, op.getLoc(),
                                                        shape[i], 32)),
            cur);
      }
    }

    if (idx) {
      Value idxs[] = {idx};
      val = LLVM::GEPOp::create(rewriter, op.getLoc(), val.getType(),
                                mt.getElementType(), val, idxs);
    }
    rewriteInternal(op, val, rewriter);
    return success();
  }
};

template <>
Value MetaPointer2Memref<memref::LoadOp>::computeIndex(
    memref::LoadOp op, size_t i, PatternRewriter &rewriter) const {
  return op.getIndices()[i];
}

template <>
void MetaPointer2Memref<memref::LoadOp>::rewriteInternal(
    memref::LoadOp op, Value ptr, PatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, op.getType(), ptr);
}

template <>
Value MetaPointer2Memref<memref::StoreOp>::computeIndex(
    memref::StoreOp op, size_t i, PatternRewriter &rewriter) const {
  return op.getIndices()[i];
}

template <>
void MetaPointer2Memref<memref::StoreOp>::rewriteInternal(
    memref::StoreOp op, Value ptr, PatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, op.getValue(), ptr);
}

template <>
Value MetaPointer2Memref<affine::AffineLoadOp>::computeIndex(
    affine::AffineLoadOp op, size_t i, PatternRewriter &rewriter) const {
  auto map = op.getAffineMap();
  auto apply = affine::AffineApplyOp::create(
      rewriter, op.getLoc(), map.getSliceMap(i, 1), op.getMapOperands());
  return apply->getResult(0);
}

template <>
void MetaPointer2Memref<affine::AffineLoadOp>::rewriteInternal(
    affine::AffineLoadOp op, Value ptr, PatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, op.getType(), ptr);
}

template <>
Value MetaPointer2Memref<affine::AffineStoreOp>::computeIndex(
    affine::AffineStoreOp op, size_t i, PatternRewriter &rewriter) const {
  auto map = op.getAffineMap();
  auto apply = affine::AffineApplyOp::create(
      rewriter, op.getLoc(), map.getSliceMap(i, 1), op.getMapOperands());
  return apply->getResult(0);
}

template <>
void MetaPointer2Memref<affine::AffineStoreOp>::rewriteInternal(
    affine::AffineStoreOp op, Value ptr, PatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, op.getValue(), ptr);
}

// An if whose arms all yield the same pointer/memref conversion does the
// conversion once on the if result instead: the conversion depends only on
// the yielded value, so hoisting it needs nothing to dominate anything new.
// Chains of such ifs (nested ternaries picking a slice) collapse to one
// conversion over a pointer-yielding if.
template <typename IfT>
struct HoistIfYieldConversion : public OpRewritePattern<IfT> {
  using OpRewritePattern<IfT>::OpRewritePattern;

  static Operation *yieldOf(Region &r) { return r.front().getTerminator(); }

  LogicalResult matchAndRewrite(IfT ifOp,
                                PatternRewriter &rewriter) const override {
    if (ifOp->getNumResults() == 0 || ifOp.getElseRegion().empty())
      return failure();
    Operation *thenY = yieldOf(ifOp.getThenRegion());
    Operation *elseY = yieldOf(ifOp.getElseRegion());

    SmallVector<Type> newTypes;
    SmallVector<Operation *> conv(ifOp->getNumResults(), nullptr);
    bool any = false;
    for (auto [i, res] : llvm::enumerate(ifOp->getResults())) {
      Operation *t = thenY->getOperand(i).getDefiningOp();
      Operation *f = elseY->getOperand(i).getDefiningOp();
      if (t && f && t->getName() == f->getName() &&
          isa<Pointer2MemrefOp, Memref2PointerOp>(t) &&
          t->getOperand(0).getType() == f->getOperand(0).getType()) {
        conv[i] = t;
        newTypes.push_back(t->getOperand(0).getType());
        any = true;
        continue;
      }
      newTypes.push_back(res.getType());
    }
    if (!any)
      return failure();

    auto newIf = create(rewriter, ifOp, newTypes);
    for (unsigned r = 0; r < 2; ++r) {
      Region &from = r ? ifOp.getElseRegion() : ifOp.getThenRegion();
      Region &to = r ? newIf.getElseRegion() : newIf.getThenRegion();
      rewriter.inlineRegionBefore(from, to, to.begin());
      rewriter.eraseBlock(&to.back());
      Operation *y = yieldOf(to);
      SmallVector<Value> ops(y->getOperands());
      for (auto [i, c] : llvm::enumerate(conv))
        if (c)
          ops[i] = ops[i].getDefiningOp()->getOperand(0);
      rewriter.modifyOpInPlace(y, [&] { y->setOperands(ops); });
    }

    rewriter.setInsertionPointAfter(newIf);
    SmallVector<Value> results;
    for (auto [i, c] : llvm::enumerate(conv)) {
      Value v = newIf->getResult(i);
      if (c) {
        Operation *cloned = rewriter.clone(*c);
        cloned->setOperand(0, v);
        v = cloned->getResult(0);
      }
      results.push_back(v);
    }
    rewriter.replaceOp(ifOp, results);
    return success();
  }

  static scf::IfOp create(PatternRewriter &rewriter, scf::IfOp ifOp,
                          TypeRange types) {
    return scf::IfOp::create(rewriter, ifOp.getLoc(), types,
                             ifOp.getCondition(), /*withElseRegion=*/true);
  }
  static affine::AffineIfOp create(PatternRewriter &rewriter,
                                   affine::AffineIfOp ifOp, TypeRange types) {
    return affine::AffineIfOp::create(rewriter, ifOp.getLoc(), types,
                                      ifOp.getIntegerSet(), ifOp.getOperands(),
                                      /*withElseRegion=*/true);
  }
};

// The select twin of the above: an if whose arms only yield existing values
// becomes a select before this pattern can see it, so hoist there too.
struct HoistSelectConversion : public OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp sel,
                                PatternRewriter &rewriter) const override {
    Operation *t = sel.getTrueValue().getDefiningOp();
    Operation *f = sel.getFalseValue().getDefiningOp();
    if (!t || !f || t->getName() != f->getName() ||
        !isa<Pointer2MemrefOp, Memref2PointerOp>(t) ||
        t->getOperand(0).getType() != f->getOperand(0).getType())
      return failure();
    Value inner =
        arith::SelectOp::create(rewriter, sel.getLoc(), sel.getCondition(),
                                t->getOperand(0), f->getOperand(0));
    Operation *conv = rewriter.clone(*t);
    conv->setOperand(0, inner);
    rewriter.replaceOp(sel, conv->getResult(0));
    return success();
  }
};

// An access through a view of the null pointer can only execute as undefined
// behavior (an optional buffer a kernel receives as null sits behind a runtime
// flag), so it is dynamically dead: an access with a result (a load) reads as
// a zero of its type, one without (a store) drops. Offsets off the null have
// already folded into the index.
template <typename T>
class NullPointer2MemrefAccess final : public OpRewritePattern<T> {
public:
  using OpRewritePattern<T>::OpRewritePattern;

  LogicalResult matchAndRewrite(T op,
                                PatternRewriter &rewriter) const override {
    auto view =
        op.getMemref().template getDefiningOp<enzymexla::Pointer2MemrefOp>();
    if (!view || !view.getSource().template getDefiningOp<LLVM::ZeroOp>())
      return failure();
    if (op->getNumResults() == 0) {
      rewriter.eraseOp(op);
      return success();
    }
    Type t = op->getResult(0).getType();
    if (t.isIntOrFloat())
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, t,
                                                     rewriter.getZeroAttr(t));
    else if (LLVM::isCompatibleType(t))
      rewriter.replaceOpWithNewOp<LLVM::ZeroOp>(op, t);
    else
      return failure();
    return success();
  }
};

void Pointer2MemrefOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                   MLIRContext *context) {
  results
      .insert<Pointer2MemrefCast, Pointer2Memref2PointerCast,
              LoadStorePointer2MemrefGEP<memref::LoadOp>,
              LoadStorePointer2MemrefGEP<affine::AffineLoadOp>,
              LoadStorePointer2MemrefGEP<memref::StoreOp>,
              LoadStorePointer2MemrefGEP<affine::AffineStoreOp>,
              LoadStorePointer2MemrefGEP<enzyme::AtomicRMWOp>,
              LoadStorePointer2MemrefGEP<memref::AtomicRMWOp>,
              LoadStorePointer2MemrefGEP<enzyme::AffineAtomicRMWOp>,
              HoistIfYieldConversion<scf::IfOp>,
              HoistIfYieldConversion<affine::AffineIfOp>, HoistSelectConversion,
              NullPointer2MemrefAccess<memref::LoadOp>,
              NullPointer2MemrefAccess<affine::AffineLoadOp>,
              NullPointer2MemrefAccess<memref::StoreOp>,
              NullPointer2MemrefAccess<affine::AffineStoreOp>>(context);
  /*
  results.insert<Pointer2MemrefCast, Pointer2Memref2PointerCast,
                 MetaPointer2Memref<memref::LoadOp>,
                 MetaPointer2Memref<memref::StoreOp>,
                 MetaPointer2Memref<affine::AffineLoadOp>,
                 MetaPointer2Memref<affine::AffineStoreOp>>(context);
                 */
}

LogicalResult Pointer2MemrefOp::verify() {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(getType().getStridesAndOffset(strides, offset)) || offset != 0)
    return emitOpError("requires a result layout with zero offset");
  return success();
}

OpFoldResult Pointer2MemrefOp::fold(FoldAdaptor adaptor) {
  /// Simplify pointer2memref(cast(x)) to pointer2memref(x)
  if (auto mc = getSource().getDefiningOp<LLVM::BitcastOp>()) {
    getSourceMutable().assign(mc.getArg());
    return getResult();
  }
  if (auto mc = getSource().getDefiningOp<LLVM::AddrSpaceCastOp>()) {
    getSourceMutable().assign(mc.getArg());
    return getResult();
  }
  if (auto mc = getSource().getDefiningOp<LLVM::GEPOp>()) {
    for (auto idx : mc.getDynamicIndices()) {
      assert(idx);
      if (!matchPattern(idx, m_Zero()))
        return nullptr;
    }
    auto staticIndices = mc.getRawConstantIndices();
    for (auto pair : llvm::enumerate(staticIndices)) {
      if (pair.value() != LLVM::GEPOp::kDynamicIndex)
        if (pair.value() != 0)
          return nullptr;
    }

    getSourceMutable().assign(mc.getBase());
    return getResult();
  }
  if (auto mc = getSource().getDefiningOp<enzymexla::Memref2PointerOp>()) {
    if (mc.getSource().getType() == getType()) {
      return mc.getSource();
    }
  }
  return nullptr;
}

LogicalResult
WrapOp::inferReturnTypes(MLIRContext * /*context*/,
                         std::optional<Location> location, ValueRange operands,
                         DictionaryAttr attributes,
                         mlir::PropertyRef properties, RegionRange regions,
                         SmallVectorImpl<Type> &inferredReturnTypes) {
  WrapOpAdaptor adaptor(operands, attributes, properties, regions);
  if (adaptor.getLhs() < 0)
    return failure();
  if (adaptor.getRhs() < 0)
    return failure();
  if (adaptor.getDimension() < 0)
    return failure();
  auto RT = cast<RankedTensorType>(adaptor.getOperand().getType());
  if (adaptor.getDimension() >= RT.getShape().size())
    return failure();

  SmallVector<int64_t> resShape = llvm::to_vector(RT.getShape());
  if (!ShapedType::isDynamic(resShape[adaptor.getDimension()]))
    resShape[adaptor.getDimension()] += adaptor.getLhs() + adaptor.getRhs();
  inferredReturnTypes.push_back(
      RankedTensorType::get(resShape, RT.getElementType()));
  return success();
}

// The wrap takes its `lhs` elements from the end of the operand and its
// `rhs` from the start: neither can reach past the operand.
LogicalResult enzymexla::WrapOp::verify() {
  auto ty = cast<RankedTensorType>(getOperand().getType());
  int64_t extent = ty.getDimSize(getDimension());
  if (ShapedType::isDynamic(extent))
    return success();
  if (getLhs() > extent || getRhs() > extent)
    return emitOpError("amounts ")
           << getLhs() << " and " << getRhs()
           << " must not exceed the operand's extent " << extent
           << " along dimension " << getDimension();
  return success();
}

LogicalResult
ExtendOp::inferReturnTypes(MLIRContext * /*context*/,
                           std::optional<Location> location,
                           ValueRange operands, DictionaryAttr attributes,
                           mlir::PropertyRef properties, RegionRange regions,
                           SmallVectorImpl<Type> &inferredReturnTypes) {
  ExtendOpAdaptor adaptor(operands, attributes, properties, regions);
  if (adaptor.getLhs() < 0)
    return failure();
  if (adaptor.getRhs() < 0)
    return failure();
  if (adaptor.getDimension() < 0)
    return failure();
  auto RT = cast<RankedTensorType>(adaptor.getOperand().getType());
  if (adaptor.getDimension() >= RT.getShape().size())
    return failure();

  SmallVector<int64_t> resShape = llvm::to_vector(RT.getShape());
  if (!ShapedType::isDynamic(resShape[adaptor.getDimension()]))
    resShape[adaptor.getDimension()] += adaptor.getLhs() + adaptor.getRhs();
  inferredReturnTypes.push_back(
      RankedTensorType::get(resShape, RT.getElementType()));
  return success();
}

LogicalResult enzymexla::UpdateWithoutCornersOp::verify() {
  auto tensorType = cast<RankedTensorType>(getOperand().getType());
  int64_t rank = tensorType.getRank();
  int64_t dimX = static_cast<int64_t>(getDimensionX());
  int64_t dimY = static_cast<int64_t>(getDimensionY());
  if (dimX < 0 || dimX >= rank)
    return emitOpError("dimensionX (")
           << dimX << ") out of bounds for tensor of rank " << rank;
  if (dimY < 0 || dimY >= rank)
    return emitOpError("dimensionY (")
           << dimY << ") out of bounds for tensor of rank " << rank;
  if (dimX >= dimY)
    return emitOpError("dimensionX (")
           << dimX << ") must be less than dimensionY (" << dimY << ")";

  auto verifyBounds = [&](StringRef axis, int64_t dim, int64_t lo,
                          int64_t hi) -> LogicalResult {
    if (lo < 0 || lo >= hi)
      return emitOpError(axis) << " bounds [" << lo << ", " << hi
                               << ") must satisfy 0 <= lo < hi";
    int64_t extent = tensorType.getDimSize(dim);
    if (!ShapedType::isDynamic(extent) && hi >= extent)
      return emitOpError(axis)
             << " upper bound " << hi << " must be less than extent " << extent
             << " along dimension " << dim;
    return success();
  };

  if (failed(verifyBounds("x", dimX, static_cast<int64_t>(getX1()),
                          static_cast<int64_t>(getX2()))) ||
      failed(verifyBounds("y", dimY, static_cast<int64_t>(getY1()),
                          static_cast<int64_t>(getY2()))))
    return failure();
  return success();
}

void CommRegionOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  // If the predecessor is the ExecuteRegionOp, branch into the body.
  if (point.isParent()) {
    regions.push_back(RegionSuccessor(&getBody()));
    return;
  }

  // Otherwise, the region branches back to the parent operation.
  regions.push_back(RegionSuccessor(
      point.getTerminatorPredecessorOrNull()->getParentRegion()));
}

//===----------------------------------------------------------------------===//
// JITRegionOp
//===----------------------------------------------------------------------===//

// The result an entry of the output_operand_aliases of an op with
// `numResults` results stands for, or -1 if it is not a valid entry.
static int64_t getAliasResultIndex(Attribute attr, unsigned numResults) {
  auto alias = dyn_cast<stablehlo::OutputOperandAliasAttr>(attr);
  if (!alias)
    return -1;
  ArrayRef<int64_t> indices = alias.getOutputTupleIndices();
  if (numResults == 1)
    return indices.empty() ? 0 : -1;
  return indices.size() == 1 ? indices[0] : -1;
}

unsigned JITRegionOp::getAliasedInputIndex(unsigned resultIndex) {
  for (Attribute attr : getOutputOperandAliases())
    if (getAliasResultIndex(attr, getNumResults()) == resultIndex)
      return cast<stablehlo::OutputOperandAliasAttr>(attr).getOperandIndex();
  llvm_unreachable("every result of a jit_region aliases an input");
}

OpResult JITRegionOp::getAliasingResult(unsigned inputIndex) {
  for (OpResult result : getResults())
    if (getAliasedInputIndex(result.getResultNumber()) == inputIndex)
      return result;
  return nullptr;
}

ArrayAttr
JITRegionOp::buildOutputOperandAliases(MLIRContext *context,
                                       ArrayRef<int64_t> inputIndices) {
  SmallVector<Attribute> aliases;
  for (auto [result, input] : llvm::enumerate(inputIndices)) {
    SmallVector<int64_t> outputIndices;
    if (inputIndices.size() != 1)
      outputIndices.push_back(result);
    aliases.push_back(stablehlo::OutputOperandAliasAttr::get(
        context, outputIndices, input, /*operandTupleIndices=*/{}));
  }
  return ArrayAttr::get(context, aliases);
}

LogicalResult
JITRegionOp::inferReturnTypes(MLIRContext * /*context*/,
                              std::optional<Location> location,
                              ValueRange operands, DictionaryAttr attributes,
                              mlir::PropertyRef properties, RegionRange regions,
                              SmallVectorImpl<Type> &inferredReturnTypes) {
  JITRegionOpAdaptor adaptor(operands, attributes, properties, regions);
  ArrayAttr aliases = adaptor.getOutputOperandAliases();
  // While parsing, the inherent attributes are not yet in the properties.
  if (attributes)
    if (auto parsed = attributes.getAs<ArrayAttr>("output_operand_aliases"))
      aliases = parsed;
  // There is one result per alias, of the type of the input it aliases.
  inferredReturnTypes.assign(aliases.size(), Type());
  for (Attribute attr : aliases) {
    int64_t result = getAliasResultIndex(attr, aliases.size());
    if (result < 0 || result >= (int64_t)aliases.size() ||
        inferredReturnTypes[result])
      return emitOptionalError(location,
                               "invalid output_operand_aliases entry ", attr);
    int64_t input =
        cast<stablehlo::OutputOperandAliasAttr>(attr).getOperandIndex();
    if (input < 0 || input >= (int64_t)operands.size())
      return emitOptionalError(location,
                               "invalid output_operand_aliases entry ", attr);
    inferredReturnTypes[result] = operands[input].getType();
  }
  return success();
}

LogicalResult JITRegionOp::verify() {
  if (auto attrs = getOperandAttrsAttr();
      attrs && attrs.size() != getInputs().size())
    return emitOpError() << "expects one operand_attrs entry per input, got "
                         << attrs.size() << " for " << getInputs().size()
                         << " inputs";
  if (auto attrs = getArgAttrsAttr();
      attrs && attrs.size() != getInputs().size())
    return emitOpError() << "expects one arg_attrs entry per input, got "
                         << attrs.size() << " for " << getInputs().size()
                         << " inputs";
  if (auto attrs = getResultAttrsAttr();
      attrs && attrs.size() != getNumResults())
    return emitOpError() << "expects one result_attrs entry per result, got "
                         << attrs.size() << " for " << getNumResults()
                         << " results";

  ArrayAttr aliases = getOutputOperandAliases();
  if (aliases.size() != getNumResults())
    return emitOpError() << "expects one output_operand_aliases entry per "
                            "result, got "
                         << aliases.size() << " for " << getNumResults()
                         << " results";
  if (failed(verifyResultsAliasOperands(getOperation(), aliases,
                                        getInputs().size())))
    return failure();

  // Each buffer is read by at most one result.
  llvm::SmallDenseSet<int64_t> aliased;
  for (Attribute attr : aliases) {
    auto alias = cast<stablehlo::OutputOperandAliasAttr>(attr);
    if (!alias.getOperandTupleIndices().empty())
      return emitOpError() << "operand tuple indices are not supported in "
                              "output_operand_aliases";
    if (!aliased.insert(alias.getOperandIndex()).second)
      return emitOpError() << "input #" << alias.getOperandIndex()
                           << " is aliased by more than one result";
  }
  return success();
}

// As for a jit_call, an input is read only when the region never accesses its
// buffer or its arg_attrs mark it readonly or readnone, so that the result
// read from it is the input itself. A written buffer keeps its result even if
// it is unused: its output_operand_alias is what tells XLA that the input is
// updated in place.
template <>
BitVector
ReadOnlyArg<JITRegionOp>::getReadOnlyOperands(JITRegionOp region) const {
  ArrayAttr argAttrs = region.getArgAttrsAttr();
  BitVector readonly(region.getInputs().size(), false);
  for (BlockArgument buffer : region.getBodyBlock()->getArguments()) {
    unsigned input = buffer.getArgNumber();
    auto attrs = argAttrs ? cast<DictionaryAttr>(argAttrs[input])
                          : DictionaryAttr::get(region.getContext());
    readonly[input] =
        buffer.use_empty() ||
        attrs.contains(LLVM::LLVMDialect::getReadonlyAttrName()) ||
        attrs.contains(LLVM::LLVMDialect::getReadnoneAttrName());
  }
  return readonly;
}

template <>
JITRegionOp ReadOnlyArg<JITRegionOp>::create(PatternRewriter &rewriter,
                                             JITRegionOp region,
                                             ArrayRef<Type> resTys,
                                             ArrayAttr outputAliases) const {
  NamedAttrList attrs(region->getAttrDictionary());
  attrs.set(region.getOutputOperandAliasesAttrName(), outputAliases);
  // The result attributes follow the results that are kept, in order.
  if (ArrayAttr resultAttrs = region.getResultAttrsAttr()) {
    SmallVector<Attribute> newAttrs;
    for (Attribute attr : outputAliases) {
      unsigned input =
          cast<stablehlo::OutputOperandAliasAttr>(attr).getOperandIndex();
      newAttrs.push_back(
          resultAttrs[region.getAliasingResult(input).getResultNumber()]);
    }
    attrs.set(region.getResultAttrsAttrName(), rewriter.getArrayAttr(newAttrs));
  }
  auto newRegion = JITRegionOp::create(rewriter, region.getLoc(), resTys,
                                       region.getInputs(), attrs);
  rewriter.inlineRegionBefore(region.getBody(), newRegion.getBody(),
                              newRegion.getBody().end());
  return newRegion;
}

template <>
void ReadNoneArg<JITRegionOp>::updateOperandSegmentSizes(
    JITRegionOp region, int32_t numLiveOperands,
    PatternRewriter &rewriter) const {}

template <>
StringAttr
ReadNoneArg<JITRegionOp>::getInputAttrsName(JITRegionOp region) const {
  return region.getOperandAttrsAttrName();
}

// An input is erased when the region never accesses its buffer and no result
// is read from it.
template <>
LogicalResult
ReadNoneArg<JITRegionOp>::matchAndRewrite(JITRegionOp region,
                                          PatternRewriter &rewriter) const {
  Block *body = region.getBodyBlock();
  BitVector deadInputs(region.getInputs().size(), false);
  for (BlockArgument arg : body->getArguments())
    deadInputs[arg.getArgNumber()] =
        arg.use_empty() && !region.getAliasingResult(arg.getArgNumber());
  if (deadInputs.none())
    return failure();

  rewriter.modifyOpInPlace(region, [&] {
    body->eraseArguments(deadInputs);
    if (ArrayAttr argAttrs = region.getArgAttrsAttr()) {
      SmallVector<Attribute> live;
      for (auto [i, attr] : llvm::enumerate(argAttrs))
        if (!deadInputs[i])
          live.push_back(attr);
      region.setArgAttrsAttr(rewriter.getArrayAttr(live));
    }
  });
  eraseInputs(region, deadInputs, rewriter);
  return success();
}

void JITRegionOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                              MLIRContext *context) {
  results.insert<ReadOnlyArg<JITRegionOp>, ReadNoneArg<JITRegionOp>>(context);
}

LogicalResult JITRegionOp::verifyRegions() {
  Block *block = getBodyBlock();
  if (block->getNumArguments() != getInputs().size())
    return emitOpError() << "expects one block argument per input, got "
                         << block->getNumArguments() << " for "
                         << getInputs().size() << " inputs";

  // A tensor and the buffer holding its value agree on shape and element
  // type; the memref's layout and memory space are left to the region.
  for (auto [i, input, arg] :
       llvm::enumerate(getInputs(), block->getArguments())) {
    auto buffer = dyn_cast<MemRefType>(arg.getType());
    auto tensor = dyn_cast<RankedTensorType>(input.getType());
    if (!buffer || !tensor || buffer.getShape() != tensor.getShape() ||
        buffer.getElementType() != tensor.getElementType())
      return emitOpError() << "block argument #" << i << " of type "
                           << arg.getType() << " cannot hold input of type "
                           << input.getType();
  }

  return success();
}

LogicalResult enzymexla::MemcpyOp::verify() {
  auto srcType = getSource().getType();
  auto dstType = getTarget().getType();

  if (getElementTypeOrSelf(srcType) != getElementTypeOrSelf(dstType))
    return emitOpError("arguments have incompatible element type");

  return success();
}

static LogicalResult verifyBlasPrecisionConfig(Operation *op, ArrayAttr prec) {
  if (!prec)
    return success();
  if (prec.size() != 2)
    return op->emitOpError("precision_config must have 2 elements");
  for (Attribute attr : prec) {
    if (!isa<mlir::stablehlo::PrecisionAttr>(attr))
      return op->emitOpError(
          "precision_config elements must be stablehlo::PrecisionAttr");
  }
  return success();
}

LogicalResult enzymexla::GemmOp::verify() {
  auto alpha = getAlpha();
  auto A = getA();
  auto B = getB();
  auto beta = getBeta();
  auto C = getC();

  auto type_alpha = cast<RankedTensorType>(alpha.getType());
  auto type_A = cast<RankedTensorType>(A.getType());
  auto type_B = cast<RankedTensorType>(B.getType());
  auto type_beta = cast<RankedTensorType>(beta.getType());
  auto type_C = cast<RankedTensorType>(C.getType());

  auto shape_A = type_A.getShape();
  auto shape_B = type_B.getShape();
  auto shape_C = type_C.getShape();

  auto type_element = type_alpha.getElementType();
  auto rank = type_A.getRank();

  auto inner_dim_A =
      getTransa() == enzymexla::LapackTranspose::none ? rank - 1 : rank - 2;
  auto inner_dim_B =
      getTransb() == enzymexla::LapackTranspose::none ? rank - 2 : rank - 1;

  auto outer_dim_A =
      getTransa() == enzymexla::LapackTranspose::none ? rank - 2 : rank - 1;
  auto outer_dim_B =
      getTransb() == enzymexla::LapackTranspose::none ? rank - 1 : rank - 2;

  if (type_A.getElementType() != type_element ||
      type_B.getElementType() != type_element ||
      type_C.getElementType() != type_element ||
      type_beta.getElementType() != type_element) {
    return emitOpError("Element types of alpha, A, B and C must match");
  }

  if (type_A.getRank() != type_B.getRank() ||
      type_A.getRank() != type_C.getRank()) {
    return emitOpError("Ranks of A, B and C must match");
  }

  if (shape_A.drop_back(2) != shape_B.drop_back(2) ||
      shape_A.drop_back(2) != shape_C.drop_back(2)) {
    return emitOpError("Batch dimensions of A, B and C must match");
  }

  if (shape_A[inner_dim_A] != shape_B[inner_dim_B]) {
    return emitOpError("Inner dimensions of A and B must match");
  }

  if (shape_A[outer_dim_A] != shape_C[rank - 2] ||
      shape_B[outer_dim_B] != shape_C[rank - 1]) {
    return emitOpError(
        "Outer dimensions of A and B must match corresponding dimensions of C");
  }

  if (getResult().getType() != type_C) {
    return emitOpError("Result type must match C's type");
  }

  return verifyBlasPrecisionConfig(getOperation(), getPrecisionConfigAttr());
}

void GemmOp::build(OpBuilder &builder, OperationState &result, Value A, Value B,
                   enzymexla::LapackTranspose transa,
                   enzymexla::LapackTranspose transb) {
  auto type_A = cast<RankedTensorType>(A.getType());
  auto type_B = cast<RankedTensorType>(B.getType());

  auto element_type = type_A.getElementType();
  auto rank = type_A.getRank();

  auto outer_dim_A =
      transa == enzymexla::LapackTranspose::none ? rank - 2 : rank - 1;
  auto outer_dim_B =
      transb == enzymexla::LapackTranspose::none ? rank - 1 : rank - 2;

  auto shape_a = type_A.getShape();
  auto shape_b = type_B.getShape();
  SmallVector<int64_t> shape_c;
  for (int i = 0; i < rank - 2; i++) {
    shape_c.push_back(shape_a[i]);
  }
  shape_c.push_back(shape_a[outer_dim_A]);
  shape_c.push_back(shape_b[outer_dim_B]);

  auto type_scalar = RankedTensorType::get({}, element_type);
  auto alpha = stablehlo::ConstantOp::create(
      builder, result.location, type_scalar,
      cast<ElementsAttr>(makeAttr(type_scalar, 1)));
  auto beta = stablehlo::ConstantOp::create(
      builder, result.location, type_scalar,
      cast<ElementsAttr>(makeAttr(type_scalar, 0)));

  auto type_C = RankedTensorType::get(shape_c, element_type);
  auto C =
      stablehlo::ConstantOp::create(builder, result.location, type_C,
                                    cast<ElementsAttr>(makeAttr(type_C, 0)));

  result.addTypes(type_C);
  result.addOperands({alpha, A, B, beta, C});
  result.addAttribute("transa", enzymexla::LapackTransposeAttr::get(
                                    builder.getContext(), transa));
  result.addAttribute("transb", enzymexla::LapackTransposeAttr::get(
                                    builder.getContext(), transb));
}

LogicalResult enzymexla::SymmOp::verify() {
  return verifyBlasPrecisionConfig(getOperation(), getPrecisionConfigAttr());
}

LogicalResult enzymexla::SyrkOp::verify() {
  auto CType = cast<RankedTensorType>(getC().getType());
  bool isComplex = false;
  if (auto complex_type = dyn_cast<ComplexType>(CType.getElementType())) {
    isComplex = true;
  }

  if (isComplex && getTranspose() == enzymexla::LapackTranspose::adjoint) {
    return emitOpError("Complex matrix not supported for complex transpose");
  }

  return verifyBlasPrecisionConfig(getOperation(), getPrecisionConfigAttr());
}

LogicalResult LUFactorizationOp::verify() {
  auto inputType = getInput().getType();
  auto batchShape = inputType.getShape().drop_back(2);
  auto m = inputType.getShape().take_back(2)[0];
  auto n = inputType.getShape().take_back(2)[1];

  // L and U are packed in a matrix like the input
  if (getOutput().getType() != inputType)
    return emitOpError("requires `output` to have the type of `input`");

  // one pivot per factorized column
  SmallVector<int64_t> pivotsShape(batchShape);
  pivotsShape.push_back(std::min(m, n));
  if (getPivots().getType().getShape() != ArrayRef(pivotsShape))
    return emitOpError("requires `pivots` to have shape [..., min(m, n)]");

  // the permutation covers all the rows
  SmallVector<int64_t> permutationShape(batchShape);
  permutationShape.push_back(m);
  if (getPermutation().getType().getShape() != ArrayRef(permutationShape))
    return emitOpError("requires `permutation` to have shape [..., m]");

  // one status per matrix
  if (getInfo().getType().getShape() != batchShape)
    return emitOpError("requires `info` to have the batch dimensions of "
                       "`input`");

  return success();
}

LogicalResult GetrfOp::verify() {
  auto inputType = getInput().getType();
  auto batchShape = inputType.getShape().drop_back(2);
  auto m = inputType.getShape().take_back(2)[0];
  auto n = inputType.getShape().take_back(2)[1];

  // L and U are packed in a matrix like the input
  if (getOutput().getType() != inputType)
    return emitOpError("requires `output` to have the type of `input`");

  // one pivot per factorized column
  SmallVector<int64_t> pivotsShape(batchShape);
  pivotsShape.push_back(std::min(m, n));
  if (getPivots().getType().getShape() != ArrayRef(pivotsShape))
    return emitOpError("requires `pivots` to have shape [..., min(m, n)]");

  // the permutation covers all the rows
  SmallVector<int64_t> permutationShape(batchShape);
  permutationShape.push_back(m);
  if (getPermutation().getType().getShape() != ArrayRef(permutationShape))
    return emitOpError("requires `permutation` to have shape [..., m]");

  // one status per matrix
  if (getInfo().getType().getShape() != batchShape)
    return emitOpError("requires `info` to have the batch dimensions of "
                       "`input`");

  return success();
}

LogicalResult SVDFactorizationOp::verify() {
  auto inputType = getInput().getType();
  auto elementType = inputType.getElementType();
  auto batchShape = inputType.getShape().drop_back(2);
  auto m = inputType.getShape().take_back(2)[0];
  auto n = inputType.getShape().take_back(2)[1];
  auto k = std::min(m, n);

  // U is m x m if full, m x k otherwise
  SmallVector<int64_t> UShape(batchShape);
  UShape.append({m, getFull() ? m : k});
  if (getU().getType() != RankedTensorType::get(UShape, elementType))
    return emitOpError("requires `U` to have shape [..., m, ")
           << (getFull() ? "m" : "min(m, n)")
           << "] and the element type of `input`";

  // singular values are real, also for complex matrices
  auto realType = elementType;
  if (auto complexType = dyn_cast<ComplexType>(elementType))
    realType = complexType.getElementType();

  SmallVector<int64_t> SShape(batchShape);
  SShape.push_back(k);
  if (getS().getType() != RankedTensorType::get(SShape, realType))
    return emitOpError("requires `S` to have shape [..., min(m, n)] and the "
                       "real element type of `input`");

  // Vt is n x n if full, k x n otherwise
  SmallVector<int64_t> VtShape(batchShape);
  VtShape.append({getFull() ? n : k, n});
  if (getVt().getType() != RankedTensorType::get(VtShape, elementType))
    return emitOpError("requires `Vt` to have shape [..., ")
           << (getFull() ? "n" : "min(m, n)")
           << ", n] and the element type of `input`";

  // one status per matrix
  if (getInfo().getType().getShape() != batchShape)
    return emitOpError("requires `info` to have the batch dimensions of "
                       "`input`");

  return success();
}

LogicalResult EigOp::verify() {
  auto inputType = getInput().getType();
  auto shape = inputType.getShape();

  if (shape.size() < 2 || shape[shape.size() - 1] != shape[shape.size() - 2])
    return emitOpError("requires the input to be a (batch of) square matrices");

  if (getUplo() && !getHermitian())
    return emitOpError("requires `hermitian` to be set if `uplo` is");

  Type eigenvectorsElementType = inputType.getElementType();
  Type eigenvaluesElementType = eigenvectorsElementType;
  auto complexType = dyn_cast<ComplexType>(eigenvectorsElementType);
  if (getHermitian()) {
    if (complexType)
      eigenvaluesElementType = complexType.getElementType();
  } else if (!complexType) {
    // a real matrix can have complex eigenvalues
    eigenvectorsElementType = ComplexType::get(eigenvectorsElementType);
    eigenvaluesElementType = eigenvectorsElementType;
  }

  auto eigenvaluesType =
      RankedTensorType::get(shape.drop_back(), eigenvaluesElementType);
  if (getEigenvalues().getType() != eigenvaluesType)
    return emitOpError("requires the eigenvalues to have type ")
           << eigenvaluesType;

  auto eigenvectorsType = RankedTensorType::get(shape, eigenvectorsElementType);
  if (getRightEigenvectors().getType() != eigenvectorsType)
    return emitOpError("requires the eigenvectors to have type ")
           << eigenvectorsType;

  if (getInfo().getType().getShape() != shape.drop_back(2))
    return emitOpError(
        "requires `info` to have the batch dimensions of the input");

  return success();
}

/// Shared by `lapack.{gesdd,gesvd,gesvj}`.
template <typename OpTy> static LogicalResult verifySVD(OpTy op) {
  auto inputType = op.getInput().getType();
  auto elementType = inputType.getElementType();
  auto batchShape = inputType.getShape().drop_back(2);
  auto m = inputType.getShape().take_back(2)[0];
  auto n = inputType.getShape().take_back(2)[1];
  auto k = std::min(m, n);

  // U is m x m if full, m x k otherwise
  SmallVector<int64_t> UShape(batchShape);
  UShape.append({m, op.getFull() ? m : k});
  if (op.getU().getType() != RankedTensorType::get(UShape, elementType))
    return op.emitOpError("requires `U` to have shape [..., m, ")
           << (op.getFull() ? "m" : "min(m, n)")
           << "] and the element type of `input`";

  // singular values are real, also for complex matrices
  auto realType = elementType;
  if (auto complexType = dyn_cast<ComplexType>(elementType))
    realType = complexType.getElementType();

  SmallVector<int64_t> SShape(batchShape);
  SShape.push_back(k);
  if (op.getS().getType() != RankedTensorType::get(SShape, realType))
    return op.emitOpError("requires `S` to have shape [..., min(m, n)] and the "
                          "real element type of `input`");

  // Vt is n x n if full, k x n otherwise
  SmallVector<int64_t> VtShape(batchShape);
  VtShape.append({op.getFull() ? n : k, n});
  if (op.getVt().getType() != RankedTensorType::get(VtShape, elementType))
    return op.emitOpError("requires `Vt` to have shape [..., ")
           << (op.getFull() ? "n" : "min(m, n)")
           << ", n] and the element type of `input`";

  // one status per matrix
  if (op.getInfo().getType().getShape() != batchShape)
    return op.emitOpError("requires `info` to have the batch dimensions of "
                          "`input`");

  return success();
}

LogicalResult GesddOp::verify() { return verifySVD(*this); }
LogicalResult GesvdOp::verify() { return verifySVD(*this); }
LogicalResult GesvjOp::verify() { return verifySVD(*this); }

LogicalResult QRFactorizationOp::verify() {
  auto inputType = getInput().getType();
  auto elementType = inputType.getElementType();
  auto batchShape = inputType.getShape().drop_back(2);
  auto m = inputType.getShape().take_back(2)[0];
  auto n = inputType.getShape().take_back(2)[1];
  // Q has m columns in full mode, and min(m, n) in thin mode
  auto k = getFull() ? m : std::min(m, n);

  // Q is m x k
  SmallVector<int64_t> QShape(batchShape);
  QShape.append({m, k});
  if (getQ().getType() != RankedTensorType::get(QShape, elementType))
    return emitOpError("requires `Q` to have shape [..., m, ")
           << (getFull() ? "m" : "min(m, n)")
           << "] and the element type of `input`";

  // R is k x n
  SmallVector<int64_t> RShape(batchShape);
  RShape.append({k, n});
  if (getR().getType() != RankedTensorType::get(RShape, elementType))
    return emitOpError("requires `R` to have shape [..., ")
           << (getFull() ? "m" : "min(m, n)")
           << ", n] and the element type of `input`";

  // one status per matrix
  if (getInfo().getType().getShape() != batchShape)
    return emitOpError("requires `info` to have the batch dimensions of "
                       "`input`");

  return success();
}

LogicalResult GeqrfOp::verify() {
  auto inputType = getInput().getType();
  auto batchShape = inputType.getShape().drop_back(2);
  auto m = inputType.getShape().take_back(2)[0];
  auto n = inputType.getShape().take_back(2)[1];

  // R and the reflectors are packed in a matrix like the input
  if (getOutput().getType() != inputType)
    return emitOpError("requires `output` to have the type of `input`");

  // one scalar factor per reflector
  SmallVector<int64_t> tauShape(batchShape);
  tauShape.push_back(std::min(m, n));
  if (getTau().getType() !=
      RankedTensorType::get(tauShape, inputType.getElementType()))
    return emitOpError("requires `tau` to have shape [..., min(m, n)] and the "
                       "element type of `input`");

  // one status per matrix
  if (getInfo().getType().getShape() != batchShape)
    return emitOpError("requires `info` to have the batch dimensions of "
                       "`input`");

  return success();
}

LogicalResult GeqrtOp::verify() {
  auto inputType = getInput().getType();
  auto batchShape = inputType.getShape().drop_back(2);
  auto m = inputType.getShape().take_back(2)[0];
  auto n = inputType.getShape().take_back(2)[1];
  auto k = std::min(m, n);

  // the block size defaults to the number of reflectors
  int64_t nb = k;
  if (auto blocksize = getBlocksizeAttr()) {
    nb = blocksize.getInt();
    if (nb < 1 || (!ShapedType::isDynamic(k) && nb > k))
      return emitOpError("requires `blocksize` to be in [1, min(m, n)]");
  }

  // R and the reflectors are packed in a matrix like the input
  if (getOutput().getType() != inputType)
    return emitOpError("requires `output` to have the type of `input`");

  // the nb x nb triangular factors are stored side by side
  SmallVector<int64_t> TShape(batchShape);
  TShape.append({nb, k});
  if (getT().getType() !=
      RankedTensorType::get(TShape, inputType.getElementType()))
    return emitOpError("requires `T` to have shape [..., blocksize, min(m, n)] "
                       "and the element type of `input`");

  // one status per matrix
  if (getInfo().getType().getShape() != batchShape)
    return emitOpError("requires `info` to have the batch dimensions of "
                       "`input`");

  return success();
}

LogicalResult OrgqrOp::verify() {
  auto inputType = getInput().getType();
  auto tauType = getTau().getType();
  auto m = inputType.getShape().take_back(2)[0];
  auto n = inputType.getShape().take_back(2)[1];

  // one vector of scalar factors per matrix
  if (tauType.getElementType() != inputType.getElementType() ||
      tauType.getRank() != inputType.getRank() - 1 ||
      tauType.getShape().drop_back() != inputType.getShape().drop_back(2))
    return emitOpError("requires `tau` to have shape [..., k] and the element "
                       "type of `input`");
  auto k = tauType.getShape().back(); // num of reflectors

  // orgqr/ungqr require m >= n >= k
  if (!ShapedType::isDynamic(m) && m < n)
    return emitOpError("`enzymexla.lapack.orgqr` requires at least as "
                       "many rows as columns");
  if (!ShapedType::isDynamic(n) && n < k)
    return emitOpError("`enzymexla.lapack.orgqr` requires at most as "
                       "many reflectors as columns");

  // Q overwrites the reflectors
  if (getOutput().getType() != inputType)
    return emitOpError("requires `output` to have the type of `input`");

  return success();
}

LogicalResult OrmqrOp::verify() {
  auto AType = getA().getType();
  auto CType = getC().getType();
  auto elementType = AType.getElementType();
  auto batchShape = AType.getShape().drop_back(2);
  auto m = AType.getShape().take_back(2)[0];
  auto k = AType.getShape().take_back(2)[1]; // num of reflectors

  // a reflector cannot start below the last row
  if (!ShapedType::isDynamic(m) && m < k)
    return emitOpError("requires `A` to have at least as many rows as columns");

  // one scalar factor per reflector
  SmallVector<int64_t> tauShape(batchShape);
  tauShape.push_back(k);
  if (getTau().getType() != RankedTensorType::get(tauShape, elementType))
    return emitOpError("requires `tau` to have the type of `A` without the row "
                       "dimension");

  if (CType.getElementType() != elementType ||
      CType.getShape().drop_back(2) != batchShape)
    return emitOpError("requires `C` to have the element type and batch "
                       "dimensions of `A`");

  // Q is m x m, so it multiplies the rows or the columns of C
  bool isLeft = getSide() == enzymexla::LapackSide::left;
  if (CType.getShape().take_back(2)[isLeft ? 0 : 1] != m)
    return emitOpError("requires the ") << (isLeft ? "rows" : "columns")
                                        << " of `C` to match the rows of `A`";

  // unmqr only accepts 'N' and 'C'
  if (isa<ComplexType>(elementType) &&
      getTranspose() == enzymexla::LapackTranspose::transpose)
    return emitOpError("requires `adjoint` instead of `transpose` for complex "
                       "element types");

  // the product overwrites C
  if (getOutput().getType() != CType)
    return emitOpError("requires `output` to have the type of `C`");

  return success();
}

LogicalResult GemqrtOp::verify() {
  auto VType = getV().getType();
  auto TType = getT().getType();
  auto CType = getC().getType();
  auto elementType = VType.getElementType();
  auto batchShape = VType.getShape().drop_back(2);
  auto m = VType.getShape().take_back(2)[0];
  auto k = VType.getShape().take_back(2)[1]; // num of reflectors
  auto nb = TType.getShape().take_back(2)[0];

  // a reflector cannot start below the last row
  if (!ShapedType::isDynamic(m) && m < k)
    return emitOpError("requires `V` to have at least as many rows as columns");

  // the nb x nb triangular factors are stored side by side
  SmallVector<int64_t> TShape(batchShape);
  TShape.append({nb, k});
  if (TType != RankedTensorType::get(TShape, elementType))
    return emitOpError("requires `T` to have the type of `V`, except for the "
                       "number of rows");

  // a block has between 1 and k reflectors
  if ((nb == 0 && k != 0) || (!ShapedType::isDynamic(k) && nb > k))
    return emitOpError("requires the rows of `T` to be in [1, k], where k is "
                       "the number of columns");

  if (CType.getElementType() != elementType ||
      CType.getShape().drop_back(2) != batchShape)
    return emitOpError("requires `C` to have the element type and batch "
                       "dimensions of `V`");

  // Q is m x m, so it multiplies the rows or the columns of C
  bool isLeft = getSide() == enzymexla::LapackSide::left;
  if (CType.getShape().take_back(2)[isLeft ? 0 : 1] != m)
    return emitOpError("requires the ") << (isLeft ? "rows" : "columns")
                                        << " of `C` to match the rows of `V`";

  // complex gemqrt only accepts 'N' and 'C'
  if (isa<ComplexType>(elementType) &&
      getTranspose() == enzymexla::LapackTranspose::transpose)
    return emitOpError("requires `adjoint` instead of `transpose` for complex "
                       "element types");

  // the product overwrites C
  if (getOutput().getType() != CType)
    return emitOpError("requires `output` to have the type of `C`");

  return success();
}

LogicalResult GetriOp::verify() {
  auto inputType = getInput().getType();
  auto shape = inputType.getShape();

  // only square matrices have an inverse
  if (shape.take_back(2)[0] != shape.take_back(2)[1])
    return emitOpError("requires `input` to be a square matrix");

  // one pivot per row
  if (getIpiv().getType().getShape() != shape.drop_back())
    return emitOpError("requires `ipiv` to have shape [..., n]");

  // the inverse overwrites the factors
  if (getOutput().getType() != inputType)
    return emitOpError("requires `output` to have the type of `input`");

  return success();
}

LogicalResult PotrfOp::verify() {
  auto inputType = getInput().getType();
  auto shape = inputType.getShape();

  // symmetric matrices are square
  if (shape.take_back(2)[0] != shape.take_back(2)[1])
    return emitOpError("requires `input` to be a square matrix");

  // uplo also selects the triangle that holds the factor
  if (getUplo() == enzymexla::LapackUplo::F)
    return emitOpError("requires `uplo` to be `U` or `L`");

  // the factor overwrites the input
  if (getOutput().getType() != inputType)
    return emitOpError("requires `output` to have the type of `input`");

  // one status per matrix
  if (getInfo().getType().getShape() != shape.drop_back(2))
    return emitOpError("requires `info` to have the batch dimensions of "
                       "`input`");

  return success();
}

LogicalResult GeevOp::verify() {
  auto inputType = getInput().getType();
  auto shape = inputType.getShape();

  if (shape.size() < 2 || shape[shape.size() - 1] != shape[shape.size() - 2])
    return emitOpError("requires the input to be a (batch of) square matrices");

  // a real matrix can have complex eigenvalues
  auto elementType = inputType.getElementType();
  auto complexType = dyn_cast<ComplexType>(elementType);
  if (!complexType)
    complexType = ComplexType::get(elementType);

  if (getEigenvalues().getType() !=
      RankedTensorType::get(shape.drop_back(), complexType))
    return emitOpError("requires the eigenvalues to have the complex element "
                       "type and the leading ndim-1 dimensions of the input");

  if (getRightEigenvectors().getType() !=
      RankedTensorType::get(shape, complexType))
    return emitOpError("requires the eigenvectors to have the complex element "
                       "type and the shape of the input");

  if (getInfo().getType().getShape() != shape.drop_back(2))
    return emitOpError(
        "requires `info` to have the batch dimensions of the input");

  return success();
}

LogicalResult SyevdOp::verify() {
  auto shape = getInput().getType().getShape();

  if (shape.size() < 2 || shape[shape.size() - 1] != shape[shape.size() - 2])
    return emitOpError("requires the input to be a (batch of) square matrices");

  if (getEigenvalues().getType().getShape() != shape.drop_back())
    return emitOpError("requires the eigenvalues to have the leading ndim-1 "
                       "dimensions of the input");

  if (getInfo().getType().getShape() != shape.drop_back(2))
    return emitOpError(
        "requires `info` to have the batch dimensions of the input");

  return success();
}

LogicalResult HeevdOp::verify() {
  auto inputType = getInput().getType();
  auto shape = inputType.getShape();

  if (shape.size() < 2 || shape[shape.size() - 1] != shape[shape.size() - 2])
    return emitOpError("requires the input to be a (batch of) square matrices");

  auto realType =
      cast<ComplexType>(inputType.getElementType()).getElementType();
  if (getEigenvalues().getType() !=
      RankedTensorType::get(shape.drop_back(), realType))
    return emitOpError("requires the eigenvalues to have the real element type "
                       "and the leading ndim-1 dimensions of the input");

  if (getInfo().getType().getShape() != shape.drop_back(2))
    return emitOpError(
        "requires `info` to have the batch dimensions of the input");

  return success();
}

LogicalResult TridiagonalSolveOp::verify() {
  auto dlType = getDl().getType();
  auto bType = getB().getType();

  // the three diagonals are padded to the same length
  if (getD().getType() != dlType || getDu().getType() != dlType)
    return emitOpError("requires all diagonals to have the same type");

  // one row of B per equation
  if (dlType.getShape() != bType.getShape().drop_back())
    return emitOpError("requires the leading ndim-1 dimensions of `B` to "
                       "equal the dimensions of the diagonals");

  if (dlType.getElementType() != bType.getElementType())
    return emitOpError("requires the diagonals and `B` to have the same "
                       "element type");

  // the solution overwrites B
  if (getX().getType() != bType)
    return emitOpError("requires the result to have the same type as `B`");

  // one status per system
  if (getInfo().getType().getShape() != bType.getShape().drop_back(2))
    return emitOpError("requires `info` to have the batch dimensions of "
                       "`B`");

  return success();
}

LogicalResult GtsvOp::verify() {
  auto dlType = getDl().getType();
  auto bType = getB().getType();

  // the three diagonals are padded to the same length
  if (getD().getType() != dlType || getDu().getType() != dlType)
    return emitOpError("requires all diagonals to have the same type");

  // one row of B per equation
  if (dlType.getShape() != bType.getShape().drop_back())
    return emitOpError("requires the leading ndim-1 dimensions of `B` to "
                       "equal the dimensions of the diagonals");

  if (dlType.getElementType() != bType.getElementType())
    return emitOpError("requires the diagonals and `B` to have the same "
                       "element type");

  // the solution overwrites B
  if (getX().getType() != bType)
    return emitOpError("requires the result to have the same type as `B`");

  // one status per system
  if (getInfo().getType().getShape() != bType.getShape().drop_back(2))
    return emitOpError("requires `info` to have the batch dimensions of "
                       "`B`");

  return success();
}

namespace {

/// Disables `full` if the thin QR already has the same shapes.
struct DropRedundantFullQR : public OpRewritePattern<QRFactorizationOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QRFactorizationOp op,
                                PatternRewriter &rewriter) const override {
    auto shape = op.getInput().getType().getShape().take_back(2);
    if (!op.getFull() || ShapedType::isDynamicShape(shape))
      return failure();

    // thin Q is m x min(m, n), so it is already m x m if m <= n
    if (shape[0] > shape[1])
      return failure();

    rewriter.modifyOpInPlace(
        op, [&] { op.setFullAttr(rewriter.getBoolAttr(false)); });
    return success();
  }
};

/// Disables `full` if the thin SVD has the same shapes for the used results.
template <typename OpTy>
struct DropRedundantFullSVD : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    auto shape = op.getInput().getType().getShape().take_back(2);
    if (!op.getFull() || ShapedType::isDynamicShape(shape))
      return failure();
    auto m = shape[0];
    auto n = shape[1];

    // thin U is m x min(m, n), so it only differs from the full one if m > n
    if (m > n && !op.getU().use_empty())
      return failure();

    // thin Vt is min(m, n) x n, so it only differs from the full one if m < n
    if (m < n && !op.getVt().use_empty())
      return failure();

    SmallVector<int64_t> UShape(op.getU().getType().getShape());
    UShape.back() = std::min(m, n);
    SmallVector<int64_t> VtShape(op.getVt().getType().getShape());
    VtShape[VtShape.size() - 2] = std::min(m, n);

    // only the type of an unused result can change
    rewriter.modifyOpInPlace(op, [&] {
      op.setFullAttr(rewriter.getBoolAttr(false));
      op.getU().setType(op.getU().getType().clone(UShape));
      op.getVt().setType(op.getVt().getType().clone(VtShape));
    });
    return success();
  }
};

/// Replaces `adjoint` with `transpose` for real element types, where both are
/// the same operation but LAPACK's ?ormqr and ?gemqrt only accept the latter.
template <typename OpTy>
struct RealAdjointToTranspose : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    // conjugation only matters for complex numbers
    if (op.getTranspose() != enzymexla::LapackTranspose::adjoint ||
        isa<ComplexType>(op.getC().getType().getElementType()))
      return failure();

    rewriter.modifyOpInPlace(op, [&] {
      op.setTransposeAttr(enzymexla::LapackTransposeAttr::get(
          op.getContext(), enzymexla::LapackTranspose::transpose));
    });
    return success();
  }
};

/// Disables `compute_uv` if neither `U` nor `Vt` is used.
template <typename OpTy>
struct SkipUnusedSingularVectors : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    // the singular values and info do not depend on U and Vt
    if (!op.getComputeUv() || !op.getU().use_empty() || !op.getVt().use_empty())
      return failure();

    rewriter.modifyOpInPlace(
        op, [&] { op.setComputeUvAttr(rewriter.getBoolAttr(false)); });
    return success();
  }
};

/// Sets `hermitian` if the input is real and guaranteed to be symmetric, and
/// converts the results back to complex.
struct EigOfSymmetricMatrix : public OpRewritePattern<EigOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(EigOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getHermitian())
      return rewriter.notifyMatchFailure(op, "already marked as Hermitian");

    auto input = op.getInput();
    auto inputType = input.getType();
    // a complex matrix with A = A^T is not Hermitian
    if (isa<ComplexType>(inputType.getElementType()))
      return rewriter.notifyMatchFailure(op, "input is complex");

    if (!enzyme::guaranteedSymmetricResult(input, rewriter))
      return rewriter.notifyMatchFailure(
          op, "input is not guaranteed to be symmetric");

    SmallVector<Type> resultTypes = {
        RankedTensorType::get(inputType.getShape().drop_back(),
                              inputType.getElementType()),
        inputType, inputType, op.getInfo().getType()};
    auto eigOp = EigOp::create(rewriter, op.getLoc(), resultTypes, input,
                               /*hermitian=*/true, /*uplo=*/LapackUploAttr());

    Value eigenvalues = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getEigenvalues().getType(),
        eigOp.getEigenvalues());
    Value eigenvectors = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getRightEigenvectors().getType(),
        eigOp.getRightEigenvectors());

    // A = A^H, so its left and right eigenvectors are the same
    rewriter.replaceOp(op, ValueRange{eigenvalues, eigenvectors, eigenvectors,
                                      eigOp.getInfo()});
    return success();
  }
};

/// Replaces `geev` with `syevd` if the input is real and guaranteed to be
/// symmetric.
struct GeevOfSymmetricMatrix : public OpRewritePattern<GeevOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(GeevOp op,
                                PatternRewriter &rewriter) const override {
    auto input = op.getInput();
    auto inputType = input.getType();
    // a complex matrix with A = A^T is not Hermitian
    if (isa<ComplexType>(inputType.getElementType()))
      return rewriter.notifyMatchFailure(op, "input is complex");

    if (!enzyme::guaranteedSymmetricResult(input, rewriter))
      return rewriter.notifyMatchFailure(
          op, "input is not guaranteed to be symmetric");

    SmallVector<Type> resultTypes = {
        RankedTensorType::get(inputType.getShape().drop_back(),
                              inputType.getElementType()),
        inputType, op.getInfo().getType()};
    auto syevdOp = SyevdOp::create(
        rewriter, op.getLoc(), resultTypes, input, LapackUplo::F,
        op.getComputeLeftEigenvectors() || op.getComputeRightEigenvectors());

    Value eigenvalues = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getEigenvalues().getType(),
        syevdOp.getEigenvalues());
    Value eigenvectors = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getRightEigenvectors().getType(),
        syevdOp.getEigenvectors());

    // A = A^T, so its left and right eigenvectors are the same
    rewriter.replaceOp(op, ValueRange{eigenvalues, eigenvectors, eigenvectors,
                                      syevdOp.getInfo()});
    return success();
  }
};

/// Skips the computation of the eigenvectors if they are not used.
template <typename OpTy>
struct SkipUnusedEigenvectors : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (!op.getComputeEigenvectors() || !op.getEigenvectors().use_empty())
      return failure();

    rewriter.modifyOpInPlace(op, [&] {
      op.setComputeEigenvectorsAttr(rewriter.getBoolAttr(false));
    });
    return success();
  }
};

/// Skips the computation of the left and right eigenvectors of `geev` that are
/// not used.
struct SkipUnusedGeevEigenvectors : public OpRewritePattern<GeevOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(GeevOp op,
                                PatternRewriter &rewriter) const override {
    bool skipLeft =
        op.getComputeLeftEigenvectors() && op.getLeftEigenvectors().use_empty();
    bool skipRight = op.getComputeRightEigenvectors() &&
                     op.getRightEigenvectors().use_empty();
    if (!skipLeft && !skipRight)
      return failure();

    rewriter.modifyOpInPlace(op, [&] {
      if (skipLeft)
        op.setComputeLeftEigenvectorsAttr(rewriter.getBoolAttr(false));
      if (skipRight)
        op.setComputeRightEigenvectorsAttr(rewriter.getBoolAttr(false));
    });
    return success();
  }
};

} // namespace

void QRFactorizationOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                    MLIRContext *context) {
  results.add<DropRedundantFullQR>(context);
}

void SVDFactorizationOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                     MLIRContext *context) {
  results.add<DropRedundantFullSVD<SVDFactorizationOp>>(context);
}

void OrmqrOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                          MLIRContext *context) {
  results.add<RealAdjointToTranspose<OrmqrOp>>(context);
}

OpFoldResult OrgqrOp::fold(FoldAdaptor adaptor) {
  // Q has the shape of the input, so it has no elements either
  if (llvm::is_contained(getInput().getType().getShape(), 0))
    return getInput();

  return nullptr;
}

OpFoldResult OrmqrOp::fold(FoldAdaptor adaptor) {
  // A has one column per reflector; without them, Q is the identity
  if (getA().getType().getShape().back() == 0)
    return getC();

  // the product has no elements if C is empty
  if (llvm::is_contained(getC().getType().getShape(), 0))
    return getC();

  return nullptr;
}

void GemqrtOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                           MLIRContext *context) {
  results.add<RealAdjointToTranspose<GemqrtOp>>(context);
}

OpFoldResult GemqrtOp::fold(FoldAdaptor adaptor) {
  // V has one column per reflector; without them, Q is the identity
  if (getV().getType().getShape().back() == 0)
    return getC();

  // the product has no elements if C is empty
  if (llvm::is_contained(getC().getType().getShape(), 0))
    return getC();

  return nullptr;
}

OpFoldResult GetriOp::fold(FoldAdaptor adaptor) {
  // the inverse of an empty matrix is empty
  if (llvm::is_contained(getInput().getType().getShape(), 0))
    return getInput();

  return nullptr;
}

void GesddOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                          MLIRContext *context) {
  results.add<DropRedundantFullSVD<GesddOp>>(context);
  results.add<SkipUnusedSingularVectors<GesddOp>>(context);
}

void GesvdOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                          MLIRContext *context) {
  results.add<DropRedundantFullSVD<GesvdOp>>(context);
  results.add<SkipUnusedSingularVectors<GesvdOp>>(context);
}

void GesvjOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                          MLIRContext *context) {
  results.add<DropRedundantFullSVD<GesvjOp>>(context);
  results.add<SkipUnusedSingularVectors<GesvjOp>>(context);
}

void EigOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                        MLIRContext *context) {
  results.add<EigOfSymmetricMatrix>(context);
}

void GeevOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                         MLIRContext *context) {
  results.add<GeevOfSymmetricMatrix, SkipUnusedGeevEigenvectors>(context);
}

void SyevdOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                          MLIRContext *context) {
  results.add<SkipUnusedEigenvectors<SyevdOp>>(context);
}

void HeevdOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                          MLIRContext *context) {
  results.add<SkipUnusedEigenvectors<HeevdOp>>(context);
}

namespace {

/// Erases a common case of copy ops where a destination value is used only by
/// the copy op, alloc and dealloc ops.
struct EraseTrivialCopyOp : public OpRewritePattern<enzymexla::MemcpyOp> {
  using OpRewritePattern<enzymexla::MemcpyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::MemcpyOp op,
                                PatternRewriter &rewriter) const override {
    Value dest = op.getTarget();
    Operation *destDefOp = dest.getDefiningOp();
    // `dest` must be defined by an op having Allocate memory effect in order to
    // perform the folding.
    if (!destDefOp ||
        !hasSingleEffect<MemoryEffects::Allocate>(destDefOp, dest))
      return failure();
    // We can erase `op` iff `dest` has no other use apart from its
    // use by `op` and dealloc ops.
    if (llvm::any_of(dest.getUsers(), [op, dest](Operation *user) {
          return user != op &&
                 !hasSingleEffect<MemoryEffects::Free>(user, dest);
        }))
      return failure();
    // We can perform the folding if and only if op has a single async
    // dependency and produces an async token as result, or if it does not have
    // any async dependency and does not produce any async token result.
    if (op.getAsyncDependencies().size() > 1 ||
        ((op.getAsyncDependencies().empty() && op.getAsyncToken()) ||
         (!op.getAsyncDependencies().empty() && !op.getAsyncToken())))
      return failure();
    rewriter.replaceOp(op, op.getAsyncDependencies());
    return success();
  }
};

struct CopyWithTypes : public OpRewritePattern<enzymexla::MemcpyOp> {
  using OpRewritePattern<enzymexla::MemcpyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::MemcpyOp op,
                                PatternRewriter &rewriter) const override {
    Value vals[2];
    MemRefType tys[2];
    for (int i = 0; i < 2; i++) {
      auto v = op->getOperand(i);
      if (auto p2m = v.getDefiningOp<enzymexla::Pointer2MemrefOp>()) {
        if (auto m2p =
                p2m.getSource().getDefiningOp<enzymexla::Memref2PointerOp>()) {
          if (p2m.getType().getMemorySpace() ==
              m2p.getSource().getType().getMemorySpace())
            v = m2p.getSource();
        }
      }
      vals[i] = v;
      tys[i] = cast<MemRefType>(v.getType());
    }

    MemRefType finalType = tys[0];

    if (tys[0].getElementType() != tys[1].getElementType()) {
      if (tys[0].getElementType().isInteger(8)) {
        finalType = tys[1];
      } else if (tys[1].getElementType().isInteger(8)) {
        finalType = tys[0];
      } else {
        return failure();
      }
    }

    if (finalType.getElementType() == op.getTarget().getType().getElementType())
      return failure();

    DataLayoutAnalysis dataLayoutAnalysis(op);
    auto &dataLayout = dataLayoutAnalysis.getAtOrAbove(op);
    int64_t elNum =
        dataLayout.getTypeSize(op.getTarget().getType().getElementType());

    Value sz = op.getSize();
    APInt copySize;
    if (matchPattern(sz, m_ConstantInt(&copySize))) {
      elNum *= (copySize.getSExtValue());
    } else {
      size_t num = 1;
      size_t den = 1;
      Value op = sz;
      while (true) {
        if (auto icast = op.getDefiningOp<arith::IndexCastOp>()) {
          op = icast.getOperand();
          continue;
        }
        if (auto icast = op.getDefiningOp<arith::IndexCastUIOp>()) {
          op = icast.getOperand();
          continue;
        }
        if (auto shr = op.getDefiningOp<arith::ShRSIOp>()) {
          if (auto cst = getConstant(shr.getRhs())) {
            auto val = 1ULL << *cst;
            if (num % val == 0) {
              num /= val;
              op = shr.getLhs();
              continue;
            } else if (val != 0 && val % num == 0) {
              den *= (val / num);
              num = 1;
              op = shr.getLhs();
              continue;
            }
          }
        }
        if (auto shr = op.getDefiningOp<arith::ShRUIOp>()) {
          if (auto cst = getConstant(shr.getRhs())) {
            auto val = 1ULL << *cst;
            if (num % val == 0) {
              num /= val;
              op = shr.getLhs();
              continue;
            } else if (val != 0 && val % num == 0) {
              den *= (val / num);
              num = 1;
              op = shr.getLhs();
              continue;
            }
          }
        }
        if (auto shl = op.getDefiningOp<arith::ShLIOp>()) {
          if (auto cst = getConstant(shl.getRhs())) {
            auto val = 1ULL << *cst;
            if (den % val == 0) {
              den /= val;
              op = shl.getLhs();
              continue;
            } else if (val != 0 && val % den == 0) {
              num *= (val / den);
              den = 1;
              op = shl.getLhs();
              continue;
            }
          }
        }
        LLVM_DEBUG(llvm::dbgs() << "could not deduce size of copy due to " << op
                                << " num=" << num << " den=" << den << "\n");
        break;
      }
      assert(den == 1);
      if (den == 1) {
        elNum *= num;
      } else {
        return failure();
      }
    }

    auto newElSize = dataLayout.getTypeSize(finalType.getElementType());

    int64_t newElnum = elNum / newElSize;
    if (newElSize * newElnum != elNum) {
      LLVM_DEBUG(llvm::dbgs()
                 << "non divisible size: newElSize " << newElSize << " elNum "
                 << elNum << " newElnum: " << newElnum << "\n");
      return failure();
    }

    SmallVector<int64_t, 1> sizes = {newElnum};
    for (int i = 0; i < 2; i++) {
      auto MT = cast<MemRefType>(vals[i].getType());
      if (MT.getElementType() == finalType.getElementType())
        continue;
      vals[i] = enzymexla::Memref2PointerOp::create(
          rewriter, op.getLoc(),
          LLVM::LLVMPointerType::get(vals[i].getContext(),
                                     MT.getMemorySpaceAsInt()),
          vals[i]);
      auto shape2 = llvm::to_vector(MT.getShape());
      if (shape2.size() > 0)
        shape2[shape2.size() - 1] = ShapedType::kDynamic;
      vals[i] = enzymexla::Pointer2MemrefOp::create(
          rewriter, op.getLoc(),
          MemRefType::get(shape2, finalType.getElementType(), MT.getLayout(),
                          MT.getMemorySpace()),
          vals[i]);
    }

    rewriter.modifyOpInPlace(op, [&]() {
      op.getTargetMutable().set(vals[0]);
      op.getSourceMutable().set(vals[1]);
    });
    return success();
  }
};

struct Memcpy2DOpToMemcpyOp : public OpRewritePattern<enzymexla::Memcpy2DOp> {
  using OpRewritePattern<enzymexla::Memcpy2DOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::Memcpy2DOp op,
                                PatternRewriter &rewriter) const override {
    Value dpitch = op.getDpitch();
    Value spitch = op.getSpitch();
    Value width = op.getWidth();
    Value height = op.getHeight();

    APInt dpitchConst, spitchConst, widthConst, heightConst;
    bool dpitchIsConst = matchPattern(dpitch, m_ConstantInt(&dpitchConst));
    bool spitchIsConst = matchPattern(spitch, m_ConstantInt(&spitchConst));
    bool widthIsConst = matchPattern(width, m_ConstantInt(&widthConst));
    bool heightIsConst = matchPattern(height, m_ConstantInt(&heightConst));

    bool canSimplify = false;
    Value totalSize = nullptr;

    if (heightIsConst && heightConst.getSExtValue() == 1) {
      canSimplify = true;
      totalSize = width;
    } else if (dpitchIsConst && spitchIsConst && widthIsConst) {
      if (dpitchConst == widthConst && spitchConst == widthConst) {
        canSimplify = true;
        if (heightIsConst) {
          int64_t totalSizeBytes =
              widthConst.getSExtValue() * heightConst.getSExtValue();
          totalSize = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                                     totalSizeBytes);
        } else {
          totalSize =
              arith::MulIOp::create(rewriter, op.getLoc(), width, height);
        }
      }
    }

    if (!canSimplify)
      return failure();

    enzymexla::MemcpyOp::create(rewriter, op.getLoc(), (mlir::Type) nullptr,
                                op.getAsyncDependencies(), op.getTarget(),
                                op.getSource(), totalSize);

    rewriter.eraseOp(op);
    return success();
  }
};

} // end anonymous namespace

void enzymexla::MemcpyOp::getCanonicalizationPatterns(
    RewritePatternSet &results, MLIRContext *context) {
  results.add<EraseTrivialCopyOp, CopyWithTypes>(context);
}

void enzymexla::Memcpy2DOp::getCanonicalizationPatterns(
    RewritePatternSet &results, MLIRContext *context) {
  results.add<Memcpy2DOpToMemcpyOp>(context);
}

LogicalResult
enzymexla::MemcpyOp::fold(FoldAdaptor adaptor,
                          SmallVectorImpl<::mlir::OpFoldResult> &results) {
  return memref::foldMemRefCast(*this);
}

using namespace mlir::enzyme;
llvm::cl::opt<bool> BarrierOpt("barrier-opt", llvm::cl::init(true),
                               llvm::cl::desc("Optimize barriers"));

// Whether every thread runs `ifOp`'s body, i.e. the condition selects no subset
// of them. `threadIVs` are the indices the barrier synchronises over, which
// name the parallel whose iterations are the threads.
static bool selectsAllThreads(Operation *ifOp, ValueRange threadIVs) {
  // Synchronising over no index at all: there is no dimension for the
  // condition to vary along, so no subset for it to select.
  if (threadIVs.empty())
    return true;
  Operation *par =
      cast<BlockArgument>(threadIVs.front()).getOwner()->getParentOp();

  SmallVector<Value> worklist;
  if (auto scfIf = dyn_cast<scf::IfOp>(ifOp))
    worklist.push_back(scfIf.getCondition());
  else if (auto affIf = dyn_cast<affine::AffineIfOp>(ifOp))
    worklist.append(affIf.getOperands().begin(), affIf.getOperands().end());
  else
    return false;

  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (llvm::is_contained(threadIVs, v))
      return false;

    Operation *owner = isa<BlockArgument>(v)
                           ? cast<BlockArgument>(v).getOwner()->getParentOp()
                           : v.getDefiningOp();
    // Anything from outside the thread parallel holds the same value in every
    // thread, whatever computed it.
    if (!owner || !par->isAncestor(owner))
      continue;
    // Inside it, a block argument is something like a serial loop's index,
    // whose value can differ per thread however its bounds were written.
    if (isa<BlockArgument>(v))
      return false;
    Operation *def = v.getDefiningOp();
    if (def->getNumRegions() != 0)
      return false;
    worklist.append(def->getOperands().begin(), def->getOperands().end());
  }
  return true;
}

static bool anyBarrierWithin(Operation *op, BarrierOp except) {
  bool found = false;
  op->walk([&](BarrierOp other) {
    if (other != except)
      found = true;
  });
  return found;
}

static bool containsBarrier(Operation *op) {
  bool found = false;
  op->walk([&](BarrierOp) { found = true; });
  return found;
}

// Whether a thread can reach a barrier past `op`. Not just the operations
// beside it: what encloses `op` may end before the thread does, and a region
// that runs more than once puts its own earlier operations after this one too.
static bool anyBarrierAfter(Operation *op) {
  for (Operation *it = op->getNextNode(); it != nullptr; it = it->getNextNode())
    if (containsBarrier(it))
      return true;

  Operation *parent = op->getParentOp();
  if (!parent)
    return false;
  // The thread parallel is where one thread's execution ends.
  if (isa<scf::ParallelOp, affine::AffineParallelOp>(parent))
    return false;
  if (!isa<scf::IfOp, affine::AffineIfOp, memref::AllocaScopeOp>(parent) &&
      containsBarrier(parent))
    return true;
  return anyBarrierAfter(parent);
}

class BarrierHoist final : public OpRewritePattern<BarrierOp> {
public:
  using OpRewritePattern<BarrierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(BarrierOp barrier,
                                PatternRewriter &rewriter) const override {
    if (!BarrierOpt)
      return failure();
    if (isa<scf::IfOp, affine::AffineIfOp>(barrier->getParentOp())) {
      // Moving a barrier across a conditional changes who runs it: inside only
      // the threads taking the branch do, outside every thread does. That is a
      // rewrite only where the branch is taken uniformly across the block, and
      // a condition any thread index reaches is not. CUDA's `if (k >= N)
      // return;` reads a thread index, and lifting one of the body's barriers
      // out of it leaves the threads that skipped the body waiting at a barrier
      // their block-mates never arrive at.
      Operation *ifOp = barrier->getParentOp();
      // Lifting a barrier out of a branch only some threads take makes every
      // thread run it. That is a rewrite where the branch selects no subset of
      // the threads, or -- moving it past the branch -- where nothing beyond
      // holds a barrier for the threads that skipped to run instead.
      bool allThreads = selectsAllThreads(ifOp, barrier.getOperands());

      bool below = true;
      for (Operation *it = barrier->getNextNode(); it != nullptr;
           it = it->getNextNode()) {
        if (!isReadNone(it)) {
          below = false;
          break;
        }
      }
      // A barrier left behind in the branch is the other half of the same
      // split: the threads that skipped it wait out here, the ones that took
      // it wait in there.
      if (below && (allThreads || (!anyBarrierAfter(ifOp) &&
                                   !anyBarrierWithin(ifOp, barrier)))) {
        rewriter.setInsertionPoint(barrier->getParentOp()->getNextNode());
        BarrierOp::create(rewriter, barrier.getLoc(), barrier.getOperands());
        rewriter.eraseOp(barrier);
        return success();
      }
      bool above = true;
      for (Operation *it = barrier->getPrevNode(); it != nullptr;
           it = it->getPrevNode()) {
        if (!isReadNone(it)) {
          above = false;
          break;
        }
      }
      if (above && allThreads) {
        rewriter.setInsertionPoint(barrier->getParentOp());
        BarrierOp::create(rewriter, barrier.getLoc(), barrier.getOperands());
        rewriter.eraseOp(barrier);
        return success();
      }
    }
    // Move barrier into after region and after loop, if possible
    if (auto whileOp = dyn_cast<scf::WhileOp>(barrier->getParentOp())) {
      if (barrier->getParentRegion() == &whileOp.getBefore()) {
        auto cond = whileOp.getBefore().front().getTerminator();

        bool above = true;
        for (Operation *it = cond; it != nullptr; it = it->getPrevNode()) {
          if (it == barrier)
            break;
          if (!isReadNone(it)) {
            above = false;
            break;
          }
        }
        if (above) {
          rewriter.setInsertionPointToStart(&whileOp.getAfter().front());
          BarrierOp::create(rewriter, barrier.getLoc(), barrier.getOperands());
          rewriter.setInsertionPoint(whileOp->getNextNode());
          BarrierOp::create(rewriter, barrier.getLoc(), barrier.getOperands());
          rewriter.eraseOp(barrier);
          return success();
        }
      }
    }
    return failure();
  }
};

void BarrierOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {

  // If this doesn't synchronize any values, it has no effects.
  if (llvm::all_of(getOperands(), [](Value v) {
        IntegerAttr constValue;
        return matchPattern(v, m_Constant(&constValue));
      }))
    return;

  Operation *op = getOperation();

  if (!getEffectsBefore(op, effects, /*stopAtBarrier*/ true))
    return;

  if (!getEffectsAfter(op, effects, /*stopAtBarrier*/ true))
    return;
}

void BarrierOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  results.insert<BarrierHoist>(context);
  // results.insert<BarrierHoist, BarrierElim</*TopLevelOnly*/ false>>(context);
}

void GPUWrapperOp::build(OpBuilder &builder, OperationState &result,
                         ValueRange blockSizes) {
  result.addTypes(builder.getIndexType());
  result.addOperands(blockSizes);
  OpBuilder::InsertionGuard g(builder);
  Region *bodyRegion = result.addRegion();
  builder.createBlock(bodyRegion);
  GPUWrapperOp::ensureTerminator(*bodyRegion, builder, result.location);
}

void GPUWrapperOp::build(OpBuilder &builder, OperationState &result) {
  result.addTypes(builder.getIndexType());
  OpBuilder::InsertionGuard g(builder);
  Region *bodyRegion = result.addRegion();
  builder.createBlock(bodyRegion);
  GPUWrapperOp::ensureTerminator(*bodyRegion, builder, result.location);
}

void GPUWrapperOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  // If the predecessor is the GPUWrapperOp, branch into the body.
  if (point.isParent()) {
    regions.push_back(RegionSuccessor(&getRegion()));
    return;
  }

  // Otherwise, the region branches back to the parent operation.
  regions.push_back(RegionSuccessor(getOperation()));
}

ValueRange GPUWrapperOp::getSuccessorInputs(RegionSuccessor successor) {
  return ValueRange();
}

LogicalResult fixupGetFunc(LLVM::CallOp op, OpBuilder &rewriter,
                           SmallVectorImpl<Value> &vals) {
  if (op.getCallee())
    return failure();

  Value pval = op.getOperand(0);

  auto FT = op.getCalleeFunctionType();

  if (FT.isVarArg())
    return failure();

  while (true) {
    if (auto bc = pval.getDefiningOp<LLVM::BitcastOp>())
      pval = bc.getOperand();
    else if (auto mt = pval.getDefiningOp<Memref2PointerOp>())
      pval = mt.getOperand();
    else if (auto mt = pval.getDefiningOp<Pointer2MemrefOp>())
      pval = mt.getOperand();
    else
      break;
  }

  return failure();
#if 0
  auto gfn = pval.getDefiningOp<GetFuncOp>();
  if (!gfn)
    return failure();

  LLVM::LLVMFunctionType FT2;
  if (auto fn =
          gfn->getParentOfType<ModuleOp>().lookupSymbol(gfn.getNameAttr())) {
    if (auto funcOp = dyn_cast<LLVM::LLVMFuncOp>(fn))
      FT2 = funcOp.getFunctionType();
    else if (auto funcOp = dyn_cast<func::FuncOp>(fn))
      FT2 = LLVM::LLVMFunctionType::get(
          rewriter.getContext(),
          op.getResultTypes().empty()
              ? LLVM::LLVMVoidType::get(rewriter.getContext())
              : funcOp.getResultTypes().front(),
          funcOp.getArgumentTypes(), /*isVarArg=*/false);
    else
      return failure();
  } else {
    return failure();
  }

  if (FT2.getParams().size() != FT.getParams().size())
    return failure();

  SmallVector<Value> args(op.getArgOperands());
  for (unsigned i = 0; i < args.size(); i++) {
    if (FT2.getParams()[i] != args[i].getType()) {
      if (!FT2.getParams()[i].isa<MemRefType>() ||
          !args[i].getType().isa<LLVM::LLVMPointerType>())
        return failure();
      args[i] = polygeist::Pointer2MemrefOp::create(rewriter, 
          op.getLoc(), FT2.getParams()[i], args[i]);
    }
  }

  if (op.getResultTypes().size() &&
      (!op.getResultTypes()[0].isa<LLVM::LLVMPointerType>() ||
       !FT2.getReturnType().isa<MemRefType>()))
    return failure();

  auto res = func::CallOp::create(rewriter, op.getLoc(), gfn.getNameAttr(),
                                       op.getResultTypes(), args)
                 .getResults();
  for (Value r : res) {
    if (r.getType() != FT.getReturnType())
      r = polygeist::Memref2PointerOp::create(rewriter, op.getLoc(),
                                                       FT.getReturnType(), r);
    vals.push_back(r);
  }
  return success();
#endif
}

struct NoopResource : public SideEffects::Resource::Base<NoopResource> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NoopResource)

  StringRef getName() const final { return "<NoopResource>"; }
};

void NoopOp::build(OpBuilder &builder, OperationState &result,
                   ValueRange indices) {
  result.addOperands(indices);
}

void NoopOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  // TODO CHECK is it okay to ::get() a new resource every time?
  SideEffects::Resource *resource = NoopResource::get();
  MemoryEffects::Effect *effect =
      MemoryEffects::Effect::get<MemoryEffects::Write>();
  effects.emplace_back(effect, resource);
}

void GPUErrorOp::build(OpBuilder &builder, OperationState &result) {
  result.addTypes(builder.getIndexType());
  OpBuilder::InsertionGuard g(builder);
  Region *bodyRegion = result.addRegion();
  builder.createBlock(bodyRegion);
  GPUErrorOp::ensureTerminator(*bodyRegion, builder, result.location);
}

LogicalResult TempAllocOp::verify() {
  if (!isPrivate())
    return emitOpError("requires private visibility");
  auto type = getType();
  if (!type.hasStaticShape())
    return emitOpError("requires a static shape");
  if (!type.getLayout().isIdentity())
    return emitOpError("requires an identity layout");
  auto space = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
  if (!space || space.getInt() != 1)
    return emitOpError("requires device memory space 1");
  return success();
}

LogicalResult
GetGlobalTempOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto allocation =
      symbolTable.lookupNearestSymbolFrom<TempAllocOp>(*this, getNameAttr());
  if (!allocation)
    return emitOpError("'")
           << getName() << "' does not reference a temp_alloc declaration";
  if (allocation.getType() != getResult().getType())
    return emitOpError("result type does not match the temp_alloc type ")
           << allocation.getType();
  return success();
}

LogicalResult
XLAWrapperOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  // TODO: Verify that the result type is same as the type of the referenced
  // func.func op.
  auto global = symbolTable.lookupNearestSymbolFrom<FunctionOpInterface>(
      *this, getFnAttr());
  if (!global)
    return emitOpError("'")
           << getFn() << "' does not reference a valid global funcOp";

  return success();
}

void XLAWrapperOp::setCalleeFromCallable(CallInterfaceCallable callee) {
  setFnAttr(cast<SymbolRefAttr>(callee));
}

CallInterfaceCallable XLAWrapperOp::getCallableForCallee() { return getFn(); }

MutableOperandRange XLAWrapperOp::getArgOperandsMutable() {
  return getInputsMutable();
}

Operation::operand_range XLAWrapperOp::getArgOperands() { return getInputs(); }

void XLAWrapperOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Read>());
  effects.emplace_back(MemoryEffects::Effect::get<MemoryEffects::Write>());
}

static bool hasXLAWrapperSignature(XLAWrapperOp wrapper,
                                   FunctionOpInterface function) {
  int64_t numSpecialized = wrapper.getNumSpecialized();
  if (numSpecialized < 0 ||
      numSpecialized > static_cast<int64_t>(wrapper.getInputs().size()))
    return false;
  unsigned numBuffers = wrapper.getInputs().size() - numSpecialized;
  return function.getNumArguments() == wrapper.getInputs().size() &&
         function.getNumResults() == numBuffers &&
         function.getArgumentTypes().take_front(numBuffers) ==
             function.getResultTypes() &&
         (!wrapper.getArgAttrsAttr() ||
          wrapper.getArgAttrsAttr().size() == wrapper.getInputs().size()) &&
         (!wrapper.getResAttrsAttr() ||
          wrapper.getResAttrsAttr().size() == numBuffers);
}

static ArrayAttr removeWrapperAttrs(ArrayAttr attributes,
                                    const llvm::BitVector &removed) {
  SmallVector<Attribute> remaining;
  for (auto [index, attribute] : llvm::enumerate(attributes))
    if (!removed.test(index))
      remaining.push_back(attribute);
  return ArrayAttr::get(attributes.getContext(), remaining);
}

static void removeWrapperInputs(XLAWrapperOp wrapper,
                                const llvm::BitVector &arguments,
                                const llvm::BitVector &results) {
  if (auto attributes = wrapper.getArgAttrsAttr())
    wrapper.setArgAttrsAttr(removeWrapperAttrs(attributes, arguments));
  if (auto attributes = wrapper.getResAttrsAttr())
    wrapper.setResAttrsAttr(removeWrapperAttrs(attributes, results));
  unsigned numSpecialized =
      wrapper.getNumSpecialized() - (arguments.count() - results.count());
  wrapper->eraseOperands(arguments);
  wrapper.setNumSpecialized(numSpecialized);
}

/// Remove a buffer slot if the function only returns its input unchanged.
/// Remove a specialized scalar input if the function does not use it.
/// Change a private function in place if every use supports the rewrite.
/// Otherwise, use one clone for compatible wrappers and keep other calls.
class RemoveUnusedXLAWrapperInputs final
    : public OpRewritePattern<XLAWrapperOp> {
public:
  using OpRewritePattern<XLAWrapperOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(XLAWrapperOp op,
                                PatternRewriter &rewriter) const override {
    auto function = dyn_cast_or_null<FunctionOpInterface>(
        SymbolTable::lookupNearestSymbolFrom(op, op.getFnAttr()));
    if (!function || !function.getFunctionBody().hasOneBlock() ||
        !hasXLAWrapperSignature(op, function))
      return failure();

    // Keep relative symbol references in the cloned body in the same scope.
    Operation *scope = SymbolTable::getNearestSymbolTable(op);
    if (function->getParentOp() != scope)
      return failure();

    Block &body = function.getFunctionBody().front();
    Operation *returnOp = body.getTerminator();
    unsigned numBuffers = function.getNumResults();
    if (!returnOp->hasTrait<OpTrait::ReturnLike>() ||
        returnOp->getNumOperands() != numBuffers)
      return failure();

    llvm::BitVector unusedArguments(function.getNumArguments());
    llvm::BitVector unusedResults(numBuffers);
    for (BlockArgument argument : body.getArguments()) {
      unsigned index = argument.getArgNumber();
      if (index < numBuffers) {
        if (argument.hasOneUse() && returnOp->getOperand(index) == argument) {
          unusedArguments.set(index);
          unusedResults.set(index);
        }
      } else if (argument.use_empty()) {
        unusedArguments.set(index);
      }
    }
    if (unusedArguments.none())
      return failure();

    Type withoutArguments = function.getTypeWithoutArgs(unusedArguments);
    Type type =
        function.getTypeWithoutArgsAndResults(unusedArguments, unusedResults);
    if (!withoutArguments || !type)
      return failure();

    llvm::SmallSetVector<Operation *, 4> callers;
    callers.insert(op);
    auto uses = SymbolTable::getSymbolUses(function.getOperation(), scope);
    bool modifyInPlace =
        uses.has_value() && SymbolTable::getSymbolVisibility(function) ==
                                SymbolTable::Visibility::Private;
    if (uses) {
      for (const auto &use : *uses) {
        auto wrapper = dyn_cast<XLAWrapperOp>(use.getUser());
        if (wrapper && wrapper.getFnAttr() == op.getFnAttr() &&
            hasXLAWrapperSignature(wrapper, function) &&
            SymbolTable::getNearestSymbolTable(wrapper) == scope)
          callers.insert(wrapper);
        else
          modifyInPlace = false;
      }
    }

    FunctionOpInterface specialized = function;
    std::string name = function.getName().str();
    if (!modifyInPlace) {
      SymbolTable symbols(scope);
      std::string stem = (function.getName() + "_without_unused").str();
      name = stem;
      for (unsigned suffix = 0; symbols.lookup(name); ++suffix)
        name = stem + "_" + std::to_string(suffix);

      Operation *clone = function->clone();
      specialized = cast<FunctionOpInterface>(clone);
      SymbolTable::setSymbolName(clone, name);
      SymbolTable::setSymbolVisibility(clone, SymbolTable::Visibility::Private);
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(function);
      rewriter.insert(clone);
    }

    rewriter.startOpModification(specialized);
    Operation *specializedReturn =
        specialized.getFunctionBody().front().getTerminator();
    rewriter.startOpModification(specializedReturn);
    specializedReturn->eraseOperands(unusedResults);
    function_interface_impl::eraseFunctionArguments(
        specialized, unusedArguments, withoutArguments);
    function_interface_impl::eraseFunctionResults(specialized, unusedResults,
                                                  type);
    rewriter.finalizeOpModification(specializedReturn);
    rewriter.finalizeOpModification(specialized);

    for (Operation *caller : callers) {
      auto wrapper = cast<XLAWrapperOp>(caller);
      rewriter.startOpModification(wrapper);
      removeWrapperInputs(wrapper, unusedArguments, unusedResults);
      wrapper.setFnAttr(FlatSymbolRefAttr::get(op.getContext(), name));
      rewriter.finalizeOpModification(wrapper);
    }
    return success();
  }
};

/// Merge equal buffer inputs only when their returned values and attributes
/// also agree. Merge equal specialized scalar inputs if their attributes agree.
/// Clone the function because other calls can pass distinct inputs.
class DeduplicateXLAWrapperInputs final
    : public OpRewritePattern<XLAWrapperOp> {
  static Value canonicalResult(Value result, Block &body,
                               ArrayRef<unsigned> representatives) {
    if (auto argument = dyn_cast<BlockArgument>(result);
        argument && argument.getOwner() == &body)
      return body.getArgument(representatives[argument.getArgNumber()]);
    return result;
  }

  static bool sameAttributes(ArrayAttr attributes, unsigned first,
                             unsigned second) {
    return !attributes || attributes[first] == attributes[second];
  }

public:
  using OpRewritePattern<XLAWrapperOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(XLAWrapperOp op,
                                PatternRewriter &rewriter) const override {
    auto function = dyn_cast_or_null<FunctionOpInterface>(
        SymbolTable::lookupNearestSymbolFrom(op, op.getFnAttr()));
    if (!function || !function.getFunctionBody().hasOneBlock() ||
        !hasXLAWrapperSignature(op, function))
      return failure();

    Operation *scope = SymbolTable::getNearestSymbolTable(op);
    if (function->getParentOp() != scope)
      return failure();

    Block &body = function.getFunctionBody().front();
    Operation *returnOp = body.getTerminator();
    unsigned numBuffers = function.getNumResults();
    if (!returnOp->hasTrait<OpTrait::ReturnLike>() ||
        returnOp->getNumOperands() != numBuffers)
      return failure();

    DenseMap<Value, unsigned> identities;
    SmallVector<unsigned> representatives;
    llvm::BitVector duplicateArguments(function.getNumArguments());
    llvm::BitVector duplicateResults(numBuffers);
    for (auto [index, input] : llvm::enumerate(op.getInputs())) {
      bool isBuffer = index < numBuffers;
      // Match scalars by SSA value. Keep buffer addresses separate.
      if (index == numBuffers)
        identities.clear();
      Value identity =
          isBuffer
              ? enzyme::oputils::getBaseObject(input, /*offsetAllowed=*/false)
              : input;
      auto [entry, inserted] = identities.try_emplace(identity, index);
      unsigned representative = entry->second;
      representatives.push_back(index);
      if (inserted)
        continue;
      if (input.getType() != op.getInputs()[representative].getType() ||
          function.getArgumentTypes()[index] !=
              function.getArgumentTypes()[representative] ||
          !sameAttributes(op.getArgAttrsAttr(), index, representative) ||
          !sameAttributes(function.getAllArgAttrs(), index, representative)) {
        if (isBuffer)
          return failure();
        continue;
      }
      if (isBuffer &&
          (!sameAttributes(op.getResAttrsAttr(), index, representative) ||
           !sameAttributes(function.getAllResultAttrs(), index,
                           representative)))
        return failure();
      representatives.back() = representative;
      duplicateArguments.set(index);
      if (isBuffer)
        duplicateResults.set(index);
    }
    if (duplicateArguments.none())
      return failure();

    for (auto [index, representative] :
         llvm::enumerate(ArrayRef(representatives).take_front(numBuffers)))
      if (canonicalResult(returnOp->getOperand(index), body, representatives) !=
          canonicalResult(returnOp->getOperand(representative), body,
                          representatives))
        return failure();

    Type withoutArguments = function.getTypeWithoutArgs(duplicateArguments);
    Type type = function.getTypeWithoutArgsAndResults(duplicateArguments,
                                                      duplicateResults);
    if (!withoutArguments || !type)
      return failure();

    SymbolTable symbols(scope);
    std::string stem = (function.getName() + "_without_duplicates").str();
    std::string name = stem;
    for (unsigned suffix = 0; symbols.lookup(name); ++suffix)
      name = stem + "_" + std::to_string(suffix);

    Operation *clone = function->clone();
    auto specialized = cast<FunctionOpInterface>(clone);
    Block &specializedBody = specialized.getFunctionBody().front();
    for (auto [index, representative] : llvm::enumerate(representatives))
      if (duplicateArguments.test(index))
        specializedBody.getArgument(index).replaceAllUsesWith(
            specializedBody.getArgument(representative));
    specializedBody.getTerminator()->eraseOperands(duplicateResults);
    function_interface_impl::eraseFunctionArguments(
        specialized, duplicateArguments, withoutArguments);
    function_interface_impl::eraseFunctionResults(specialized, duplicateResults,
                                                  type);
    SymbolTable::setSymbolName(clone, name);
    SymbolTable::setSymbolVisibility(clone, SymbolTable::Visibility::Private);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(function);
      rewriter.insert(clone);
    }

    rewriter.startOpModification(op);
    removeWrapperInputs(op, duplicateArguments, duplicateResults);
    op.setFnAttr(FlatSymbolRefAttr::get(op.getContext(), name));
    rewriter.finalizeOpModification(op);
    return success();
  }
};

void XLAWrapperOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                               MLIRContext *context) {
  results.insert<RemoveUnusedXLAWrapperInputs, DeduplicateXLAWrapperInputs>(
      context);
}

//===----------------------------------------------------------------------===//
// AlternativesOp
//===----------------------------------------------------------------------===//

void AlternativesOp::build(OpBuilder &builder, OperationState &result,
                           int regionNum) {
  OpBuilder::InsertionGuard g(builder);
  for (int i = 0; i < regionNum; i++) {
    Region *bodyRegion = result.addRegion();
    Block *block = builder.createBlock(bodyRegion);
    builder.setInsertionPointToEnd(block);
    PolygeistYieldOp::create(builder, result.location);
  }
}

class HoistSingleAlternative final : public OpRewritePattern<AlternativesOp> {
public:
  using OpRewritePattern<AlternativesOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AlternativesOp aop,
                                PatternRewriter &rewriter) const override {
    assert(aop->getNumRegions() > 0);
    if (aop->getNumRegions() > 1) {
      return failure();
    }
    auto block = &*aop->getRegions()[0].begin();
    rewriter.eraseOp(block->getTerminator());
    rewriter.inlineBlockBefore(block, aop);
    rewriter.eraseOp(aop);
    return success();
  }
};

class FlattenAlternatives final : public OpRewritePattern<AlternativesOp> {
public:
  using OpRewritePattern<AlternativesOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AlternativesOp aop,
                                PatternRewriter &rewriter) const override {
    // Ignore nested alternatives ops
    if (aop->getParentOfType<AlternativesOp>())
      return failure();

    AlternativesOp innerAop = nullptr;
    unsigned regionId = 0;
    for (auto &region : aop->getRegions()) {
      for (auto &op : region.getOps()) {
        if (auto aop = dyn_cast<AlternativesOp>(&op)) {
          innerAop = aop;
          break;
        }
      }
      if (innerAop)
        break;
      regionId++;
    }
    if (!innerAop)
      return failure();

    // TODO use block insertion etc for better performance
    auto newAop = enzymexla::AlternativesOp::create(
        rewriter, aop->getLoc(),
        innerAop->getNumRegions() + aop->getNumRegions() - 1);
    newAop->setAttrs(aop->getAttrs());
    auto outerDescs = aop->getAttrOfType<ArrayAttr>("alternatives.descs");
    auto innerDescs = innerAop->getAttrOfType<ArrayAttr>("alternatives.descs");
    std::vector<Attribute> configs;
    unsigned curRegion = 0;
    for (; curRegion < innerAop->getNumRegions(); curRegion++) {
      IRMapping mapping;
      auto block = &*newAop->getRegion(curRegion).begin();
      rewriter.setInsertionPointToStart(block);
      for (auto &op : *innerAop->getBlock()) {
        if (&op == innerAop.getOperation()) {
          for (auto &op : innerAop->getRegion(curRegion).getOps())
            if (!isa<PolygeistYieldOp>(&op))
              rewriter.clone(op, mapping);
        } else {
          if (!isa<PolygeistYieldOp>(&op))
            rewriter.clone(op, mapping);
        }
      }
      configs.push_back(rewriter.getStringAttr(
          cast<StringAttr>(outerDescs[regionId]).str() +
          cast<StringAttr>(innerDescs[curRegion]).str()));
    }

    unsigned oldRegion = 0;
    for (; oldRegion < aop->getNumRegions(); oldRegion++) {
      auto &srcRegion = aop->getRegion(oldRegion);
      if (innerAop->getBlock()->getParent() == &srcRegion) {
        assert(oldRegion == regionId);
        continue;
      }
      auto block = &*newAop->getRegion(curRegion).begin();
      rewriter.setInsertionPointToStart(block);
      IRMapping mapping;
      for (auto &op : srcRegion.getOps())
        if (!isa<PolygeistYieldOp>(&op))
          rewriter.clone(op, mapping);
      configs.push_back(rewriter.getStringAttr(
          cast<StringAttr>(outerDescs[oldRegion]).str()));
      curRegion++;
    }
    newAop->setAttr("alternatives.descs", rewriter.getArrayAttr(configs));

    rewriter.eraseOp(aop);

    return success();
  }
};

void AlternativesOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                 MLIRContext *context) {
  results.insert<HoistSingleAlternative, FlattenAlternatives>(context);
}

/// Replace cast(subindex(x, InterimType), FinalType) with subindex(x,
/// FinalType)
class CastOfSubIndex final : public OpRewritePattern<memref::CastOp> {
public:
  using OpRewritePattern<memref::CastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CastOp castOp,
                                PatternRewriter &rewriter) const override {
    auto subindexOp = castOp.getSource().getDefiningOp<SubIndexOp>();
    if (!subindexOp)
      return failure();

    if (cast<MemRefType>(castOp.getType()).getShape().size() !=
        cast<MemRefType>(subindexOp.getType()).getShape().size())
      return failure();
    if (cast<MemRefType>(castOp.getType()).getElementType() !=
        cast<MemRefType>(subindexOp.getResult().getType()).getElementType())
      return failure();

    rewriter.replaceOpWithNewOp<SubIndexOp>(castOp, castOp.getType(),
                                            subindexOp.getSource(),
                                            subindexOp.getIndex());
    return success();
  }
};

// Replace subindex(subindex(x)) with subindex(x) with appropriate
// indexing.
class SubIndex2 final : public OpRewritePattern<SubIndexOp> {
public:
  using OpRewritePattern<SubIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubIndexOp subViewOp,
                                PatternRewriter &rewriter) const override {
    auto prevOp = subViewOp.getSource().getDefiningOp<SubIndexOp>();
    if (!prevOp)
      return failure();

    auto mt0 = cast<MemRefType>(prevOp.getSource().getType());
    auto mt1 = cast<MemRefType>(prevOp.getType());
    auto mt2 = cast<MemRefType>(subViewOp.getType());
    if (mt0.getShape().size() == mt2.getShape().size() &&
        mt1.getShape().size() == mt0.getShape().size() + 1) {
      rewriter.replaceOpWithNewOp<SubIndexOp>(
          subViewOp, mt2, prevOp.getSource(), subViewOp.getIndex());
      return success();
    }
    if (mt0.getShape().size() == mt2.getShape().size() &&
        mt1.getShape().size() == mt0.getShape().size()) {
      rewriter.replaceOpWithNewOp<SubIndexOp>(
          subViewOp, mt2, prevOp.getSource(),
          AddIOp::create(rewriter, prevOp.getLoc(), subViewOp.getIndex(),
                         prevOp.getIndex()));
      return success();
    }
    return failure();
  }
};

// When possible, simplify subindex(x) to cast(x)
class SubToCast final : public OpRewritePattern<SubIndexOp> {
public:
  using OpRewritePattern<SubIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubIndexOp subViewOp,
                                PatternRewriter &rewriter) const override {
    auto prev = cast<MemRefType>(subViewOp.getSource().getType());
    auto post = cast<MemRefType>(subViewOp.getType());
    bool legal = prev.getShape().size() == post.getShape().size();
    if (legal) {

      auto cidx = subViewOp.getIndex().getDefiningOp<ConstantIndexOp>();
      if (!cidx)
        return failure();

      if (cidx.getValue() != 0)
        return failure();

      rewriter.replaceOpWithNewOp<memref::CastOp>(subViewOp, post,
                                                  subViewOp.getSource());
      return success();
    }

    return failure();
  }
};

// Simplify enzymexla.subindex to memref.subview.
class SubToSubView final : public OpRewritePattern<SubIndexOp> {
public:
  using OpRewritePattern<SubIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubIndexOp op,
                                PatternRewriter &rewriter) const override {
    auto srcMemRefType = cast<MemRefType>(op.getSource().getType());
    auto resMemRefType = cast<MemRefType>(op.getResult().getType());
    auto dims = srcMemRefType.getShape().size();

    // For now, restrict subview lowering to statically defined memref's
    if (!srcMemRefType.hasStaticShape() || !resMemRefType.hasStaticShape())
      return failure();

    // For now, restrict to simple rank-reducing indexing
    if (srcMemRefType.getShape().size() <= resMemRefType.getShape().size())
      return failure();

    // Build offset, sizes and strides
    SmallVector<OpFoldResult> sizes(dims, rewriter.getIndexAttr(0));
    sizes[0] = op.getIndex();
    SmallVector<OpFoldResult> offsets(dims);
    for (auto dim : llvm::enumerate(srcMemRefType.getShape())) {
      if (dim.index() == 0)
        offsets[0] = rewriter.getIndexAttr(1);
      else
        offsets[dim.index()] = rewriter.getIndexAttr(dim.value());
    }
    SmallVector<OpFoldResult> strides(dims, rewriter.getIndexAttr(1));

    // Generate the appropriate return type:
    auto subMemRefType = MemRefType::get(srcMemRefType.getShape().drop_front(),
                                         srcMemRefType.getElementType());

    rewriter.replaceOpWithNewOp<memref::SubViewOp>(
        op, subMemRefType, op.getSource(), sizes, offsets, strides);

    return success();
  }
};

// Simplify redundant dynamic subindex patterns which tries to represent
// rank-reducing indexing:
//   %3 = "enzymexla.subindex"(%1, %arg0) : (memref<2x1000xi32>, index) ->
//   memref<?x1000xi32> %4 = "enzymexla.subindex"(%3, %c0) :
//   (memref<?x1000xi32>, index) -> memref<1000xi32>
// simplifies to:
//   %4 = "enzymexla.subindex"(%1, %arg0) : (memref<2x1000xi32>, index) ->
//   memref<1000xi32>

class RedundantDynSubIndex final : public OpRewritePattern<SubIndexOp> {
public:
  using OpRewritePattern<SubIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubIndexOp op,
                                PatternRewriter &rewriter) const override {
    auto srcOp = op.getSource().getDefiningOp<SubIndexOp>();
    if (!srcOp)
      return failure();

    auto preMemRefType = cast<MemRefType>(srcOp.getSource().getType());
    auto srcMemRefType = cast<MemRefType>(op.getSource().getType());
    auto resMemRefType = cast<MemRefType>(op.getResult().getType());

    // Check that this is indeed a rank reducing operation
    if (srcMemRefType.getShape().size() !=
        (resMemRefType.getShape().size() + 1))
      return failure();

    // Check that the previous op is the same rank.
    if (srcMemRefType.getShape().size() != preMemRefType.getShape().size())
      return failure();

    // Valid optimization target; perform the substitution.
    rewriter.replaceOpWithNewOp<SubIndexOp>(
        op, op.getResult().getType(), srcOp.getSource(),
        arith::AddIOp::create(rewriter, op.getLoc(), op.getIndex(),
                              srcOp.getIndex()));
    return success();
  }
};
/// Simplify all uses of subindex, specifically
//    store subindex(x) = ...
//    affine.store subindex(x) = ...
//    load subindex(x)
//    affine.load subindex(x)
//    dealloc subindex(x)
struct SimplifySubIndexUsers : public OpRewritePattern<SubIndexOp> {
  using OpRewritePattern<SubIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubIndexOp subindex,
                                PatternRewriter &rewriter) const override {
    bool changed = false;

    for (OpOperand &use : llvm::make_early_inc_range(subindex->getUses())) {
      rewriter.setInsertionPoint(use.getOwner());
      if (auto dealloc = dyn_cast<memref::DeallocOp>(use.getOwner())) {
        changed = true;
        rewriter.replaceOpWithNewOp<memref::DeallocOp>(dealloc,
                                                       subindex.getSource());
      } else if (auto loadOp = dyn_cast<memref::LoadOp>(use.getOwner())) {
        if (loadOp.getMemref() == subindex) {
          SmallVector<Value, 4> indices = loadOp.getIndices();

          if (cast<MemRefType>(subindex.getType()).getShape().size() ==
              cast<MemRefType>(subindex.getSource().getType())
                  .getShape()
                  .size()) {
            assert(indices.size() > 0);
            indices[0] = AddIOp::create(rewriter, subindex.getLoc(), indices[0],
                                        subindex.getIndex());
          } else {
            assert(cast<MemRefType>(subindex.getType()).getShape().size() + 1 ==
                   cast<MemRefType>(subindex.getSource().getType())
                       .getShape()
                       .size());
            indices.insert(indices.begin(), subindex.getIndex());
          }

          assert(cast<MemRefType>(subindex.getSource().getType())
                     .getShape()
                     .size() == indices.size());
          rewriter.replaceOpWithNewOp<memref::LoadOp>(
              loadOp, subindex.getSource(), indices, /*nontemporal=*/false,
              loadOp.getMaybeAlign());
          changed = true;
        }
      } else if (auto storeOp = dyn_cast<memref::StoreOp>(use.getOwner())) {
        if (storeOp.getMemref() == subindex) {
          SmallVector<Value, 4> indices = storeOp.getIndices();
          if (cast<MemRefType>(subindex.getType()).getShape().size() ==
              cast<MemRefType>(subindex.getSource().getType())
                  .getShape()
                  .size()) {
            assert(indices.size() > 0);
            indices[0] = AddIOp::create(rewriter, subindex.getLoc(), indices[0],
                                        subindex.getIndex());
          } else {
            assert(cast<MemRefType>(subindex.getType()).getShape().size() + 1 ==
                   cast<MemRefType>(subindex.getSource().getType())
                       .getShape()
                       .size());
            indices.insert(indices.begin(), subindex.getIndex());
          }
          assert(cast<MemRefType>(subindex.getSource().getType())
                     .getShape()
                     .size() == indices.size());
          rewriter.replaceOpWithNewOp<memref::StoreOp>(
              storeOp, storeOp.getValue(), subindex.getSource(), indices,
              /*nontemporal=*/false, storeOp.getMaybeAlign());
          changed = true;
        }
      } else if (auto storeOp = dyn_cast<memref::AtomicRMWOp>(use.getOwner())) {
        if (storeOp.getMemref() == subindex) {
          SmallVector<Value, 4> indices = storeOp.getIndices();
          if (cast<MemRefType>(subindex.getType()).getShape().size() ==
              cast<MemRefType>(subindex.getSource().getType())
                  .getShape()
                  .size()) {
            assert(indices.size() > 0);
            indices[0] = AddIOp::create(rewriter, subindex.getLoc(), indices[0],
                                        subindex.getIndex());
          } else {
            assert(cast<MemRefType>(subindex.getType()).getShape().size() + 1 ==
                   cast<MemRefType>(subindex.getSource().getType())
                       .getShape()
                       .size());
            indices.insert(indices.begin(), subindex.getIndex());
          }
          assert(cast<MemRefType>(subindex.getSource().getType())
                     .getShape()
                     .size() == indices.size());
          rewriter.replaceOpWithNewOp<memref::AtomicRMWOp>(
              storeOp, storeOp.getType(), storeOp.getKind(), storeOp.getValue(),
              subindex.getSource(), indices);
          changed = true;
        }
      } else if (auto storeOp =
                     dyn_cast<affine::AffineStoreOp>(use.getOwner())) {
        if (storeOp.getMemref() == subindex) {
          if (cast<MemRefType>(subindex.getType()).getShape().size() + 1 ==
              cast<MemRefType>(subindex.getSource().getType())
                  .getShape()
                  .size()) {

            std::vector<Value> indices;
            auto map = storeOp.getAffineMap();
            indices.push_back(subindex.getIndex());
            for (size_t i = 0; i < map.getNumResults(); i++) {
              auto apply = affine::AffineApplyOp::create(
                  rewriter, storeOp.getLoc(), map.getSliceMap(i, 1),
                  storeOp.getMapOperands());
              indices.push_back(apply->getResult(0));
            }
            assert(cast<MemRefType>(subindex.getSource().getType())
                       .getShape()
                       .size() == indices.size());
            rewriter.replaceOpWithNewOp<memref::StoreOp>(
                storeOp, storeOp.getValue(), subindex.getSource(), indices,
                /*nontemporal=*/false, storeOp.getMaybeAlign());
            changed = true;
          }
        }
      } else if (auto storeOp =
                     dyn_cast<affine::AffineLoadOp>(use.getOwner())) {
        if (storeOp.getMemref() == subindex) {
          if (cast<MemRefType>(subindex.getType()).getShape().size() + 1 ==
              cast<MemRefType>(subindex.getSource().getType())
                  .getShape()
                  .size()) {

            std::vector<Value> indices;
            auto map = storeOp.getAffineMap();
            indices.push_back(subindex.getIndex());
            for (size_t i = 0; i < map.getNumResults(); i++) {
              auto apply = affine::AffineApplyOp::create(
                  rewriter, storeOp.getLoc(), map.getSliceMap(i, 1),
                  storeOp.getMapOperands());
              indices.push_back(apply->getResult(0));
            }
            assert(cast<MemRefType>(subindex.getSource().getType())
                       .getShape()
                       .size() == indices.size());
            rewriter.replaceOpWithNewOp<memref::LoadOp>(
                storeOp, subindex.getSource(), indices, /*nontemporal=*/false,
                storeOp.getMaybeAlign());
            changed = true;
          }
        }
      }
    }

    return success(changed);
  }
};

struct SimplifySubViewUsers : public OpRewritePattern<memref::SubViewOp> {
  using OpRewritePattern<memref::SubViewOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::SubViewOp subindex,
                                PatternRewriter &rewriter) const override {
    bool changed = false;
    int64_t offs = -1;
    // Only support dynamic offsets in the leading dimension
    if (llvm::any_of(subindex.getStaticOffsets().drop_front(1),
                     [](int64_t off) { return off == ShapedType::kDynamic; }))
      return failure();

    for (auto tup :
         llvm::zip(subindex.getStaticOffsets(), subindex.getStaticSizes(),
                   subindex.getStaticStrides())) {
      auto sz = std::get<1>(tup);

      auto stride = std::get<2>(tup);
      if (stride != 1)
        return failure();

      if (offs == -1) {
        offs = std::get<0>(tup);
        if (sz != 1)
          return failure();
      }
    }
    Value off =
        offs == ShapedType::kDynamic
            ? subindex.getDynamicOffset(0)
            : ConstantIndexOp::create(rewriter, subindex.getLoc(), offs);
    assert(off);

    for (OpOperand &use : llvm::make_early_inc_range(subindex->getUses())) {
      rewriter.setInsertionPoint(use.getOwner());
      if (auto dealloc = dyn_cast<memref::DeallocOp>(use.getOwner())) {
        changed = true;
        rewriter.replaceOpWithNewOp<memref::DeallocOp>(dealloc,
                                                       subindex.getSource());
      } else if (auto loadOp = dyn_cast<memref::LoadOp>(use.getOwner())) {
        if (loadOp.getMemref() == subindex) {
          SmallVector<Value, 4> indices = loadOp.getIndices();
          if (cast<MemRefType>(subindex.getType()).getShape().size() ==
              cast<MemRefType>(subindex.getSource().getType())
                  .getShape()
                  .size()) {
            assert(indices.size() > 0);
            indices[0] =
                AddIOp::create(rewriter, subindex.getLoc(), indices[0], off);
          } else {
            if (cast<MemRefType>(subindex.getType()).getShape().size() + 1 ==
                cast<MemRefType>(subindex.getSource().getType())
                    .getShape()
                    .size())
              indices.insert(indices.begin(), off);
            else {
              assert(indices.size() > 0);
              indices.erase(indices.begin());
            }
          }

          assert(cast<MemRefType>(subindex.getSource().getType())
                     .getShape()
                     .size() == indices.size());
          rewriter.replaceOpWithNewOp<memref::LoadOp>(
              loadOp, subindex.getSource(), indices, /*nontemporal=*/false,
              loadOp.getMaybeAlign());
          changed = true;
        }
      } else if (auto storeOp = dyn_cast<memref::StoreOp>(use.getOwner())) {
        if (storeOp.getMemref() == subindex) {
          SmallVector<Value, 4> indices = storeOp.getIndices();
          if (cast<MemRefType>(subindex.getType()).getShape().size() ==
              cast<MemRefType>(subindex.getSource().getType())
                  .getShape()
                  .size()) {
            assert(indices.size() > 0);
            indices[0] =
                AddIOp::create(rewriter, subindex.getLoc(), indices[0], off);
          } else {
            if (cast<MemRefType>(subindex.getType()).getShape().size() + 1 ==
                cast<MemRefType>(subindex.getSource().getType())
                    .getShape()
                    .size())
              indices.insert(indices.begin(), off);
            else {
              if (indices.size() == 0) {
                llvm::errs() << " storeOp: " << storeOp
                             << " - subidx: " << subindex << "\n";
              }
              assert(indices.size() > 0);
              indices.erase(indices.begin());
            }
          }

          if (cast<MemRefType>(subindex.getSource().getType())
                  .getShape()
                  .size() != indices.size()) {
            llvm::errs() << " storeOp: " << storeOp << " - subidx: " << subindex
                         << "\n";
          }
          assert(cast<MemRefType>(subindex.getSource().getType())
                     .getShape()
                     .size() == indices.size());
          rewriter.replaceOpWithNewOp<memref::StoreOp>(
              storeOp, storeOp.getValue(), subindex.getSource(), indices,
              /*nontemporal=*/false, storeOp.getMaybeAlign());
          changed = true;
        }
      } else if (auto storeOp =
                     dyn_cast<affine::AffineStoreOp>(use.getOwner())) {
        if (storeOp.getMemref() == subindex) {
          if (cast<MemRefType>(subindex.getType()).getShape().size() + 1 ==
              cast<MemRefType>(subindex.getSource().getType())
                  .getShape()
                  .size()) {

            std::vector<Value> indices;
            auto map = storeOp.getAffineMap();
            indices.push_back(off);
            for (size_t i = 0; i < map.getNumResults(); i++) {
              auto apply = affine::AffineApplyOp::create(
                  rewriter, storeOp.getLoc(), map.getSliceMap(i, 1),
                  storeOp.getMapOperands());
              indices.push_back(apply->getResult(0));
            }
            assert(cast<MemRefType>(subindex.getSource().getType())
                       .getShape()
                       .size() == indices.size());
            rewriter.replaceOpWithNewOp<memref::StoreOp>(
                storeOp, storeOp.getValue(), subindex.getSource(), indices,
                /*nontemporal=*/false, storeOp.getMaybeAlign());
            changed = true;
          }
        }
      } else if (auto storeOp =
                     dyn_cast<affine::AffineLoadOp>(use.getOwner())) {
        if (storeOp.getMemref() == subindex) {
          if (cast<MemRefType>(subindex.getType()).getShape().size() + 1 ==
              cast<MemRefType>(subindex.getSource().getType())
                  .getShape()
                  .size()) {

            std::vector<Value> indices;
            auto map = storeOp.getAffineMap();
            indices.push_back(off);
            for (size_t i = 0; i < map.getNumResults(); i++) {
              auto apply = affine::AffineApplyOp::create(
                  rewriter, storeOp.getLoc(), map.getSliceMap(i, 1),
                  storeOp.getMapOperands());
              indices.push_back(apply->getResult(0));
            }
            assert(cast<MemRefType>(subindex.getSource().getType())
                       .getShape()
                       .size() == indices.size());
            rewriter.replaceOpWithNewOp<memref::LoadOp>(
                storeOp, subindex.getSource(), indices, /*nontemporal=*/false,
                storeOp.getMaybeAlign());
            changed = true;
          }
        }
      }
    }

    return success(changed);
  }
};

/// Simplify select cast(x), cast(y) to cast(select x, y)
struct SelectOfCast : public OpRewritePattern<mlir::arith::SelectOp> {
  using OpRewritePattern<mlir::arith::SelectOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::arith::SelectOp op,
                                PatternRewriter &rewriter) const override {
    auto cst1 = op.getTrueValue().getDefiningOp<memref::CastOp>();
    if (!cst1)
      return failure();

    auto cst2 = op.getFalseValue().getDefiningOp<memref::CastOp>();
    if (!cst2)
      return failure();

    if (cst1.getSource().getType() != cst2.getSource().getType())
      return failure();

    auto newSel =
        mlir::arith::SelectOp::create(rewriter, op.getLoc(), op.getCondition(),
                                      cst1.getSource(), cst2.getSource());

    rewriter.replaceOpWithNewOp<memref::CastOp>(op, op.getType(), newSel);
    return success();
  }
};

/// Simplify select subindex(x), subindex(y) to subindex(select x, y)
struct SelectOfSubIndex : public OpRewritePattern<mlir::arith::SelectOp> {
  using OpRewritePattern<mlir::arith::SelectOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::arith::SelectOp op,
                                PatternRewriter &rewriter) const override {
    auto cst1 = op.getTrueValue().getDefiningOp<SubIndexOp>();
    if (!cst1)
      return failure();

    auto cst2 = op.getFalseValue().getDefiningOp<SubIndexOp>();
    if (!cst2)
      return failure();

    if (cst1.getSource().getType() != cst2.getSource().getType())
      return failure();

    auto newSel =
        mlir::arith::SelectOp::create(rewriter, op.getLoc(), op.getCondition(),
                                      cst1.getSource(), cst2.getSource());
    auto newIdx =
        mlir::arith::SelectOp::create(rewriter, op.getLoc(), op.getCondition(),
                                      cst1.getIndex(), cst2.getIndex());
    rewriter.replaceOpWithNewOp<SubIndexOp>(op, op.getType(), newSel, newIdx);
    return success();
  }
};

OpFoldResult TypeAlignOp::fold(FoldAdaptor adaptor) {
  Type T = getSourceAttr().getValue();
  if (isa<IntegerType, FloatType>(T) || LLVM::isCompatibleType(T)) {
    DataLayout DLI(((Operation *)*this)->getParentOfType<ModuleOp>());
    return IntegerAttr::get(getResult().getType(),
                            APInt(64, DLI.getTypeABIAlignment(T)));
  }
  return nullptr;
}

/// Given an operation, return whether this op is guaranteed to
/// allocate an AutomaticAllocationScopeResource
static bool isGuaranteedAutomaticAllocation(Operation *op) {
  MemoryEffectOpInterface interface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!interface)
    return false;
  for (auto res : op->getResults()) {
    if (auto effect =
            interface.getEffectOnValue<MemoryEffects::Allocate>(res)) {
      if (isa<SideEffects::AutomaticAllocationScopeResource>(
              effect->getResource()))
        return true;
    }
  }
  return false;
}

template <typename T>
struct AlwaysAllocaScopeHoister : public OpRewritePattern<T> {
  using OpRewritePattern<T>::OpRewritePattern;

  LogicalResult matchAndRewrite(T top,
                                PatternRewriter &rewriter) const override {

    Operation *op = top;
    if (!op->getParentWithTrait<OpTrait::AutomaticAllocationScope>())
      return failure();

    Operation *lastParentWithoutScope =
        op->hasTrait<OpTrait::AutomaticAllocationScope>() ? op
                                                          : op->getParentOp();

    if (!lastParentWithoutScope)
      return failure();

    while (!lastParentWithoutScope->getParentOp()
                ->hasTrait<OpTrait::AutomaticAllocationScope>()) {
      lastParentWithoutScope = lastParentWithoutScope->getParentOp();
      if (!lastParentWithoutScope)
        return failure();
    }
    assert(lastParentWithoutScope->getParentOp()
               ->hasTrait<OpTrait::AutomaticAllocationScope>());

    Region *containingRegion = nullptr;
    if (lastParentWithoutScope == op)
      containingRegion = &op->getRegion(0);
    for (auto &r : lastParentWithoutScope->getRegions()) {
      if (r.isAncestor(op->getParentRegion())) {
        assert(containingRegion == nullptr &&
               "only one region can contain the op");
        containingRegion = &r;
      }
    }
    assert(containingRegion && "op must be contained in a region");

    SetVector<Operation *> toHoist;

    op->walk<WalkOrder::PreOrder>([&](Operation *alloc) {
      if (alloc != op && alloc->hasTrait<OpTrait::AutomaticAllocationScope>())
        return WalkResult::skip();

      if (!isGuaranteedAutomaticAllocation(alloc))
        return WalkResult::advance();

      SetVector<Operation *> subHoist;
      std::function<bool(Value)> fix = [&](Value v) -> /*legal*/ bool {
        if (!containingRegion->isAncestor(v.getParentRegion()))
          return true;
        auto *op = v.getDefiningOp();
        if (toHoist.count(op))
          return true;
        if (subHoist.count(op))
          return true;
        if (!op)
          return false;
        if (!isReadNone(op))
          return false;
        for (auto o : op->getOperands()) {
          if (!fix(o))
            return false;
        }
        subHoist.insert(op);
        return true;
      };

      // If any operand is not defined before the location of
      // lastParentWithoutScope (i.e. where we would hoist to), skip.
      if (llvm::any_of(alloc->getOperands(), [&](Value v) { return !fix(v); }))
        return WalkResult::skip();
      for (auto s : subHoist)
        toHoist.insert(s);
      toHoist.insert(alloc);
      return WalkResult::advance();
    });

    if (toHoist.empty())
      return failure();
    rewriter.setInsertionPoint(lastParentWithoutScope);
    IRMapping map;
    for (auto *op : toHoist) {
      auto *cloned = rewriter.clone(*op, map);
      rewriter.replaceOp(op, cloned->getResults());
    }
    return success();
  }
};

// An allocation whose automatic allocation scope is an scf.for or an
// affine.for: hoisted, with the pure values it reads, out of the loop, to
// before the outermost op under the next scope out. Rooted at the
// allocation so that each is looked at when it changes, not every time
// anything in a loop around it does.
template <typename AllocT>
struct HoistAllocaOutOfLoops : public OpRewritePattern<AllocT> {
  using OpRewritePattern<AllocT>::OpRewritePattern;

  LogicalResult matchAndRewrite(AllocT alloc,
                                PatternRewriter &rewriter) const override {
    Operation *op = alloc;
    if (!isGuaranteedAutomaticAllocation(op))
      return failure();
    Operation *scope = op->getParentOp();
    while (scope && !scope->hasTrait<OpTrait::AutomaticAllocationScope>())
      scope = scope->getParentOp();
    if (!scope || !isa<scf::ForOp, affine::AffineForOp>(scope))
      return failure();
    Operation *top = scope;
    while (top->getParentOp() &&
           !top->getParentOp()->hasTrait<OpTrait::AutomaticAllocationScope>())
      top = top->getParentOp();
    if (!top->getParentOp())
      return failure();
    Region *containingRegion = nullptr;
    for (Region &r : top->getRegions())
      if (r.isAncestor(op->getParentRegion()))
        containingRegion = &r;

    SetVector<Operation *> toHoist;
    std::function<bool(Value)> fix = [&](Value v) -> /*legal*/ bool {
      if (!containingRegion->isAncestor(v.getParentRegion()))
        return true;
      Operation *def = v.getDefiningOp();
      if (!def)
        return false;
      if (toHoist.count(def))
        return true;
      if (!isReadNone(def))
        return false;
      for (Value o : def->getOperands())
        if (!fix(o))
          return false;
      toHoist.insert(def);
      return true;
    };
    if (!llvm::all_of(op->getOperands(), fix))
      return failure();
    toHoist.insert(op);

    rewriter.setInsertionPoint(top);
    IRMapping map;
    for (Operation *h : toHoist) {
      Operation *cloned = rewriter.clone(*h, map);
      rewriter.replaceOp(h, cloned->getResults());
    }
    return success();
  }
};

void TypeAlignOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                              MLIRContext *context) {
  results.insert<AlwaysAllocaScopeHoister<memref::AllocaScopeOp>,
                 HoistAllocaOutOfLoops<memref::AllocaOp>,
                 HoistAllocaOutOfLoops<LLVM::AllocaOp>>(context);
}

/// Simplify select subindex(x), subindex(y) to subindex(select x, y)
template <typename T> struct LoadSelect : public OpRewritePattern<T> {
  using OpRewritePattern<T>::OpRewritePattern;

  static Value ptr(T op);
  static MutableOperandRange ptrMutable(T op);

  LogicalResult matchAndRewrite(T op,
                                PatternRewriter &rewriter) const override {
    auto mem0 = ptr(op);
    mlir::arith::SelectOp mem =
        dyn_cast_or_null<mlir::arith::SelectOp>(mem0.getDefiningOp());
    if (!mem)
      return failure();

    Type tys[] = {op.getType()};
    auto iop =
        scf::IfOp::create(rewriter, mem.getLoc(), tys, mem.getCondition(),
                          /*hasElse*/ true);

    auto vop = cast<T>(op->clone());
    iop.thenBlock()->push_front(vop);
    ptrMutable(vop).assign(mem.getTrueValue());
    rewriter.setInsertionPointToEnd(iop.thenBlock());
    scf::YieldOp::create(rewriter, op.getLoc(), vop->getResults());

    auto eop = cast<T>(op->clone());
    iop.elseBlock()->push_front(eop);
    ptrMutable(eop).assign(mem.getFalseValue());
    rewriter.setInsertionPointToEnd(iop.elseBlock());
    scf::YieldOp::create(rewriter, op.getLoc(), eop->getResults());

    rewriter.replaceOp(op, iop.getResults());
    return success();
  }
};

template <> Value LoadSelect<memref::LoadOp>::ptr(memref::LoadOp op) {
  return op.getMemref();
}
template <>
MutableOperandRange LoadSelect<memref::LoadOp>::ptrMutable(memref::LoadOp op) {
  return op.getMemrefMutable();
}
template <>
Value LoadSelect<affine::AffineLoadOp>::ptr(affine::AffineLoadOp op) {
  return op.getMemref();
}
template <>
MutableOperandRange
LoadSelect<affine::AffineLoadOp>::ptrMutable(affine::AffineLoadOp op) {
  return op.getMemrefMutable();
}
template <> Value LoadSelect<LLVM::LoadOp>::ptr(LLVM::LoadOp op) {
  return op.getAddr();
}
template <>
MutableOperandRange LoadSelect<LLVM::LoadOp>::ptrMutable(LLVM::LoadOp op) {
  return op.getAddrMutable();
}

OpFoldResult SubIndexOp::fold(FoldAdaptor adaptor) {
  if (getResult().getType() == getSource().getType()) {
    if (matchPattern(getIndex(), m_Zero()))
      return getSource();
  }
  /// Replace subindex(cast(x)) with subindex(x)
  if (auto castOp = getSource().getDefiningOp<memref::CastOp>()) {
    if (cast<MemRefType>(castOp.getType()).getElementType() ==
        cast<MemRefType>(getResult().getType()).getElementType()) {
      getSourceMutable().assign(castOp.getSource());
      return getResult();
    }
  }
  return nullptr;
}

void SubIndexOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                             MLIRContext *context) {
  results.insert<CastOfSubIndex, SubIndex2, SubToCast, SimplifySubViewUsers,
                 SimplifySubIndexUsers, SelectOfCast, SelectOfSubIndex,
                 RedundantDynSubIndex, LoadSelect<memref::LoadOp>,
                 LoadSelect<affine::AffineLoadOp>, LoadSelect<LLVM::LoadOp>>(
      context);
  // Disabled: SubToSubView
}

OpFoldResult RotateOp::fold(FoldAdaptor adaptor) {
  if (getAmount() == 0) {
    return getOperand();
  }
  if (auto prev = getOperand().getDefiningOp<RotateOp>();
      prev && prev.getDimension() == getDimension()) {
    auto type = dyn_cast<RankedTensorType>(getType());
    int64_t dim = getDimension();
    if (type && dim >= 0 && dim < type.getRank() && !type.isDynamicDim(dim)) {
      int64_t size = type.getDimSize(dim);
      if (size > 0 && size <= std::numeric_limits<int32_t>::max()) {
        int64_t amount =
            ((int64_t(prev.getAmount()) + int64_t(getAmount())) % size + size) %
            size;
        if (amount == 0) {
          return prev.getOperand();
        }
        setOperand(prev.getOperand());
        setAmount(static_cast<int32_t>(amount));
        return getResult();
      }
    }
  }
  return nullptr;
}

OpFoldResult WrapOp::fold(FoldAdaptor adaptor) {
  if (getLhs() == 0 && getRhs() == 0) {
    return getOperand();
  }
  return nullptr;
}

OpFoldResult ExtendOp::fold(FoldAdaptor adaptor) {
  if (getLhs() == 0 && getRhs() == 0) {
    return getOperand();
  }
  return nullptr;
}

OpFoldResult UpdateWithoutCornersOp::fold(FoldAdaptor adaptor) {
  if (getOperand() == getUpdate() &&
      hasCompatibleSharding(getResult(), getOperand()))
    return getOperand();
  return nullptr;
}

LogicalResult enzymexla::MultiRotateOp::verify() {
  auto operandType = cast<RankedTensorType>(getOperand().getType());
  int64_t rank = operandType.getRank();

  // Verify left_amount and right_amount are non-negative
  int32_t leftAmount = getLeftAmount();
  int32_t rightAmount = getRightAmount();

  if (leftAmount < 0)
    return emitOpError("left_amount must be non-negative, got ") << leftAmount;

  if (rightAmount < 0)
    return emitOpError("right_amount must be non-negative, got ")
           << rightAmount;

  // Verify dimension is valid
  int32_t dimension = getDimension();
  if (dimension < 0 || dimension >= rank)
    return emitOpError("dimension ")
           << dimension << " is out of range for tensor of rank " << rank;

  // Verify number of results
  int64_t expectedNumResults = leftAmount + rightAmount + 1;
  if ((int64_t)getNumResults() != expectedNumResults)
    return emitOpError("expected ")
           << expectedNumResults
           << " results (left_amount + right_amount + 1), got "
           << getNumResults();

  // Verify all result types match the operand type (rotation preserves shape)
  for (auto result : getResults()) {
    if (result.getType() != operandType)
      return emitOpError("all results must have the same type as the operand, "
                         "expected ")
             << operandType << " but got " << result.getType();
  }

  return success();
}

LogicalResult enzymexla::MultiSliceOp::verify() {
  auto operandType = cast<RankedTensorType>(getOperand().getType());
  int64_t rank = operandType.getRank();

  // Verify amount is non-negative
  int32_t amount = getAmount();

  if (amount < 0)
    return emitOpError("amount must be non-negative, got ") << amount;

  // Verify dimension is valid
  int32_t dimension = getDimension();
  if (dimension < 0 || dimension >= rank)
    return emitOpError("dimension ")
           << dimension << " is out of range for tensor of rank " << rank;

  // Verify slice parameter arrays have correct size
  auto startIndices = getStartIndices();
  auto limitIndices = getLimitIndices();
  auto strides = getStrides();

  if ((int64_t)startIndices.size() != rank)
    return emitOpError("start_indices size ")
           << startIndices.size() << " does not match tensor rank " << rank;

  if ((int64_t)limitIndices.size() != rank)
    return emitOpError("limit_indices size ")
           << limitIndices.size() << " does not match tensor rank " << rank;

  if ((int64_t)strides.size() != rank)
    return emitOpError("strides size ")
           << strides.size() << " does not match tensor rank " << rank;

  // Verify strides are positive
  for (int64_t i = 0; i < rank; ++i) {
    if (strides[i] <= 0)
      return emitOpError("strides must be positive, got ")
             << strides[i] << " at index " << i;
  }

  // Verify number of results
  int64_t expectedNumResults = amount + 1;
  if ((int64_t)getNumResults() != expectedNumResults)
    return emitOpError("expected ")
           << expectedNumResults << " results (amount + 1), got "
           << getNumResults();

  // Verify indices are in bounds for all slices
  // Result i uses indices shifted by +i along the slice dimension
  auto operandShape = operandType.getShape();
  for (int64_t i = 0; i < rank; ++i) {
    auto begin = startIndices[i];
    auto end = limitIndices[i];

    // For the slice dimension, the last result (at index `amount`)
    // has its indices shifted by `amount`
    if (i == dimension) {
      end += amount;
    }

    if (begin < 0 || end > operandShape[i]) {
      return emitOpError("indices at dimension ") << i << " are out of bounds";
    }
  }

  // Compute expected result shape from slice parameters
  SmallVector<int64_t> expectedShape;
  for (int64_t i = 0; i < rank; ++i) {
    int64_t sliceSize =
        (limitIndices[i] - startIndices[i] + strides[i] - 1) / strides[i];
    expectedShape.push_back(sliceSize);
  }

  auto expectedResultType =
      RankedTensorType::get(expectedShape, operandType.getElementType());

  // Verify all result types have the expected shape
  for (auto [idx, result] : llvm::enumerate(getResults())) {
    if (result.getType() != expectedResultType)
      return emitOpError("result #")
             << idx << " has type " << result.getType() << " but expected "
             << expectedResultType << " based on slice parameters";
  }

  return success();
}

LogicalResult enzymexla::MultiPadOp::verify() {
  auto operandType = cast<RankedTensorType>(getOperand().getType());
  int64_t rank = operandType.getRank();

  int32_t dimension = getDimension();
  if (dimension < 0 || dimension >= rank)
    return emitOpError("dimension ")
           << dimension << " is out of range for tensor of rank " << rank;

  int64_t amount = getAmount();
  if (amount < 0)
    return emitOpError("amount must be non-negative");

  int64_t expectedNumResults = amount + 1;
  if ((int64_t)getNumResults() != expectedNumResults)
    return emitOpError("expected ")
           << expectedNumResults << " results (amount + 1), got "
           << getNumResults();

  auto operandShape = operandType.getShape();
  for (auto [idx, result] : llvm::enumerate(getResults())) {
    auto resType = cast<RankedTensorType>(result.getType());
    if (resType.getRank() != rank)
      return emitOpError("result #")
             << idx << " must have the same rank as operand";

    for (int64_t d = 0; d < rank; ++d) {
      if (d == dimension) {
        int64_t expectedSize = operandShape[d] + amount;
        if (resType.getDimSize(d) != expectedSize)
          return emitOpError("result #")
                 << idx << " dimension " << d << " must have size "
                 << expectedSize << " but got " << resType.getDimSize(d);
      } else {
        if (resType.getDimSize(d) != operandShape[d])
          return emitOpError("result #")
                 << idx << " dimension " << d << " must match operand size "
                 << operandShape[d] << " but got " << resType.getDimSize(d);
      }
    }
  }

  return success();
}

static LogicalResult verifyAttentionCommon(Operation *op, Value query,
                                           Value key, Value value, Value output,
                                           Value lse, Value bias, Value mask,
                                           Value qLengths, Value kvLengths) {
  auto qType = dyn_cast<RankedTensorType>(query.getType());
  auto kType = dyn_cast<RankedTensorType>(key.getType());
  auto vType = dyn_cast<RankedTensorType>(value.getType());
  auto outType = dyn_cast<RankedTensorType>(output.getType());
  auto lseType = dyn_cast<RankedTensorType>(lse.getType());

  if (!qType || !kType || !vType || !outType || !lseType)
    return op->emitOpError(
        "expected ranked tensor types for attention operands and results");

  if (qType.getRank() != 4 || kType.getRank() != 4 || vType.getRank() != 4 ||
      outType.getRank() != 4)
    return op->emitOpError(
        "query, key, value, and output must be 4D tensors in BTNH layout");

  if (lseType.getRank() != 3)
    return op->emitOpError("lse must be a 3D tensor of shape (B, N_q, T)");

  Type elTy = qType.getElementType();
  if (!isa<FloatType>(elTy))
    return op->emitOpError("query must have a floating-point element type");

  if (kType.getElementType() != elTy || vType.getElementType() != elTy ||
      outType.getElementType() != elTy)
    return op->emitOpError(
        "query, key, value, and output must have the same element type");

  if (!isa<FloatType>(lseType.getElementType()))
    return op->emitOpError("lse must have a floating-point element type");

  int64_t B = qType.getDimSize(0);
  int64_t T = qType.getDimSize(1);
  int64_t N_q = qType.getDimSize(2);
  int64_t D_qk = qType.getDimSize(3);

  int64_t B_k = kType.getDimSize(0);
  int64_t S = kType.getDimSize(1);
  int64_t N_kv = kType.getDimSize(2);
  int64_t D_k = kType.getDimSize(3);

  int64_t B_v = vType.getDimSize(0);
  int64_t S_v = vType.getDimSize(1);
  int64_t N_v = vType.getDimSize(2);
  int64_t D_v = vType.getDimSize(3);

  if (B != B_k || B != B_v)
    return op->emitOpError("batch size mismatch between query, key, and value");
  if (S != S_v)
    return op->emitOpError("sequence length mismatch between key and value");
  if (N_kv != N_v)
    return op->emitOpError("num_heads mismatch between key and value");
  if (D_qk != D_k)
    return op->emitOpError("head_dim mismatch between query and key");
  if (N_kv <= 0 || N_q <= 0 || (N_q % N_kv != 0))
    return op->emitOpError(
        "query num_heads must be a positive multiple of key/value num_heads");

  if (outType.getShape() != ArrayRef<int64_t>({B, T, N_q, D_v}))
    return op->emitOpError("output shape must be (B, T, N_q, D_v)");

  if (lseType.getShape() != ArrayRef<int64_t>({B, N_q, T}))
    return op->emitOpError("lse shape must be (B, N_q, T)");

  auto checkBroadcastable4D = [&](ArrayRef<int64_t> shape,
                                  StringRef name) -> LogicalResult {
    if ((shape[0] != 1 && shape[0] != B) ||
        (shape[1] != 1 && shape[1] != N_q) ||
        (shape[2] != 1 && shape[2] != T) || (shape[3] != 1 && shape[3] != S))
      return op->emitOpError()
             << name << " shape must be broadcastable to (B, N_q, T, S)";
    return success();
  };

  if (bias) {
    auto biasType = dyn_cast<RankedTensorType>(bias.getType());
    if (!biasType || biasType.getRank() != 4)
      return op->emitOpError("bias must be a 4D ranked tensor");
    if (biasType.getElementType() != elTy)
      return op->emitOpError("bias must have the same element type as query");
    if (failed(checkBroadcastable4D(biasType.getShape(), "bias")))
      return failure();
  }

  if (mask) {
    auto maskType = dyn_cast<RankedTensorType>(mask.getType());
    if (!maskType || maskType.getRank() != 4)
      return op->emitOpError("mask must be a 4D ranked tensor");
    if (!maskType.getElementType().isInteger(1))
      return op->emitOpError("mask must have i1 element type");
    if (failed(checkBroadcastable4D(maskType.getShape(), "mask")))
      return failure();
  }

  auto checkLengths = [&](Value lengths, StringRef name) -> LogicalResult {
    if (!lengths)
      return success();
    auto lenType = dyn_cast<RankedTensorType>(lengths.getType());
    if (!lenType || lenType.getRank() != 1)
      return op->emitOpError() << name << " must be a 1D ranked tensor";
    if (!isa<IntegerType>(lenType.getElementType()))
      return op->emitOpError() << name << " must have an integer element type";
    if (lenType.getDimSize(0) != 1 && lenType.getDimSize(0) != B)
      return op->emitOpError() << name << " length must be 1 or B";
    return success();
  };

  if (failed(checkLengths(qLengths, "q_lengths")) ||
      failed(checkLengths(kvLengths, "kv_lengths")))
    return failure();

  return success();
}

LogicalResult enzymexla::AttentionOp::verify() {
  return verifyAttentionCommon(getOperation(), getQuery(), getKey(), getValue(),
                               getOutput(), getLse(), getBias(), getMask(),
                               getQLengths(), getKvLengths());
}

LogicalResult enzymexla::AttentionGradOp::verify() {
  if (failed(verifyAttentionCommon(getOperation(), getQuery(), getKey(),
                                   getValue(), getOutput(), getLse(), getBias(),
                                   getMask(), getQLengths(), getKvLengths())))
    return failure();

  if (getDOutput().getType() != getOutput().getType())
    return emitOpError("d_output must have the same type as output");
  if (getDQuery().getType() != getQuery().getType())
    return emitOpError("d_query must have the same type as query");
  if (getDKey().getType() != getKey().getType())
    return emitOpError("d_key must have the same type as key");
  if (getDValue().getType() != getValue().getType())
    return emitOpError("d_value must have the same type as value");

  if (getDBias()) {
    if (!getBias())
      return emitOpError("d_bias result present when bias operand is absent");
    if (getDBias().getType() != getBias().getType())
      return emitOpError("d_bias must have the same type as bias");
  }

  return success();
}
