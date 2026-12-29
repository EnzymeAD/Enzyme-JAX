//===- CanonicalizeParallel.cpp - Per-op parallel canonicalization --------===//
//
// The raising pipeline canonicalizes the module many times, and the stock
// canonicalizer walks it as one serial unit: one greedy driver seeds a
// worklist with every operation in the module, and each driver iteration
// re-simplifies every region in it. On a translation unit whose module holds
// thousands of functions that is the pipeline's dominant cost.
//
// This pass canonicalizes each top-level region-holding op as its own unit,
// in parallel. Confinement is as important as the parallelism: region
// simplification -- unreachable-block elimination and the region liveness
// fixpoint -- runs per driver iteration over the scope the driver was given,
// so giving each op its own driver keeps one op's churn from re-walking
// every other op's regions. Regionless children -- globals and declarations
// -- are canonicalized together as one cheap batch.
//
//===----------------------------------------------------------------------===//

#include "Enzyme/MLIR/Dialect/Ops.h"
#include "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.h"
#include "mlir/Analysis/DataLayoutAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Threading.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_CANONICALIZEPARALLELPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;

namespace {

// A truncation that discards every bit an or set sees through the or. This is
// how a kernel launch reads its dimensions back out of clang's packed dim3:
// grid.y lands in the high half of an i64 and the launch takes the low half,
// and the bits in between are what tie the grid to the size it was computed
// from.
// trunci(index_cast(x) : iN) : iM is index_cast(x) : iM for M < N: both are
// the low M bits of x, whatever its width. The narrower cast is one op where
// the index analyses read through casts but not through a truncation.
struct TruncOfIndexCast : public OpRewritePattern<arith::TruncIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::TruncIOp trunc,
                                PatternRewriter &rewriter) const override {
    auto cast = trunc.getIn().getDefiningOp<arith::IndexCastOp>();
    if (!cast || !cast.getIn().getType().isIndex())
      return failure();
    rewriter.replaceOpWithNewOp<arith::IndexCastOp>(trunc, trunc.getType(),
                                                    cast.getIn());
    return success();
  }
};

struct TruncOrConst : public OpRewritePattern<arith::TruncIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::TruncIOp trunc,
                                PatternRewriter &rewriter) const override {
    auto intTy = dyn_cast<IntegerType>(trunc.getType());
    if (!intTy)
      return failure();
    auto ori = trunc.getIn().getDefiningOp<arith::OrIOp>();
    if (!ori)
      return failure();
    APInt cst;
    Value other;
    if (matchPattern(ori.getRhs(), m_ConstantInt(&cst)))
      other = ori.getLhs();
    else if (matchPattern(ori.getLhs(), m_ConstantInt(&cst)))
      other = ori.getRhs();
    else
      return failure();
    if (!cst.extractBits(intTy.getWidth(), 0).isZero())
      return failure();
    rewriter.modifyOpInPlace(trunc,
                             [&] { trunc.getInMutable().assign(other); });
    return success();
  }
};

/// The other way two geps disagree: identical indices off different bases,
/// as MFEM's shared memory slices are indexed. The branch chooses the base.
/// Operands the arms share are defined above the branch already, since the
/// sibling arm could not otherwise name them.
static bool gepsDifferOnlyInBase(LLVM::GEPOp t, LLVM::GEPOp f) {
  if (t.getElemType() != f.getElemType() || t.getType() != f.getType() ||
      t.getRawConstantIndices() != f.getRawConstantIndices() ||
      t.getBase() == f.getBase() ||
      t.getDynamicIndices().size() != f.getDynamicIndices().size())
    return false;
  for (auto [a, b] :
       llvm::zip_equal(t.getDynamicIndices(), f.getDynamicIndices()))
    if (a != b)
      return false;
  return true;
}

/// Collects a chain of single-index `llvm.getelementptr` ops starting from `v`,
/// ordered from the leaf GEP to the root GEP.
static SmallVector<LLVM::GEPOp> collectSingleIndexGEPChain(Value v) {
  SmallVector<LLVM::GEPOp> chain;
  while (auto gep = v.getDefiningOp<LLVM::GEPOp>()) {
    if (gep.getIndices().size() != 1)
      break;
    chain.push_back(gep);
    v = gep.getBase();
  }
  return chain;
}

/// Finds the nearest common base pointer reachable from `trueVal` and
/// `falseVal` through chains of single-index GEPs, populating `trueChain` and
/// `falseChain` ordered from leaf GEP to `base`. Returns nullptr if no common
/// base exists or if the leaves differ only in their base pointer (handled by
/// the different-base GEP patterns).
static Value findCommonGEPChainBase(Value trueVal, Value falseVal,
                                    SmallVectorImpl<LLVM::GEPOp> &trueChain,
                                    SmallVectorImpl<LLVM::GEPOp> &falseChain) {
  if (trueVal == falseVal || trueVal.getType() != falseVal.getType() ||
      !isa<LLVM::LLVMPointerType>(trueVal.getType()) ||
      !isa<LLVM::LLVMPointerType>(falseVal.getType()))
    return nullptr;
  auto trueLeaf = trueVal.getDefiningOp<LLVM::GEPOp>();
  auto falseLeaf = falseVal.getDefiningOp<LLVM::GEPOp>();
  if (trueLeaf && falseLeaf && gepsDifferOnlyInBase(trueLeaf, falseLeaf))
    return nullptr;
  SmallVector<LLVM::GEPOp> fullTrueChain = collectSingleIndexGEPChain(trueVal);
  SmallVector<LLVM::GEPOp> fullFalseChain =
      collectSingleIndexGEPChain(falseVal);
  auto ptrAt = [](Value start, ArrayRef<LLVM::GEPOp> chain, size_t step) {
    if (step == 0)
      return start;
    LLVM::GEPOp gep = chain[step - 1];
    return Value(gep.getBase());
  };
  for (size_t i = 0; i <= fullTrueChain.size(); ++i) {
    Value candidate = ptrAt(trueVal, fullTrueChain, i);
    for (size_t j = 0; j <= fullFalseChain.size(); ++j) {
      if (i + j == 0)
        continue;
      if (candidate == ptrAt(falseVal, fullFalseChain, j)) {
        trueChain.assign(fullTrueChain.begin(), fullTrueChain.begin() + i);
        falseChain.assign(fullFalseChain.begin(), fullFalseChain.begin() + j);
        return candidate;
      }
    }
  }
  return nullptr;
}

/// Match result for two single-index GEP chains that resolve to a common base
/// pointer.
struct GEPChainMatch {
  /// Common base pointer shared by both chains.
  Value base;
  /// GEP ops along the true/then arm, ordered from leaf GEP to `base`.
  SmallVector<LLVM::GEPOp> trueChain;
  /// GEP ops along the false/else arm, ordered from leaf GEP to `base`.
  SmallVector<LLVM::GEPOp> falseChain;
  /// Element type for the merged GEP op.
  Type elemType;
  /// Integer type for the materialized index offset.
  Type indexType;
  /// Allocation size in bytes of `elemType` when the chains contain mixed
  /// element types, or 0 when all GEPs share the same element type.
  int64_t unitBytes = 0;
  /// Intersected no-wrap flags valid across both chains.
  LLVM::GEPNoWrapFlags noWrapFlags;
  /// Location of the leaf GEP for the merged GEP op.
  Location loc;
};

/// Matches two pointer values as single-index GEP chains off a common base and
/// determines the merged GEP element type, index type, and no-wrap flags. When
/// all GEPs share an element type, `unitBytes` is 0 and indices are summed in
/// element units; when element types differ, `elemType` is the largest GEP
/// element type whose allocation size `unitBytes` divides every step in both
/// chains (falling back to `i8` with `unitBytes == 1`).
static FailureOr<GEPChainMatch> classifyGEPChains(Operation *anchor,
                                                  const DataLayout &dl,
                                                  Value trueVal,
                                                  Value falseVal) {
  GEPChainMatch match{
      /*base=*/nullptr,
      /*trueChain=*/{},
      /*falseChain=*/{},
      /*elemType=*/nullptr,
      /*indexType=*/nullptr,
      /*unitBytes=*/0,
      /*noWrapFlags=*/LLVM::GEPNoWrapFlags::none,
      /*loc=*/anchor->getLoc(),
  };
  match.base = findCommonGEPChainBase(trueVal, falseVal, match.trueChain,
                                      match.falseChain);
  if (!match.base)
    return failure();

  LLVM::GEPOp first = !match.trueChain.empty() ? match.trueChain.front()
                                               : match.falseChain.front();
  match.elemType = first.getElemType();
  match.noWrapFlags = first.getNoWrapFlags();
  match.loc = first.getLoc();
  bool mixedElemTypes = false;
  bool mixedDynamicWidths = false;
  bool invalidDynamicType = false;

  auto scan = [&](ArrayRef<LLVM::GEPOp> chain) {
    for (LLVM::GEPOp gep : chain) {
      if (gep.getElemType() != match.elemType)
        mixedElemTypes = true;
      match.noWrapFlags = match.noWrapFlags & gep.getNoWrapFlags();
      if (auto dynamicIndex = dyn_cast_if_present<Value>(gep.getIndices()[0])) {
        if (!isa<IntegerType>(dynamicIndex.getType())) {
          invalidDynamicType = true;
          continue;
        }
        if (!match.indexType)
          match.indexType = dynamicIndex.getType();
        else if (match.indexType != dynamicIndex.getType())
          mixedDynamicWidths = true;
      }
    }
  };
  scan(match.trueChain);
  scan(match.falseChain);
  bool isMultiHop = match.trueChain.size() > 1 || match.falseChain.size() > 1;
  // nuw/nusw do not compose across multi-hop chains; keep inbounds only if all
  // hops already carried it. Note that LLVM::GEPNoWrapFlags::inbounds includes
  // the nusw bit, so bitwise `&` alone would preserve standalone `nusw`.
  if (isMultiHop) {
    match.noWrapFlags = LLVM::bitEnumContainsAll(match.noWrapFlags,
                                                 LLVM::GEPNoWrapFlags::inbounds)
                            ? LLVM::GEPNoWrapFlags::inbounds
                            : LLVM::GEPNoWrapFlags::none;
  }

  if (invalidDynamicType)
    return failure();
  uint64_t ptrIndexBits =
      dl.getTypeIndexBitwidth(match.base.getType())
          .value_or(dl.getTypeSizeInBits(match.base.getType()).getFixedValue());
  Type ptrIndexType = IntegerType::get(anchor->getContext(), ptrIndexBits);
  if (!match.indexType || mixedDynamicWidths)
    match.indexType = ptrIndexType;
  auto indexIntType = cast<IntegerType>(match.indexType);
  // GEP sign-extends indices narrower than the pointer index width and
  // truncates wider ones before scaling/adding. Normalize to the pointer index
  // width when emitting arithmetic or when a static constant index would
  // truncate.
  if (indexIntType.getWidth() != ptrIndexBits) {
    bool needsNormalize = mixedElemTypes || isMultiHop;
    auto checkConstFits = [&](ArrayRef<LLVM::GEPOp> chain) {
      for (LLVM::GEPOp gep : chain) {
        if (auto attr = dyn_cast_if_present<IntegerAttr>(gep.getIndices()[0])) {
          int64_t val = attr.getValue().getSExtValue();
          if (!llvm::isIntN(indexIntType.getWidth(), val))
            needsNormalize = true;
        }
      }
    };
    if (!needsNormalize && indexIntType.getWidth() < ptrIndexBits) {
      checkConstFits(match.trueChain);
      checkConstFits(match.falseChain);
    }
    if (needsNormalize)
      match.indexType = ptrIndexType;
  }

  if (!mixedElemTypes)
    return match;

  SmallVector<LLVM::GEPOp> allGeps;
  llvm::append_range(allGeps, match.trueChain);
  llvm::append_range(allGeps, match.falseChain);
  for (LLVM::GEPOp gep : allGeps) {
    llvm::TypeSize size = dl.getTypeAllocSize(gep.getElemType());
    if (size.isScalable() || size.isZero())
      return failure();
  }

  Type bestType = IntegerType::get(anchor->getContext(), 8);
  int64_t bestBytes = 1;
  for (LLVM::GEPOp candidateGep : allGeps) {
    Type candidateType = candidateGep.getElemType();
    int64_t candidateBytes = static_cast<int64_t>(
        dl.getTypeAllocSize(candidateType).getFixedValue());
    // We seek the largest element size that divides every step (tested below),
    // not a divisor of the current best.
    if (candidateBytes <= bestBytes)
      continue;
    bool dividesAll = true;
    for (LLVM::GEPOp gep : allGeps) {
      int64_t stepBytes = static_cast<int64_t>(
          dl.getTypeAllocSize(gep.getElemType()).getFixedValue());
      auto index = gep.getIndices()[0];
      if (isa<Value>(index)) {
        if (stepBytes % candidateBytes != 0) {
          dividesAll = false;
          break;
        }
      } else {
        int64_t byteOffset =
            cast<IntegerAttr>(index).getValue().getSExtValue() * stepBytes;
        if (byteOffset % candidateBytes != 0) {
          dividesAll = false;
          break;
        }
      }
    }
    if (dividesAll) {
      bestType = candidateType;
      bestBytes = candidateBytes;
    }
  }
  match.elemType = bestType;
  match.unitBytes = bestBytes;
  return match;
}

/// Materializes the scalar index offset for `chain` in `indexType`. When
/// `unitBytes > 0`, each GEP step is scaled from its element allocation byte
/// size into multiples of `unitBytes`.
static Value materializeGEPChainOffset(PatternRewriter &rewriter, Location loc,
                                       const DataLayout &dl,
                                       ArrayRef<LLVM::GEPOp> chain,
                                       Type indexType, int64_t unitBytes) {
  if (chain.empty()) {
    return arith::ConstantOp::create(rewriter, loc, indexType,
                                     rewriter.getIntegerAttr(indexType, 0))
        .getResult();
  }
  int64_t denominator = unitBytes > 0 ? unitBytes : 1;
  Value total = nullptr;
  for (LLVM::GEPOp gep : llvm::reverse(chain)) {
    auto index = gep.getIndices()[0];
    int64_t stepBytes =
        unitBytes > 0
            ? static_cast<int64_t>(
                  dl.getTypeAllocSize(gep.getElemType()).getFixedValue())
            : 1;
    Value term;
    if (auto dynamicIndex = dyn_cast_if_present<Value>(index)) {
      if (dynamicIndex.getType() != indexType) {
        unsigned srcWidth =
            cast<IntegerType>(dynamicIndex.getType()).getWidth();
        unsigned dstWidth = cast<IntegerType>(indexType).getWidth();
        if (srcWidth < dstWidth)
          dynamicIndex =
              arith::ExtSIOp::create(rewriter, loc, indexType, dynamicIndex)
                  .getResult();
        else
          dynamicIndex =
              arith::TruncIOp::create(rewriter, loc, indexType, dynamicIndex)
                  .getResult();
      }
      int64_t scale = stepBytes / denominator;
      if (scale != 1) {
        Value scaleConstant =
            arith::ConstantOp::create(rewriter, loc, indexType,
                                      rewriter.getIntegerAttr(indexType, scale))
                .getResult();
        dynamicIndex =
            arith::MulIOp::create(rewriter, loc, dynamicIndex, scaleConstant)
                .getResult();
      }
      term = dynamicIndex;
    } else {
      int64_t scaledConst =
          (cast<IntegerAttr>(index).getValue().getSExtValue() * stepBytes) /
          denominator;
      term = arith::ConstantOp::create(
                 rewriter, loc, indexType,
                 rewriter.getIntegerAttr(indexType, scaledConst))
                 .getResult();
    }
    total = total
                ? arith::AddIOp::create(rewriter, loc, total, term).getResult()
                : term;
  }
  return total;
}

// The symmetric/nonsymmetric slice picks of MFEM kernels reach MLIR as a
// select over geps off one base: clang folds the constant slice indices
// into the addressing, and the conditional survives as pointer control
// flow. Sink the select back into the index so the address chain stays a
// single gep, which the view rebasing canonicalizations can see through.
struct SelectOfSameBaseGEPs : public OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp sel,
                                PatternRewriter &rewriter) const override {
    if (!isa<LLVM::LLVMPointerType>(sel.getType()))
      return failure();
    DataLayout dl = DataLayout::closest(sel);
    FailureOr<GEPChainMatch> match =
        classifyGEPChains(sel, dl, sel.getTrueValue(), sel.getFalseValue());
    if (failed(match))
      return failure();

    Location trueLoc = !match->trueChain.empty()
                           ? match->trueChain.front().getLoc()
                           : match->falseChain.front().getLoc();
    Location falseLoc = !match->falseChain.empty()
                            ? match->falseChain.front().getLoc()
                            : match->trueChain.front().getLoc();
    Value trueIndex =
        materializeGEPChainOffset(rewriter, trueLoc, dl, match->trueChain,
                                  match->indexType, match->unitBytes);
    Value falseIndex =
        materializeGEPChainOffset(rewriter, falseLoc, dl, match->falseChain,
                                  match->indexType, match->unitBytes);
    Value selectedIndex = arith::SelectOp::create(
        rewriter, sel.getLoc(), sel.getCondition(), trueIndex, falseIndex);
    rewriter.replaceOpWithNewOp<LLVM::GEPOp>(
        sel, sel.getType(), match->elemType, match->base,
        SmallVector<LLVM::GEPArg>{selectedIndex}, match->noWrapFlags);
    return success();
  }
};

// Clang lowers every CUDA __shared__ access through one generic-izing
// addrspacecast, and all gep arithmetic happens on the generic pointer.
// Sink the cast toward its uses - the cast does not change the pointed-at
// bytes, so the offsets are identical in either space - until it dies at a
// pointer2memref, whose view type already tolerates the space mismatch.
struct SinkAddrSpaceCastThroughGEP : public OpRewritePattern<LLVM::GEPOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(LLVM::GEPOp gep,
                                PatternRewriter &rewriter) const override {
    auto asc = gep.getBase().getDefiningOp<LLVM::AddrSpaceCastOp>();
    if (!asc)
      return failure();
    auto srcTy = cast<LLVM::LLVMPointerType>(asc.getArg().getType());
    SmallVector<LLVM::GEPArg> args;
    for (auto idx : gep.getIndices()) {
      if (auto v = dyn_cast_if_present<Value>(idx))
        args.push_back(v);
      else
        args.push_back(cast<IntegerAttr>(idx).getValue().getSExtValue());
    }
    auto newGep = LLVM::GEPOp::create(
        rewriter, gep.getLoc(),
        LLVM::LLVMPointerType::get(gep.getContext(), srcTy.getAddressSpace()),
        gep.getElemType(), asc.getArg(), args, gep.getNoWrapFlags());
    rewriter.replaceOpWithNewOp<LLVM::AddrSpaceCastOp>(gep, gep.getType(),
                                                       newGep);
    return success();
  }
};

struct Pointer2MemrefOfAddrSpaceCast
    : public OpRewritePattern<enzymexla::Pointer2MemrefOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(enzymexla::Pointer2MemrefOp p2m,
                                PatternRewriter &rewriter) const override {
    auto asc = p2m.getSource().getDefiningOp<LLVM::AddrSpaceCastOp>();
    if (!asc)
      return failure();
    rewriter.replaceOpWithNewOp<enzymexla::Pointer2MemrefOp>(p2m, p2m.getType(),
                                                             asc.getArg());
    return success();
  }
};

/// Whether a value is a constant, or a result of an if of flavour IfT with an
/// else region whose arms yield such values again: a choice between
/// constants, however many ways.
template <typename IfT> static bool isBranchedChoiceOfConstants(Value value) {
  SmallVector<Value> worklist{value};
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    Attribute cst;
    if (matchPattern(current, m_Constant(&cst)))
      continue;
    auto result = dyn_cast<OpResult>(current);
    if (!result || !isa<IfT>(result.getOwner()) ||
        result.getOwner()->getRegion(1).empty())
      return false;
    for (Region &arm : result.getOwner()->getRegions())
      worklist.push_back(
          arm.front().getTerminator()->getOperand(result.getResultNumber()));
  }
  return true;
}

/// Builds an if of the same flavour and condition with new result types.
static scf::IfOp createLikeIf(PatternRewriter &rewriter, scf::IfOp ifOp,
                              TypeRange types) {
  return scf::IfOp::create(rewriter, ifOp.getLoc(), types, ifOp.getCondition(),
                           /*withElseRegion=*/true);
}
static affine::AffineIfOp createLikeIf(PatternRewriter &rewriter,
                                       affine::AffineIfOp ifOp,
                                       TypeRange types) {
  return affine::AffineIfOp::create(rewriter, ifOp.getLoc(), types,
                                    ifOp.getIntegerSet(), ifOp.getOperands(),
                                    /*withElseRegion=*/true);
}

static void createLikeYield(PatternRewriter &rewriter, Location loc, scf::IfOp,
                            ValueRange values) {
  scf::YieldOp::create(rewriter, loc, values);
}
static void createLikeYield(PatternRewriter &rewriter, Location loc,
                            affine::AffineIfOp, ValueRange values) {
  affine::AffineYieldOp::create(rewriter, loc, values);
}

/// An op over what a branch chose between constants is the branch choosing
/// between the op's own results: the op rides into the arms, where it meets a
/// constant and folds, and the branch grows a result for it. What the branch
/// chose then reaches the op's users as the branch's own result rather than
/// at the far end of some arithmetic, which is how an index reaches an access
/// for split-branched-accesses. An arm may choose again through a further
/// branch: the op's copy in that arm is such an op over a branch itself, and
/// sinks in turn. The branch's other users keep its results as they were.
template <typename OpT, typename IfT>
struct SinkThroughIfOfConstants : public OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    // One operand comes from the branch and the rest are constants, so each
    // arm folds to a constant of its own.
    OpResult branched;
    for (Value operand : op->getOperands()) {
      Attribute cst;
      if (matchPattern(operand, m_Constant(&cst)))
        continue;
      auto res = dyn_cast<OpResult>(operand);
      if (branched || !res || !isa<IfT>(res.getOwner()))
        return failure();
      branched = res;
    }
    if (!branched)
      return failure();
    auto ifOp = cast<IfT>(branched.getOwner());
    if (ifOp->getRegion(1).empty())
      return failure();
    // The regions of both flavours of if are the arms, in order.
    unsigned resultNo = branched.getResultNumber();
    for (unsigned arm = 0; arm < 2; ++arm)
      if (!isBranchedChoiceOfConstants<IfT>(
              ifOp->getRegion(arm).front().getTerminator()->getOperand(
                  resultNo)))
        return failure();

    // The branch grown by the op's results: the arms move over, and each
    // yields the op over what it chose. The constants the op reads come
    // along, since the arm may stand before their definitions. A result the
    // op was the only user of goes at the same time.
    bool consumed = branched.hasOneUse();
    SmallVector<Type> types;
    for (auto [index, type] : llvm::enumerate(ifOp->getResultTypes()))
      if (!consumed || index != resultNo)
        types.push_back(type);
    llvm::append_range(types, op->getResultTypes());
    rewriter.setInsertionPoint(ifOp);
    auto grown = createLikeIf(rewriter, ifOp, types);
    for (unsigned arm = 0; arm < 2; ++arm) {
      Block *block = &grown->getRegion(arm).front();
      rewriter.mergeBlocks(&ifOp->getRegion(arm).front(), block);
      Operation *yield = block->getTerminator();
      rewriter.setInsertionPoint(yield);
      IRMapping map;
      map.map(branched, yield->getOperand(resultNo));
      for (Value operand : op->getOperands())
        if (operand != branched)
          map.map(operand,
                  rewriter.clone(*operand.getDefiningOp())->getResult(0));
      Operation *cloned = rewriter.clone(*op.getOperation(), map);
      rewriter.modifyOpInPlace(yield, [&] {
        if (consumed)
          yield->eraseOperand(resultNo);
        yield->insertOperands(yield->getNumOperands(), cloned->getResults());
      });
    }
    unsigned numKept = ifOp->getNumResults() - consumed;
    rewriter.replaceOp(op, grown->getResults().drop_front(numKept));
    unsigned kept = 0;
    for (auto [index, result] : llvm::enumerate(ifOp->getResults()))
      if (!consumed || index != resultNo)
        rewriter.replaceAllUsesWith(result, grown->getResult(kept++));
    rewriter.eraseOp(ifOp);
    return success();
  }
};

/// The select counterpart: an op over a DAG of i1 selects between constants is
/// the same select DAG over the folded constant results at its leaves. Fold
/// eagerly at every leaf and rebuild the selects in one step so no unfolded op
/// sits under a select; if any leaf fails to fold to a constant, leave the op
/// where it is.
template <typename OpT>
struct SinkThroughSelectOfConstants : public OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Attribute> operandAttributes(op->getNumOperands());
    arith::SelectOp selectOp;
    unsigned selectedIndex = 0;
    for (OpOperand &opOperand : op->getOpOperands()) {
      unsigned operandNumber = opOperand.getOperandNumber();
      Value operand = opOperand.get();
      if (matchPattern(operand, m_Constant(&operandAttributes[operandNumber])))
        continue;
      // Match a single i1 arith.select operand with all other operands
      // constant: fail if a non-constant operand is not a select, or if a
      // previous operand already matched a select.
      arith::SelectOp definingSelect = operand.getDefiningOp<arith::SelectOp>();
      if (selectOp || !definingSelect)
        return failure();
      selectOp = definingSelect;
      selectedIndex = operandNumber;
    }
    if (!selectOp || !selectOp.getCondition().getType().isInteger(1))
      return failure();

    SmallVector<arith::SelectOp> postOrder;
    SmallVector<Value> leafOrder;
    DenseMap<Value, OpFoldResult> foldedLeaves;
    DenseSet<Value> visited;
    DenseSet<Value> finished;
    SmallVector<OpFoldResult> foldResults;
    SmallVector<std::pair<Value, bool>> worklist{{selectOp.getResult(), false}};
    while (!worklist.empty()) {
      auto [current, childrenVisited] = worklist.pop_back_val();
      if (childrenVisited) {
        if (finished.insert(current).second)
          postOrder.push_back(current.getDefiningOp<arith::SelectOp>());
        continue;
      }
      if (foldedLeaves.contains(current) || finished.contains(current))
        continue;
      // Reject cyclic SSA uses in unreachable blocks.
      if (visited.contains(current))
        return failure();
      if (matchPattern(current,
                       m_Constant(&operandAttributes[selectedIndex]))) {
        foldResults.clear();
        if (failed(op->fold(operandAttributes, foldResults)) ||
            foldResults.size() != 1)
          return failure();
        OpFoldResult foldResult = foldResults[0];
        // Identity/absorbing folders (e.g. addi(x, 0) -> x, muli(x, 0) -> 0)
        // return one of op's SSA operands instead of an Attribute; substitute
        // the leaf for the selected operand and accept only constant Values.
        if (auto foldedValue = dyn_cast_if_present<Value>(foldResult)) {
          if (foldedValue == selectOp.getResult())
            foldResult = current;
          else if (!matchPattern(foldedValue, m_Constant()))
            return failure();
        } else {
          auto foldedAttribute = dyn_cast_if_present<Attribute>(foldResult);
          if (!foldedAttribute || !arith::ConstantOp::isBuildableWith(
                                      foldedAttribute, op.getType()))
            return failure();
        }
        // Keep deterministic use-def discovery order rather than iterating the
        // pointer-hashed DenseMap. Block order in the parent region does not
        // matter: all new ops are emitted at op, and every leaf and select
        // condition transitively dominates op along CFG paths.
        foldedLeaves[current] = foldResult;
        leafOrder.push_back(current);
        continue;
      }
      arith::SelectOp innerSelect = current.getDefiningOp<arith::SelectOp>();
      if (!innerSelect || !innerSelect.getCondition().getType().isInteger(1))
        return failure();
      visited.insert(current);
      worklist.emplace_back(current, true);
      worklist.emplace_back(innerSelect.getFalseValue(), false);
      worklist.emplace_back(innerSelect.getTrueValue(), false);
    }

    rewriter.setInsertionPoint(op);
    DenseMap<Attribute, Value> materializedConstants;
    DenseMap<Value, Value> mappedValues;
    for (Value leaf : leafOrder) {
      OpFoldResult foldResult = foldedLeaves.lookup(leaf);
      // Identity/absorbing folds above keep an existing constant Value.
      if (auto foldedValue = dyn_cast<Value>(foldResult)) {
        mappedValues[leaf] = foldedValue;
        continue;
      }
      Attribute foldedAttribute = cast<Attribute>(foldResult);
      Value materialized = materializedConstants.lookup(foldedAttribute);
      if (!materialized) {
        // Materialized right before op, ahead of all rebuilt selects below and
        // op's own replacement, so a constant shared across leaves dominates
        // every use.
        arith::ConstantOp constantOp = arith::ConstantOp::materialize(
            rewriter, foldedAttribute, op.getType(), op.getLoc());
        assert(constantOp &&
               "verified buildable constant failed to materialize");
        materialized = constantOp.getResult();
        materializedConstants[foldedAttribute] = materialized;
      }
      mappedValues[leaf] = materialized;
    }

    for (arith::SelectOp innerSelect : postOrder) {
      Value trueValue = mappedValues.lookup(innerSelect.getTrueValue());
      Value falseValue = mappedValues.lookup(innerSelect.getFalseValue());
      assert(trueValue && falseValue && "missing mapped select arm");
      if (trueValue == falseValue) {
        mappedValues[innerSelect.getResult()] = trueValue;
        continue;
      }
      mappedValues[innerSelect.getResult()] =
          arith::SelectOp::create(rewriter, op.getLoc(),
                                  innerSelect.getCondition(), trueValue,
                                  falseValue)
              .getResult();
    }

    rewriter.replaceOp(op, mappedValues.lookup(selectOp.getResult()));
    return success();
  }
};

/// The if counterpart of SelectOfSameBaseGEPs: arms that index one base
/// differently choose the index instead, with a constant index materialized
/// where the gep kept it in an attribute.
template <typename IfT> struct IfOfSameBaseGEPs : public OpRewritePattern<IfT> {
  using OpRewritePattern<IfT>::OpRewritePattern;

  LogicalResult matchAndRewrite(IfT ifOp,
                                PatternRewriter &rewriter) const override {
    if (ifOp->getNumResults() == 0 || ifOp.getElseRegion().empty())
      return failure();
    Operation *thenY = ifOp.getThenRegion().front().getTerminator();
    Operation *elseY = ifOp.getElseRegion().front().getTerminator();

    DataLayout dl = DataLayout::closest(ifOp);
    SmallVector<Type> newTypes;
    SmallVector<std::optional<GEPChainMatch>> matches(ifOp->getNumResults());
    bool any = false;
    for (auto [i, res] : llvm::enumerate(ifOp->getResults())) {
      newTypes.push_back(res.getType());
      FailureOr<GEPChainMatch> match = classifyGEPChains(
          ifOp, dl, thenY->getOperand(i), elseY->getOperand(i));
      if (failed(match))
        continue;
      newTypes[i] = match->indexType;
      matches[i] = std::move(*match);
      any = true;
    }
    if (!any)
      return failure();

    auto newIf = createLikeIf(rewriter, ifOp, newTypes);
    for (unsigned r = 0; r < 2; ++r) {
      Region &from = r ? ifOp.getElseRegion() : ifOp.getThenRegion();
      Region &to = r ? newIf.getElseRegion() : newIf.getThenRegion();
      rewriter.inlineRegionBefore(from, to, to.begin());
      rewriter.eraseBlock(&to.back());
      Operation *y = to.front().getTerminator();
      SmallVector<Value> ops(y->getOperands());
      for (auto [i, match] : llvm::enumerate(matches)) {
        if (!match)
          continue;
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(y);
        ArrayRef<LLVM::GEPOp> chain = r ? match->falseChain : match->trueChain;
        ops[i] = materializeGEPChainOffset(rewriter, ifOp.getLoc(), dl, chain,
                                           match->indexType, match->unitBytes);
      }
      rewriter.modifyOpInPlace(y, [&] { y->setOperands(ops); });
    }

    rewriter.setInsertionPointAfter(newIf);
    SmallVector<Value> results;
    for (auto [i, match] : llvm::enumerate(matches)) {
      Value v = newIf->getResult(i);
      if (match) {
        // Neither arm's guarantees hold on the other's path.
        v = LLVM::GEPOp::create(rewriter, match->loc,
                                ifOp.getResult(i).getType(), match->elemType,
                                match->base, SmallVector<LLVM::GEPArg>{v},
                                match->noWrapFlags)
                .getResult();
      }
      results.push_back(v);
    }
    rewriter.replaceOp(ifOp, results);
    return success();
  }
};

template <typename IfT>
struct IfOfDifferentBaseGEPs : public OpRewritePattern<IfT> {
  using OpRewritePattern<IfT>::OpRewritePattern;

  LogicalResult matchAndRewrite(IfT ifOp,
                                PatternRewriter &rewriter) const override {
    if (ifOp->getNumResults() == 0 || ifOp.getElseRegion().empty())
      return failure();
    Operation *thenY = ifOp.getThenRegion().front().getTerminator();
    Operation *elseY = ifOp.getElseRegion().front().getTerminator();

    SmallVector<Type> newTypes;
    SmallVector<LLVM::GEPOp> tmpl(ifOp->getNumResults(), nullptr);
    SmallVector<LLVM::GEPOp> other(ifOp->getNumResults(), nullptr);
    bool any = false;
    for (auto [i, res] : llvm::enumerate(ifOp->getResults())) {
      newTypes.push_back(res.getType());
      auto t = dyn_cast_if_present<LLVM::GEPOp>(
          thenY->getOperand(i).getDefiningOp());
      auto f = dyn_cast_if_present<LLVM::GEPOp>(
          elseY->getOperand(i).getDefiningOp());
      if (!t || !f || !gepsDifferOnlyInBase(t, f))
        continue;
      tmpl[i] = t;
      other[i] = f;
      newTypes[i] = t.getBase().getType();
      any = true;
    }
    if (!any)
      return failure();

    auto newIf = createLikeIf(rewriter, ifOp, newTypes);
    for (unsigned r = 0; r < 2; ++r) {
      Region &from = r ? ifOp.getElseRegion() : ifOp.getThenRegion();
      Region &to = r ? newIf.getElseRegion() : newIf.getThenRegion();
      rewriter.inlineRegionBefore(from, to, to.begin());
      rewriter.eraseBlock(&to.back());
      Operation *y = to.front().getTerminator();
      SmallVector<Value> ops(y->getOperands());
      for (auto [i, g] : llvm::enumerate(tmpl))
        if (g)
          ops[i] = cast<LLVM::GEPOp>(ops[i].getDefiningOp()).getBase();
      rewriter.modifyOpInPlace(y, [&] { y->setOperands(ops); });
    }

    rewriter.setInsertionPointAfter(newIf);
    SmallVector<Value> results;
    for (auto [i, g] : llvm::enumerate(tmpl)) {
      Value v = newIf->getResult(i);
      if (g) {
        auto cloned = cast<LLVM::GEPOp>(rewriter.clone(*g.getOperation()));
        cloned.setOperand(0, v);
        // Neither arm's guarantees hold on the other's path.
        cloned.setNoWrapFlags(g.getNoWrapFlags() & other[i].getNoWrapFlags());
        // inrange is legal only on a constant GEP, which one with a chosen
        // base is not (C++ vtable addresses carry it).
        cloned.removeInrangeAttr();
        v = cloned.getResult();
      }
      results.push_back(v);
    }
    rewriter.replaceOp(ifOp, results);
    return success();
  }
};

/// The select twin. A pointer result means the condition is a scalar i1: a
/// shaped condition selects elementwise and would need a shaped result.
struct SelectOfDifferentBaseGEPs : public OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp sel,
                                PatternRewriter &rewriter) const override {
    if (!isa<LLVM::LLVMPointerType>(sel.getType()))
      return failure();
    auto t = sel.getTrueValue().getDefiningOp<LLVM::GEPOp>();
    auto f = sel.getFalseValue().getDefiningOp<LLVM::GEPOp>();
    if (!t || !f || !gepsDifferOnlyInBase(t, f))
      return failure();
    Value base =
        arith::SelectOp::create(rewriter, sel.getLoc(), sel.getCondition(),
                                t.getBase(), f.getBase())
            .getResult();
    auto cloned = cast<LLVM::GEPOp>(rewriter.clone(*t.getOperation()));
    cloned.setOperand(0, base);
    cloned.setNoWrapFlags(t.getNoWrapFlags() & f.getNoWrapFlags());
    cloned.removeInrangeAttr();
    rewriter.replaceOp(sel, cloned.getResult());
    return success();
  }
};

// Whether nothing can observe the address itself: every use either reads or
// writes the pointed-to memory, or carries the pointer somewhere that is in
// turn only dereferenced. A comparison, an escape into a call, or a store of
// the pointer as a value all answer no.
static bool onlyDereferenced(Value root) {
  SmallVector<Value> todo{root};
  SmallPtrSet<Value, 8> seen;
  while (!todo.empty()) {
    Value v = todo.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (auto gep = dyn_cast<LLVM::GEPOp>(user)) {
        if (use.get() != gep.getBase())
          return false;
        todo.push_back(gep.getResult());
      } else if (isa<LLVM::AddrSpaceCastOp, LLVM::BitcastOp>(user)) {
        todo.push_back(user->getResult(0));
      } else if (auto sel = dyn_cast<arith::SelectOp>(user)) {
        if (use.get() == sel.getCondition())
          return false;
        todo.push_back(sel.getResult());
      } else if (auto p2m = dyn_cast<enzymexla::Pointer2MemrefOp>(user)) {
        todo.push_back(p2m.getResult());
      } else if (auto m2p = dyn_cast<enzymexla::Memref2PointerOp>(user)) {
        todo.push_back(m2p.getResult());
      } else if (isa<affine::AffineYieldOp, scf::YieldOp>(user)) {
        // Yielded out of a branch, the pointer becomes that branch's result.
        Operation *parent = user->getParentOp();
        if (!isa<affine::AffineIfOp, scf::IfOp>(parent))
          return false;
        todo.push_back(parent->getResult(use.getOperandNumber()));
      } else if (isa<LLVM::LoadOp, affine::AffineLoadOp, memref::LoadOp>(
                     user)) {
        // Reads the pointed-to memory, never the pointer.
      } else if (auto store = dyn_cast<LLVM::StoreOp>(user)) {
        if (use.get() == store.getValue())
          return false;
      } else if (auto store = dyn_cast<affine::AffineStoreOp>(user)) {
        if (use.get() == store.getValueToStore())
          return false;
      } else if (auto store = dyn_cast<memref::StoreOp>(user)) {
        if (use.get() == store.getValueToStore())
          return false;
      } else if (auto rmw = dyn_cast<LLVM::AtomicRMWOp>(user)) {
        if (use.get() != rmw.getPtr())
          return false;
      } else if (auto rmw = dyn_cast<memref::AtomicRMWOp>(user)) {
        if (use.get() != rmw.getMemref())
          return false;
      } else if (auto rmw = dyn_cast<enzyme::AtomicRMWOp>(user)) {
        if (use.get() != rmw.getMemref())
          return false;
      } else if (auto rmw = dyn_cast<enzyme::AffineAtomicRMWOp>(user)) {
        if (use.get() != rmw.getMemref())
          return false;
      } else if (isa<LLVM::MemsetOp, LLVM::MemsetInlineOp, LLVM::MemcpyOp,
                     LLVM::MemcpyInlineOp, LLVM::MemmoveOp>(user)) {
        // Fills or copies the pointed-to memory, through either end.
      } else {
        return false;
      }
    }
  }
  return true;
}

// A pointer that is only ever dereferenced cannot tell a null apart from any
// other address: the null arm can only fault. So a select of a null with a
// real pointer, whose result reaches nothing but loads and stores, is the
// real pointer.
struct SelectOfNullPointer : public OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp sel,
                                PatternRewriter &rewriter) const override {
    if (!isa<LLVM::LLVMPointerType>(sel.getType()))
      return failure();
    bool trueNull = sel.getTrueValue().getDefiningOp<LLVM::ZeroOp>() != nullptr;
    bool falseNull =
        sel.getFalseValue().getDefiningOp<LLVM::ZeroOp>() != nullptr;
    if (trueNull == falseNull)
      return failure();
    if (!onlyDereferenced(sel.getResult()))
      return failure();
    rewriter.replaceOp(sel,
                       trueNull ? sel.getFalseValue() : sel.getTrueValue());
    return success();
  }
};

// The same fold where the guard is a branch rather than a select. The kept
// arm has to be defined outside the branch: a value computed inside it is not
// available where the result is used.
template <typename IfT> struct IfOfNullPointer : public OpRewritePattern<IfT> {
  using OpRewritePattern<IfT>::OpRewritePattern;

  LogicalResult matchAndRewrite(IfT ifOp,
                                PatternRewriter &rewriter) const override {
    Operation *op = ifOp;
    if (op->getNumResults() == 0 || op->getNumRegions() != 2 ||
        op->getRegion(0).empty() || op->getRegion(1).empty())
      return failure();
    Operation *thenTerm = op->getRegion(0).front().getTerminator();
    Operation *elseTerm = op->getRegion(1).front().getTerminator();
    if (thenTerm->getNumOperands() != op->getNumResults() ||
        elseTerm->getNumOperands() != op->getNumResults())
      return failure();

    auto definedOutside = [&](Value v) {
      if (Operation *def = v.getDefiningOp())
        return !op->isAncestor(def);
      return !op->isAncestor(cast<BlockArgument>(v).getOwner()->getParentOp());
    };

    bool changed = false;
    for (auto [i, res] : llvm::enumerate(op->getResults())) {
      if (!isa<LLVM::LLVMPointerType>(res.getType()) || res.use_empty())
        continue;
      Value tv = thenTerm->getOperand(i), fv = elseTerm->getOperand(i);
      bool trueNull = tv.getDefiningOp<LLVM::ZeroOp>() != nullptr;
      bool falseNull = fv.getDefiningOp<LLVM::ZeroOp>() != nullptr;
      if (trueNull == falseNull)
        continue;
      Value keep = trueNull ? fv : tv;
      if (!definedOutside(keep) || !onlyDereferenced(res))
        continue;
      rewriter.replaceAllUsesWith(res, keep);
      changed = true;
    }
    if (!changed)
      return failure();
    if (wouldOpBeTriviallyDead(op))
      rewriter.eraseOp(op);
    return success();
  }
};

// Scratch declared as one aggregate value (a union wrapping a register array)
// reaches the memref world as a memref of an LLVM struct whose only consumers
// cast it straight back to a pointer. Padding-free and single-leaf-typed, that
// is flat scalar scratch, and the pointer round trip then folds to a view.
struct FlattenAggregateAlloca : public OpRewritePattern<memref::AllocaOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocaOp alloca,
                                PatternRewriter &rewriter) const override {
    MemRefType MT = alloca.getType();
    if (!isa<LLVM::LLVMStructType, LLVM::LLVMArrayType>(MT.getElementType()) ||
        !MT.hasStaticShape() || !MT.getLayout().isIdentity())
      return failure();
    SmallVector<SmallVector<int64_t>> paths;
    std::optional<Type> leaf = enzyme::homogeneousLeaves(
        MT.getElementType(), DataLayout::closest(alloca), paths);
    if (!leaf)
      return failure();
    if (!llvm::all_of(alloca->getUsers(),
                      llvm::IsaPred<enzymexla::Memref2PointerOp>))
      return failure();

    auto NT =
        MemRefType::get({(int64_t)paths.size() * MT.getNumElements()}, *leaf,
                        MemRefLayoutAttrInterface{}, MT.getMemorySpace());
    auto flat = memref::AllocaOp::create(rewriter, alloca.getLoc(), NT,
                                         alloca.getAlignmentAttr());
    for (Operation *user : llvm::make_early_inc_range(alloca->getUsers())) {
      rewriter.setInsertionPoint(user);
      rewriter.replaceOpWithNewOp<enzymexla::Memref2PointerOp>(
          user, user->getResult(0).getType(), flat);
    }
    rewriter.eraseOp(alloca);
    return success();
  }
};

// A store of undef or poison leaves the memory holding any value, and what
// it held before is one of those, so the store does nothing.
// dim3 packing replicates a launch dimension into both halves of an i64 as
// x * 0x100000001; the low half comes back through a trunc and the high half
// through a shift. Truncation distributes over multiplication, so the low
// half of x * c is trunc(x) when c is 1 modulo the truncated width.
struct TruncOfMulByOneModWidth : public OpRewritePattern<arith::TruncIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::TruncIOp trunc,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(trunc.getType());
    auto mul = trunc.getIn().getDefiningOp<arith::MulIOp>();
    APInt c;
    if (!type || !mul || !matchPattern(mul.getRhs(), m_ConstantInt(&c)) ||
        !c.trunc(type.getWidth()).isOne())
      return failure();
    rewriter.replaceOpWithNewOp<arith::TruncIOp>(trunc, type, mul.getLhs());
    return success();
  }
};

// The high half: x * (2^k + 1) = (x << k) + x, and the two terms do not
// overlap when x is zero-extended from at most k bits and the sum fits, so
// shifting the product right by k gives x back.
struct ShiftOfMulByShiftPlusOne : public OpRewritePattern<arith::ShRUIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ShRUIOp shift,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(shift.getType());
    auto mul = shift.getLhs().getDefiningOp<arith::MulIOp>();
    APInt c, k;
    if (!type || !mul || !matchPattern(mul.getRhs(), m_ConstantInt(&c)) ||
        !matchPattern(shift.getRhs(), m_ConstantInt(&k)))
      return failure();
    auto ext = mul.getLhs().getDefiningOp<arith::ExtUIOp>();
    auto inType =
        ext ? dyn_cast<IntegerType>(ext.getIn().getType()) : IntegerType();
    if (!inType || k.uge(type.getWidth()))
      return failure();
    unsigned by = k.getZExtValue();
    if (inType.getWidth() > by || by + inType.getWidth() > type.getWidth() ||
        c != APInt(type.getWidth(), 1).shl(by) + 1)
      return failure();
    rewriter.replaceOpWithNewOp<arith::ExtUIOp>(shift, type, ext.getIn());
    return success();
  }
};

// dim3 packing with two distinct dims arrives as a disjoint or, x | (y << 32)
// or (y << 32) | c, and each half is read back with a trunc or a shift. The
// folds below take the packing apart: a truncation drops a side shifted past
// its width (TruncOrConst above drops a constant side the same way), a shift
// by k of an or with a side shifted in by k without loss yields that side,
// and a value zero-extended from at most k bits shifted right by k is zero.
static bool zeroExtendedWithin(Value v, unsigned bits) {
  auto ext = v.getDefiningOp<arith::ExtUIOp>();
  auto in = ext ? dyn_cast<IntegerType>(ext.getIn().getType()) : IntegerType();
  return in && in.getWidth() <= bits;
}

// The value `v` is `z << by` with no set bit shifted out, so that shifting
// back right by `by` recovers `z`: either the shift says so (nuw) or `z` is
// zero-extended from bits that fit under the shift.
static Value shiftedInBy(Value v, unsigned by) {
  auto shl = v.getDefiningOp<arith::ShLIOp>();
  APInt k;
  if (!shl || !matchPattern(shl.getRhs(), m_ConstantInt(&k)) || k != by)
    return nullptr;
  unsigned width = cast<IntegerType>(shl.getType()).getWidth();
  if (bitEnumContainsAll(shl.getOverflowFlags(),
                         arith::IntegerOverflowFlags::nuw) ||
      zeroExtendedWithin(shl.getLhs(), width - by))
    return shl.getLhs();
  return nullptr;
}

struct TruncOfOrWithShiftedOut : public OpRewritePattern<arith::TruncIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::TruncIOp trunc,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(trunc.getType());
    auto orOp = trunc.getIn().getDefiningOp<arith::OrIOp>();
    if (!type || !orOp)
      return failure();
    for (Value side : {orOp.getLhs(), orOp.getRhs()}) {
      auto shl = side.getDefiningOp<arith::ShLIOp>();
      APInt k;
      if (!shl || !matchPattern(shl.getRhs(), m_ConstantInt(&k)) ||
          k.ult(type.getWidth()))
        continue;
      Value other = side == orOp.getLhs() ? orOp.getRhs() : orOp.getLhs();
      rewriter.modifyOpInPlace(trunc,
                               [&] { trunc.getInMutable().assign(other); });
      return success();
    }
    return failure();
  }
};

struct ShiftOfOrWithShiftedIn : public OpRewritePattern<arith::ShRUIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ShRUIOp shift,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(shift.getType());
    auto orOp = shift.getLhs().getDefiningOp<arith::OrIOp>();
    APInt k;
    if (!type || !orOp || !matchPattern(shift.getRhs(), m_ConstantInt(&k)) ||
        k.uge(type.getWidth()))
      return failure();
    unsigned by = k.getZExtValue();
    for (Value side : {orOp.getLhs(), orOp.getRhs()}) {
      Value other = side == orOp.getLhs() ? orOp.getRhs() : orOp.getLhs();
      Value in = shiftedInBy(side, by);
      if (!in)
        continue;
      Value rest = arith::ShRUIOp::create(rewriter, shift.getLoc(), other,
                                          shift.getRhs());
      rewriter.replaceOpWithNewOp<arith::OrIOp>(shift, in, rest);
      return success();
    }
    return failure();
  }
};

struct ShiftOfNarrowZeroExtended : public OpRewritePattern<arith::ShRUIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ShRUIOp shift,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(shift.getType());
    APInt k;
    if (!type || !matchPattern(shift.getRhs(), m_ConstantInt(&k)) ||
        k.uge(type.getWidth()) ||
        !zeroExtendedWithin(shift.getLhs(), k.getZExtValue()))
      return failure();
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        shift, rewriter.getIntegerAttr(type, 0));
    return success();
  }
};

// A logical right shift distributes over an or with a constant side, so the
// halves of a packed value with a constant half come apart: (x | C) >> k is
// (x >> k) | (C >> k), and the narrow half shifts away entirely.
struct ShiftOfOrWithConstant : public OpRewritePattern<arith::ShRUIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ShRUIOp shift,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<IntegerType>(shift.getType());
    auto orOp = shift.getLhs().getDefiningOp<arith::OrIOp>();
    APInt c, k;
    if (!type || !orOp || !matchPattern(shift.getRhs(), m_ConstantInt(&k)) ||
        k.uge(type.getWidth()))
      return failure();
    Value other;
    if (matchPattern(orOp.getRhs(), m_ConstantInt(&c)))
      other = orOp.getLhs();
    else if (matchPattern(orOp.getLhs(), m_ConstantInt(&c)))
      other = orOp.getRhs();
    else
      return failure();
    Value shifted =
        arith::ShRUIOp::create(rewriter, shift.getLoc(), other, shift.getRhs());
    Value constant = arith::ConstantOp::create(
        rewriter, shift.getLoc(), rewriter.getIntegerAttr(type, c.lshr(k)));
    rewriter.replaceOpWithNewOp<arith::OrIOp>(shift, shifted, constant);
    return success();
  }
};

// max(min(a, c), min(b, c)) is min(max(a, b), c), and dually for min of
// maxes: the shared clamp moves outside, where a bound on the value is the
// clamp's whether or not a and b are bounded.
template <typename OuterT, typename InnerT>
struct OuterOfInnersBySharedOperand : public OpRewritePattern<OuterT> {
  using OpRewritePattern<OuterT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OuterT outer,
                                PatternRewriter &rewriter) const override {
    auto lhs = outer.getLhs().template getDefiningOp<InnerT>();
    auto rhs = outer.getRhs().template getDefiningOp<InnerT>();
    if (!lhs || !rhs)
      return failure();
    for (Value shared : {lhs.getLhs(), lhs.getRhs()}) {
      Value a = shared == lhs.getLhs() ? lhs.getRhs() : lhs.getLhs();
      Value b;
      if (shared == rhs.getLhs())
        b = rhs.getRhs();
      else if (shared == rhs.getRhs())
        b = rhs.getLhs();
      else
        continue;
      Value inner = OuterT::create(rewriter, outer.getLoc(), a, b);
      rewriter.replaceOpWithNewOp<InnerT>(outer, inner, shared);
      return success();
    }
    return failure();
  }
};

struct StoreOfUndef
    : public OpInterfaceRewritePattern<enzyme::StoreLikeInterface> {
  using OpInterfaceRewritePattern::OpInterfaceRewritePattern;

  LogicalResult matchAndRewrite(enzyme::StoreLikeInterface store,
                                PatternRewriter &rewriter) const override {
    Operation *value = store.getStoredValue().getDefiningOp();
    if (!isa_and_nonnull<LLVM::UndefOp, LLVM::PoisonOp, ub::PoisonOp>(value))
      return failure();
    rewriter.eraseOp(store);
    return success();
  }
};

// Replace a while loop whose exit test is decided by its second evaluation by
//   before(inits); if (condition) { after; before(yields) }
static void unrollWhileTwice(scf::WhileOp whileOp, PatternRewriter &rewriter) {
  Block &before = whileOp.getBefore().front();
  Block &after = whileOp.getAfter().front();
  scf::ConditionOp conditionOp = whileOp.getConditionOp();
  scf::YieldOp yieldOp = whileOp.getYieldOp();
  Location loc = whileOp.getLoc();
  IRMapping firstEvaluation;
  for (auto [blockArg, init] :
       llvm::zip(before.getArguments(), whileOp.getInits()))
    firstEvaluation.map(blockArg, init);
  for (Operation &op : before.without_terminator())
    rewriter.clone(op, firstEvaluation);
  Value firstCondition =
      firstEvaluation.lookupOrDefault(conditionOp.getCondition());
  SmallVector<Value> firstForwarded;
  for (Value value : conditionOp.getArgs())
    firstForwarded.push_back(firstEvaluation.lookupOrDefault(value));

  auto ifOp = scf::IfOp::create(
      rewriter, loc, firstCondition,
      [&](OpBuilder &builder, Location loc) {
        IRMapping secondEvaluation;
        for (auto [afterArg, forwarded] :
             llvm::zip(after.getArguments(), firstForwarded))
          secondEvaluation.map(afterArg, forwarded);
        for (Operation &op : after.without_terminator())
          builder.clone(op, secondEvaluation);
        for (auto [blockArg, yielded] :
             llvm::zip(before.getArguments(), yieldOp.getOperands()))
          secondEvaluation.map(blockArg,
                               secondEvaluation.lookupOrDefault(
                                   firstEvaluation.lookupOrDefault(yielded)));
        for (Operation &op : before.without_terminator())
          builder.clone(op, secondEvaluation);
        SmallVector<Value> secondForwarded;
        for (Value value : conditionOp.getArgs())
          secondForwarded.push_back(secondEvaluation.lookupOrDefault(value));
        scf::YieldOp::create(builder, loc, secondForwarded);
      },
      [&](OpBuilder &builder, Location loc) {
        scf::YieldOp::create(builder, loc, firstForwarded);
      });
  rewriter.replaceOp(whileOp, ifOp.getResults());
}

// A while loop whose exit test reads only values from outside the loop and
// carried arguments yielded values from outside the loop decides the same
// way on every evaluation after the first: the second evaluation sees the
// values every later one would, so it either exits or the loop never would.
// A kernel does not run forever (host code may), so inside a GPU wrapper the
// loop is
//   before(inits); if (condition) { after; before(yields) }
struct UnrollWhileWithInvariantExit : public OpRewritePattern<scf::WhileOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::WhileOp whileOp,
                                PatternRewriter &rewriter) const override {
    if (!whileOp->getParentOfType<enzymexla::GPUWrapperOp>())
      return failure();
    Block &before = whileOp.getBefore().front();
    Block &after = whileOp.getAfter().front();
    scf::ConditionOp conditionOp = whileOp.getConditionOp();
    scf::YieldOp yieldOp = whileOp.getYieldOp();

    auto definedOutside = [&](Value value) {
      return !whileOp->isAncestor(value.getParentBlock()->getParentOp()) ||
             matchPattern(value, m_Constant());
    };
    SmallVector<Value> worklist{conditionOp.getCondition()};
    DenseSet<Value> visited;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      if (!visited.insert(value).second || definedOutside(value))
        continue;
      if (auto blockArg = dyn_cast<BlockArgument>(value)) {
        if (blockArg.getOwner() != &before)
          return failure();
        // An after-region argument yielded back is the condition operand
        // forwarded to it.
        Value yielded = yieldOp.getOperand(blockArg.getArgNumber());
        if (auto afterArg = dyn_cast<BlockArgument>(yielded);
            afterArg && afterArg.getOwner() == &after)
          yielded = conditionOp.getArgs()[afterArg.getArgNumber()];
        if (!definedOutside(yielded))
          return failure();
        continue;
      }
      Operation *definingOp = value.getDefiningOp();
      if (definingOp->getNumRegions() || !isMemoryEffectFree(definingOp))
        return failure();
      worklist.append(definingOp->operand_begin(), definingOp->operand_end());
    }

    unrollWhileTwice(whileOp, rewriter);
    return success();
  }
};

// A counter that starts at zero and steps by one is one on the second
// evaluation of the exit test, so `(counter | x) == 0` is false there whatever
// `x` is: the loop runs at most twice, on the host as well. Clang writes
// `dx + 1 < 2 - odd` this way for `dx` and `odd` in {0, 1} (MFEM's H(div)
// mass reductions over a dimension of one or two dofs).
struct UnrollWhileOfOredCounter : public OpRewritePattern<scf::WhileOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::WhileOp whileOp,
                                PatternRewriter &rewriter) const override {
    Block &before = whileOp.getBefore().front();
    Block &after = whileOp.getAfter().front();
    scf::ConditionOp conditionOp = whileOp.getConditionOp();
    scf::YieldOp yieldOp = whileOp.getYieldOp();

    auto cmp = conditionOp.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
      return failure();
    Value ored;
    if (matchPattern(cmp.getRhs(), m_Zero()))
      ored = cmp.getLhs();
    else if (matchPattern(cmp.getLhs(), m_Zero()))
      ored = cmp.getRhs();
    else
      return failure();
    auto orOp = ored.getDefiningOp<arith::OrIOp>();
    if (!orOp)
      return failure();

    // A before-region argument initialized to zero and yielded itself plus
    // one, possibly through the condition operand forwarded to the after
    // region.
    auto isCounter = [&](Value value) {
      auto counter = dyn_cast<BlockArgument>(value);
      if (!counter || counter.getOwner() != &before ||
          !matchPattern(whileOp.getInits()[counter.getArgNumber()], m_Zero()))
        return false;
      Value next = yieldOp.getOperand(counter.getArgNumber());
      if (auto afterArg = dyn_cast<BlockArgument>(next);
          afterArg && afterArg.getOwner() == &after)
        next = conditionOp.getArgs()[afterArg.getArgNumber()];
      auto add = next.getDefiningOp<arith::AddIOp>();
      return add &&
             ((add.getLhs() == counter &&
               matchPattern(add.getRhs(), m_One())) ||
              (add.getRhs() == counter && matchPattern(add.getLhs(), m_One())));
    };
    if (!isCounter(orOp.getLhs()) && !isCounter(orOp.getRhs()))
      return failure();

    unrollWhileTwice(whileOp, rewriter);
    return success();
  }
};

// The exit test of a loop rotated around a flag, evaluated on the second
// evaluation of the before region with the carried flags at the constants the
// after region yields them: an scf.if or select on a known flag is its
// selected yield, an or with a true operand is true, an and with a false
// operand is false, and an xor with a constant negates. Nothing else is
// known. When that evaluation is false the loop runs at most twice (clang's
// rotation of a loop with early exits, the edge scans in batchitrans.cpp).
static std::optional<bool> secondEvaluationFlag(scf::WhileOp whileOp,
                                                Value value, unsigned depth) {
  Block &before = whileOp.getBefore().front();
  Block &after = whileOp.getAfter().front();
  APInt constant;
  if (matchPattern(value, m_ConstantInt(&constant)))
    return !constant.isZero();
  if (depth > 8 || !whileOp->isAncestor(value.getParentBlock()->getParentOp()))
    return std::nullopt;
  auto known = [&](Value v) {
    return secondEvaluationFlag(whileOp, v, depth + 1);
  };
  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    if (blockArg.getOwner() != &before)
      return std::nullopt;
    Value next = whileOp.getYieldOp().getOperand(blockArg.getArgNumber());
    if (auto afterArg = dyn_cast<BlockArgument>(next);
        afterArg && afterArg.getOwner() == &after)
      next = whileOp.getConditionOp().getArgs()[afterArg.getArgNumber()];
    if (matchPattern(next, m_ConstantInt(&constant)))
      return !constant.isZero();
    return std::nullopt;
  }
  Operation *def = value.getDefiningOp();
  if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
    auto cond = known(ifOp.getCondition());
    if (!cond)
      return std::nullopt;
    unsigned n = cast<OpResult>(value).getResultNumber();
    return known((*cond ? ifOp.thenYield() : ifOp.elseYield()).getOperand(n));
  }
  if (auto sel = dyn_cast<arith::SelectOp>(def)) {
    auto cond = known(sel.getCondition());
    if (!cond)
      return std::nullopt;
    return known(*cond ? sel.getTrueValue() : sel.getFalseValue());
  }
  if (isa<arith::OrIOp, arith::AndIOp>(def)) {
    bool isOr = isa<arith::OrIOp>(def);
    auto l = known(def->getOperand(0)), r = known(def->getOperand(1));
    if ((l && *l == isOr) || (r && *r == isOr))
      return isOr;
    if (l && r)
      return !isOr;
    return std::nullopt;
  }
  if (auto xorOp = dyn_cast<arith::XOrIOp>(def)) {
    for (unsigned i = 0; i < 2; ++i)
      if (matchPattern(xorOp->getOperand(i), m_ConstantInt(&constant)))
        if (auto other = known(xorOp->getOperand(1 - i)))
          return *other != !constant.isZero();
    return std::nullopt;
  }
  return std::nullopt;
}

struct UnrollWhileOfDecidedFlag : public OpRewritePattern<scf::WhileOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::WhileOp whileOp,
                                PatternRewriter &rewriter) const override {
    auto decided = secondEvaluationFlag(
        whileOp, whileOp.getConditionOp().getCondition(), 0);
    if (!decided || *decided)
      return failure();
    unrollWhileTwice(whileOp, rewriter);
    return success();
  }
};

// Interprocedural canonicalizers inspect or mutate sibling functions and the
// enclosing symbol table, so keep them out of the parallel per-op pattern set
// and run them sequentially on the root instead.
static bool isInterproceduralCanonicalizerOp(RegisteredOperationName op) {
  StringRef name = op.getStringRef();
  return name == enzymexla::XLAWrapperOp::getOperationName() ||
         name == enzymexla::JITCallOp::getOperationName() ||
         name == enzymexla::KernelCallOp::getOperationName();
}

static void collectTargets(Operation *root,
                           SmallVectorImpl<Operation *> &targets,
                           SmallVectorImpl<Operation *> &loose) {
  targets.clear();
  loose.clear();
  for (Operation &op : root->getRegion(0).front()) {
    bool hasNonEmptyRegion = false;
    for (Region &r : op.getRegions()) {
      if (!r.empty()) {
        hasNonEmptyRegion = true;
        break;
      }
    }
    if (hasNonEmptyRegion)
      targets.push_back(&op);
    else
      loose.push_back(&op);
  }
}

struct CanonicalizeParallelPass
    : public enzyme::impl::CanonicalizeParallelPassBase<
          CanonicalizeParallelPass> {
  using CanonicalizeParallelPassBase::CanonicalizeParallelPassBase;

  void runOnOperation() override {
    Operation *root = getOperation();
    MLIRContext *ctx = &getContext();

    bool runPerTargetParallel = parallel && !isa<FunctionOpInterface>(root) &&
                                root->hasTrait<OpTrait::SymbolTable>() &&
                                root->getNumRegions() &&
                                root->getRegion(0).hasOneBlock();

    // The same pattern collection the canonicalizer performs.
    RewritePatternSet owningPatterns(ctx);
    RewritePatternSet owningInterprocPatterns(ctx);
    for (auto *dialect : ctx->getLoadedDialects())
      dialect->getCanonicalizationPatterns(owningPatterns);
    for (RegisteredOperationName op : ctx->getRegisteredOperations()) {
      if (runPerTargetParallel && isInterproceduralCanonicalizerOp(op))
        op.getCanonicalizationPatterns(owningInterprocPatterns, ctx);
      else
        op.getCanonicalizationPatterns(owningPatterns, ctx);
    }
    owningPatterns.add<
        TruncOrConst, TruncOfIndexCast, SelectOfSameBaseGEPs,
        SinkAddrSpaceCastThroughGEP, Pointer2MemrefOfAddrSpaceCast,
        IfOfSameBaseGEPs<scf::IfOp>, IfOfSameBaseGEPs<affine::AffineIfOp>,
        IfOfDifferentBaseGEPs<scf::IfOp>,
        IfOfDifferentBaseGEPs<affine::AffineIfOp>, SelectOfDifferentBaseGEPs,
        SinkThroughIfOfConstants<arith::IndexCastOp, scf::IfOp>,
        SinkThroughIfOfConstants<arith::IndexCastOp, affine::AffineIfOp>,
        SinkThroughIfOfConstants<arith::DivSIOp, scf::IfOp>,
        SinkThroughIfOfConstants<arith::DivSIOp, affine::AffineIfOp>,
        SinkThroughIfOfConstants<arith::DivUIOp, scf::IfOp>,
        SinkThroughIfOfConstants<arith::DivUIOp, affine::AffineIfOp>,
        SinkThroughIfOfConstants<arith::AddIOp, scf::IfOp>,
        SinkThroughIfOfConstants<arith::AddIOp, affine::AffineIfOp>,
        SinkThroughIfOfConstants<arith::MulIOp, scf::IfOp>,
        SinkThroughIfOfConstants<arith::MulIOp, affine::AffineIfOp>,
        SinkThroughSelectOfConstants<arith::IndexCastOp>,
        SinkThroughSelectOfConstants<arith::IndexCastUIOp>,
        SinkThroughSelectOfConstants<arith::DivSIOp>,
        SinkThroughSelectOfConstants<arith::DivUIOp>,
        SinkThroughSelectOfConstants<arith::AddIOp>,
        SinkThroughSelectOfConstants<arith::MulIOp>, SelectOfNullPointer,
        IfOfNullPointer<scf::IfOp>, IfOfNullPointer<affine::AffineIfOp>,
        FlattenAggregateAlloca, StoreOfUndef, UnrollWhileWithInvariantExit,
        UnrollWhileOfOredCounter, UnrollWhileOfDecidedFlag,
        TruncOfMulByOneModWidth, ShiftOfMulByShiftPlusOne,
        TruncOfOrWithShiftedOut, ShiftOfOrWithShiftedIn,
        ShiftOfNarrowZeroExtended, ShiftOfOrWithConstant,
        OuterOfInnersBySharedOperand<arith::MaxSIOp, arith::MinSIOp>,
        OuterOfInnersBySharedOperand<arith::MinSIOp, arith::MaxSIOp>,
        OuterOfInnersBySharedOperand<arith::MaxUIOp, arith::MinUIOp>,
        OuterOfInnersBySharedOperand<arith::MinUIOp, arith::MaxUIOp>>(ctx);
    FrozenRewritePatternSet patterns(std::move(owningPatterns));
    FrozenRewritePatternSet interprocPatterns(
        std::move(owningInterprocPatterns));

    GreedyRewriteConfig config;
    config.enableFolding();
    config.enableConstantCSE();
    // The canonicalizer's default: no identical-block merging. Merging adds
    // successor operands for the values the blocks differed in, and e.g.
    // llvm.invoke cannot carry an index-typed successor operand.
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);

    // Convergence failure below matches the plain canonicalizer's behavior
    // of leaving the IR in its best-effort state.

    // Anchored on a function (the Enzyme postpasses run this over a single
    // freshly differentiated function) -- or on anything else that is not a
    // single-block symbol table -- the anchor itself is the unit.
    if (isa<FunctionOpInterface>(root) ||
        !root->hasTrait<OpTrait::SymbolTable>() || !root->getNumRegions() ||
        !root->getRegion(0).hasOneBlock()) {
      (void)applyPatternsGreedily(root, patterns, config);
      return;
    }

    SmallVector<Operation *> targets;
    SmallVector<Operation *> loose;
    collectTargets(root, targets, loose);

    if (!loose.empty()) {
      GreedyRewriteConfig looseConfig = config;
      looseConfig.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
      (void)applyOpPatternsGreedily(loose, patterns, looseConfig);
    }

    if (runPerTargetParallel) {
      parallelForEach(ctx, targets, [&](Operation *op) {
        (void)applyPatternsGreedily(op, patterns, config);
      });

      bool hasInterprocOp = false;
      root->walk([&](Operation *op) {
        if (isa<enzymexla::XLAWrapperOp, enzymexla::JITCallOp,
                enzymexla::KernelCallOp>(op)) {
          hasInterprocOp = true;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (hasInterprocOp) {
        GreedyRewriteConfig interprocConfig;
        interprocConfig.enableFolding(false);
        interprocConfig.enableConstantCSE(false);
        interprocConfig.setRegionSimplificationLevel(
            GreedySimplifyRegionLevel::Disabled);
        bool interprocChanged = false;
        (void)applyPatternsGreedily(root, interprocPatterns, interprocConfig,
                                    &interprocChanged);
        if (interprocChanged) {
          collectTargets(root, targets, loose);
          parallelForEach(ctx, targets, [&](Operation *op) {
            (void)applyPatternsGreedily(op, patterns, config);
          });
        }
      }
    } else {
      for (Operation *op : targets)
        (void)applyPatternsGreedily(op, patterns, config);
    }
  }
};

} // namespace
