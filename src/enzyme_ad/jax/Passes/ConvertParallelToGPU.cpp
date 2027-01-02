//===- ConvertParallelToGPU.cpp - Remove unused private functions ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/IntegerSet.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
// #include "enzymexla/BarrierUtils.h"
// #include "enzymexla/Ops.h"
// #include "enzymexla/Passes/Passes.h"
// #include "enzymexla/Passes/Utils.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/TypeSwitch.h"

#include "mlir/Dialect/Async/IR/Async.h"

#include <llvm/ADT/StringRef.h>
#include <optional>

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "llvm/ADT/SetVector.h"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_CONVERTPARALLELTOGPU1
#define GEN_PASS_DEF_CONVERTPARALLELTOGPU2
#define GEN_PASS_DEF_MERGEGPUMODULESPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

#include "ParallelLoopUnroll.h"
#include "RuntimeWrapperUtils.h"

using namespace mlir::enzyme;

static llvm::cl::opt<bool> GPUKernelEmitCoarsenedAlternatives(
    "gpu-kernel-emit-coarsened-alternatives", llvm::cl::init(false),
    llvm::cl::desc("Emit alternative kernels with coarsened threads"));

static llvm::cl::opt<bool> GPUKernelEnableBlockCoarsening(
    "gpu-kernel-enable-block-coarsening", llvm::cl::init(true),
    llvm::cl::desc("When emitting coarsened kernels, enable block coarsening"));

static llvm::cl::opt<bool> GPUKernelEnableCoalescingFriendlyUnroll(
    "gpu-kernel-enable-coalescing-friendly-unroll", llvm::cl::init(false),
    llvm::cl::desc("When thread coarsening, do coalescing-friendly unrolling"));

// TODO when we add other backends, we would need to to add an argument to the
// pass which one we are compiling to to provide the appropriate error id
#if POLYGEIST_ENABLE_CUDA
#include <cuda.h>
#else
#define CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES 701
#endif

using namespace mlir;
using namespace enzymexla;

#define DEBUG_TYPE "convert-parallel-to-gpu"
#define DBGS() ::llvm::dbgs() << "[" DEBUG_TYPE ":" << PATTERN << "] "

#define POLYGEIST_REMARK_TYPE "CONVERT_PARALLEL_TO_GPU"
#define POLYGEIST_REMARK(X)                                                    \
  do {                                                                         \
    if (getenv("POLYGEIST_EMIT_REMARKS_" POLYGEIST_REMARK_TYPE)) {             \
      X;                                                                       \
    }                                                                          \
  } while (0)

// From ParallelLICM.cpp
void moveParallelLoopInvariantCode(scf::ParallelOp looplike);

namespace {
static void shrinkAlternativesOp(enzymexla::AlternativesOp alternativesOp,
                                 unsigned size, PatternRewriter &rewriter) {
  // New AOP with the exact number of regions needed
  mlir::OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(alternativesOp);
  auto newAop = enzymexla::AlternativesOp::create(
      rewriter, alternativesOp->getLoc(), size);
  newAop->setAttr("alternatives.type",
                  alternativesOp->getAttr("alternatives.type"));
  assert(newAop->getNumRegions() > 0);

  auto oldDescs =
      alternativesOp->getAttrOfType<ArrayAttr>("alternatives.descs");

  std::vector<Attribute> descs;
  for (unsigned i = 0; i < newAop->getNumRegions(); i++) {
    auto &region = alternativesOp->getRegion(i);
    auto &newRegion = newAop->getRegion(i);
    rewriter.eraseBlock(&newRegion.front());
    rewriter.inlineRegionBefore(region, newRegion, newRegion.begin());
    descs.push_back(oldDescs[i]);
  }
  newAop->setAttr("alternatives.descs", rewriter.getArrayAttr(descs));
  rewriter.eraseOp(alternativesOp);
}
static void shrinkAlternativesOp(enzymexla::AlternativesOp alternativesOp,
                                 unsigned size, OpBuilder &builder) {
  // New AOP with the exact number of regions needed
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(alternativesOp);
  auto newAop = enzymexla::AlternativesOp::create(
      builder, alternativesOp->getLoc(), size);
  newAop->setAttr("alternatives.type",
                  alternativesOp->getAttr("alternatives.type"));
  assert(newAop->getNumRegions() > 0);

  auto oldDescs =
      alternativesOp->getAttrOfType<ArrayAttr>("alternatives.descs");

  std::vector<Attribute> descs;
  for (unsigned i = 0; i < newAop->getNumRegions(); i++) {
    auto &region = alternativesOp->getRegion(i);
    newAop->getRegion(i).takeBody(region);
    descs.push_back(oldDescs[i]);
  }
  newAop->setAttr("alternatives.descs", builder.getArrayAttr(descs));
  alternativesOp->erase();
}
std::optional<int> getConstantInteger(Value v) {
  if (auto cstint = dyn_cast_or_null<arith::ConstantIntOp>(v.getDefiningOp())) {
    return cstint.value();
  } else if (auto cstindex =
                 dyn_cast_or_null<arith::ConstantIndexOp>(v.getDefiningOp())) {
    return cstindex.value();
  } else {
    return {};
  }
}
template <typename T>
bool hasEffect(SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  for (auto it : effects)
    if (isa<T>(it.getEffect()))
      return true;
  return false;
}

template <int S = 3> SmallVector<Value, S> getUpperBounds(scf::ParallelOp pop) {
  SmallVector<Value, S> bounds;
  for (auto bound : pop.getUpperBound()) {
    bounds.push_back(bound);
  }
  return bounds;
}

/// Whether `ub` is the launch bound `bound`, possibly narrowed by a min against
/// the kernel's own trip count -- folding the `k >= N` guard into the loop
/// makes the bound `min(N, bound)`. The narrowed bound is the real iteration
/// space, so the launch is built from it, not from `bound`.
bool boundMatchesLaunch(Value ub, Value bound) {
  if (ub == bound)
    return true;
  if (auto mn = ub.getDefiningOp<arith::MinSIOp>())
    return mn.getLhs() == bound || mn.getRhs() == bound;
  if (auto mn = ub.getDefiningOp<arith::MinUIOp>())
    return mn.getLhs() == bound || mn.getRhs() == bound;
  return false;
}

/// Match the dimensions of `pop` against the six grid and block bounds of
/// `wrapper`, filling `dimOf` with the dimension of `pop` that carries each
/// bound, or -1 for a bound of extent one that `pop` does not carry. Passes
/// that fuse the grid and block parallels drop such trivial dimensions, so an
/// exact-shape match must tolerate their absence.
bool matchWrapperShape(scf::ParallelOp pop, enzymexla::GPUWrapperOp wrapper,
                       SmallVectorImpl<int> &dimOf) {
  auto bounds = wrapper.getOperands();
  if (bounds.size() != 6)
    return false;
  auto ubs = pop.getUpperBound();
  unsigned next = 0;
  for (Value bound : bounds) {
    if (next < ubs.size() && boundMatchesLaunch(ubs[next], bound)) {
      dimOf.push_back(next++);
      continue;
    }
    if (matchPattern(bound, m_One())) {
      dimOf.push_back(-1);
      continue;
    }
    return false;
  }
  return next == ubs.size();
}

void insertReturn(PatternRewriter &rewriter, func::FuncOp f) {
  func::ReturnOp::create(rewriter, rewriter.getUnknownLoc());
}
void insertReturn(PatternRewriter &rewriter, LLVM::LLVMFuncOp f) {
  LLVM::ReturnOp::create(rewriter, rewriter.getUnknownLoc(),
                         std::vector<Value>{});
}

scf::ParallelOp getDirectlyNestedSingleParallel_(
    const char *PATTERN, Block *block, bool allowAllocas = false,
    bool allowIndexComputation = false, bool allowAccumulations = false) {
  auto it = block->begin();
  while ((allowAllocas && isa<memref::AllocaOp>(&*it)) ||
         (allowIndexComputation && isa<arith::ArithDialect>(it->getDialect())))
    it++;
  auto pop = dyn_cast<scf::ParallelOp>(&*it);
  it++;
  if (!pop) {
    LLVM_DEBUG(DBGS() << "[pop-to-launch] need directly nested parallelop\n");
    return nullptr;
  }
  // The atomics that accumulate the reductions of the parallel op, and the
  // computation of their indices, where the caller handles them (see
  // isBlockReducible).
  if (allowAccumulations && pop.getNumResults() != 0) {
    while (true) {
      auto rmw = dyn_cast<enzyme::AtomicRMWOp>(&*it);
      bool accumulates =
          rmw && rmw.getValue().getDefiningOp() == pop.getOperation();
      if (!accumulates && !isa<arith::ArithDialect>(it->getDialect()))
        break;
      it++;
    }
  }
  if (block->getTerminator() != &*it) {
    LLVM_DEBUG(DBGS() << "[pop-to-launch] stray ops in block\n");
    return nullptr;
  }
  it++;
  assert(it == block->end());
  return pop;
}

#define getDirectlyNestedSingleParallel(...)                                   \
  getDirectlyNestedSingleParallel_(PATTERN, __VA_ARGS__)

// Set launch bound attributes
//
// TODO Add a NVVM::NVVMDialect::getLaunchBoundAttrName() (or a gpu dialect one?
// refer to how the KernelAttrName is done for gpu, nvvm, rocdl - needs upstream
// mlir patch) and
struct AddLaunchBounds : public OpRewritePattern<gpu::LaunchFuncOp> {
  using OpRewritePattern<gpu::LaunchFuncOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(gpu::LaunchFuncOp launchOp,
                                PatternRewriter &rewriter) const override {
    // TODO Currently this can be done safely because the enzymexla pipeline
    // generates a different kernel for each _callsite_ and not for each source
    // kernel, we must actually look at whether the symbol is private and
    // whether _all_ call sites use the same const params and only then do this
    // (so we should actually match gpu::GPUFuncOp's and not
    // gpu::LaunchFuncOp's)
    auto gpuFuncOp = launchOp->getParentOfType<ModuleOp>().lookupSymbol(
        launchOp.getKernel());

    // Launch bounds the kernel was compiled with: clang encodes
    // __launch_bounds__(maxThreads, minBlocks) as nvvm annotations, which the
    // importer carries in the device function's passthrough and launch
    // recognition copies onto the error op.
    int32_t srcMaxntid = 0, srcMinctasm = 0;
    if (auto err = launchOp->getParentOfType<enzymexla::GPUErrorOp>()) {
      if (auto attr =
              dyn_cast_or_null<ArrayAttr>(err->getAttr("passthrough"))) {
        for (auto a : attr) {
          auto ar = dyn_cast<ArrayAttr>(a);
          if (!ar || ar.size() != 2)
            continue;
          auto s0 = dyn_cast<StringAttr>(ar[0]);
          auto s1 = dyn_cast<StringAttr>(ar[1]);
          if (!s0 || !s1)
            continue;
          if (s0.getValue() == "nvvm.maxntid")
            s1.getValue().getAsInteger(10, srcMaxntid);
          if (s0.getValue() == "nvvm.minctasm")
            s1.getValue().getAsInteger(10, srcMinctasm);
        }
      }
    }

    auto blockDims = launchOp.getBlockSizeOperandValues();
    auto bx = getConstantInteger(blockDims.x);
    auto by = getConstantInteger(blockDims.y);
    auto bz = getConstantInteger(blockDims.z);

    // The preserved bounds promise the block shape the kernel was compiled
    // with. Runtime dimensions are the original launch's own values; a
    // constant block size only matches when it reproduces the recorded
    // original, not when the kernel was re-blocked.
    bool shapeMatches = !bx || !by || !bz;
    if (!shapeMatches)
      if (auto err = launchOp->getParentOfType<enzymexla::GPUErrorOp>())
        if (auto orig =
                err->getAttrOfType<IntegerAttr>("reactant.launch_block_size"))
          shapeMatches = orig.getInt() == (*bx) * (*by) * (*bz);

    bool changed = false;
    if (srcMinctasm > 0 && shapeMatches &&
        !gpuFuncOp->hasAttr("nvvm.minctasm")) {
      gpuFuncOp->setAttr(
          "nvvm.minctasm",
          rewriter.getIntegerAttr(rewriter.getI32Type(), srcMinctasm));
      changed = true;
    }
    if (!bx || !by || !bz) {
      // The kernel must stay launchable at every block size its callers may
      // use: the bound it was compiled with when there is one, the
      // architecture maximum otherwise; without any bound ptxas may allocate
      // registers for a small block and larger launches fail with
      // too-many-resources. maxntid is enforced as a total across dimensions
      // (the driver checks the derived maxThreadsPerBlock, and ptxas budgets
      // by the product), so {N, 1, 1} admits any legal block shape of up to
      // N threads, including multidimensional ones.
      if (!gpuFuncOp->hasAttr("nvvm.maxntid")) {
        int32_t cap = srcMaxntid > 0 ? srcMaxntid : 1024;
        gpuFuncOp->setAttr("nvvm.maxntid",
                           rewriter.getDenseI32ArrayAttr({cap, 1, 1}));
        gpuFuncOp->setAttr(
            "rocdl.max_flat_work_group_size",
            rewriter.getIntegerAttr(rewriter.getIndexType(), cap));
        changed = true;
      }
      return success(changed);
    }
    // A statically known block size is the exact bound: it wins over any
    // looser bound the source declared. A kernel with known_block_size gets
    // it from that attribute during lowering; adding it here would duplicate
    // it.
    if (gpuFuncOp->hasAttr("known_block_size"))
      return success(changed);
    // TODO grab the attr name from the NVVM dialect after bumping llvm
    auto ntid = rewriter.getDenseI32ArrayAttr(
        {(int32_t)*bx, (int32_t)*by, (int32_t)*bz});
    if (gpuFuncOp->getAttr("nvvm.maxntid") != ntid) {
      gpuFuncOp->setAttr("nvvm.maxntid", ntid);
      changed = true;
    }
    int blockSize = *bx * *by * *bz;
    auto flat = rewriter.getIntegerAttr(rewriter.getIndexType(), blockSize);
    if (gpuFuncOp->getAttr("rocdl.max_flat_work_group_size") != flat) {
      gpuFuncOp->setAttr("rocdl.max_flat_work_group_size", flat);
      changed = true;
    }
    return success(changed);
  }
};

template <typename FuncType>
struct RemoveFunction : public OpRewritePattern<FuncType> {
  using OpRewritePattern<FuncType>::OpRewritePattern;
  LogicalResult matchAndRewrite(FuncType f,
                                PatternRewriter &rewriter) const override {
    if (!isa<ModuleOp>(f->getParentOp())) {
      return failure();
    }
    auto V = f->getAttr("enzymexla.device_only_func");
    if (!V) {
      return failure();
    }
    Region *region = &f.getBody();
    if (region->empty())
      return failure();
    rewriter.eraseOp(f);
    // TODO leave an empty function to pass to cudaSetCacheConfig
    // Region *region = &f.getBody();
    // if (region->empty())
    //  return failure();
    // rewriter.eraseBlock(&region->front());
    // region->push_back(new Block());
    // rewriter.setInsertionPointToEnd(&region->front());
    // insertReturn(rewriter, f);
    return success();
  }
};

struct SharedLLVMAllocaToGlobal : public OpRewritePattern<LLVM::AllocaOp> {
  using OpRewritePattern<LLVM::AllocaOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(LLVM::AllocaOp ao,
                                PatternRewriter &rewriter) const override {
    auto PT = cast<LLVM::LLVMPointerType>(ao.getType());
    if (PT.getAddressSpace() != 5) {
      return failure();
    }

    auto loc = ao->getLoc();
    auto name = "shared_mem_" + std::to_string((long long int)(Operation *)ao);

    auto module = ao->getParentOfType<gpu::GPUModuleOp>();
    if (!module) {
      return failure();
    }

    rewriter.setInsertionPointToStart(module.getBody());

    auto globalOp = LLVM::GlobalOp::create(
        rewriter, loc, ao.getElemType(), /* isConstant */ false,
        LLVM::Linkage::Internal, name, mlir::Attribute(),
        /* alignment */ 0, /* addrSpace */ 3);
    globalOp.setAlignmentAttr(ao.getAlignmentAttr());
    rewriter.setInsertionPoint(ao);
    auto aoo = LLVM::AddressOfOp::create(rewriter, loc, globalOp);

    rewriter.replaceOp(ao, aoo->getResults());

    return success();
  }
};

struct SharedMemrefAllocaToGlobal : public OpRewritePattern<memref::AllocaOp> {
  using OpRewritePattern<memref::AllocaOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocaOp ao,
                                PatternRewriter &rewriter) const override {
    auto mt = ao.getType();
    if (mt.getMemorySpaceAsInt() != 5) {
      return failure();
    }

    auto type = MemRefType::get(mt.getShape(), mt.getElementType(), {},
                                /* memspace */ 3);
    auto loc = ao->getLoc();
    auto name = "shared_mem_" + std::to_string((long long int)(Operation *)ao);

    auto module = ao->getParentOfType<gpu::GPUModuleOp>();
    if (!module) {
      return failure();
    }

    rewriter.setInsertionPointToStart(module.getBody());

    auto initial_value = rewriter.getUnitAttr();
    memref::GlobalOp::create(rewriter, loc, rewriter.getStringAttr(name),
                             /* sym_visibility */ mlir::StringAttr(),
                             mlir::TypeAttr::get(type), initial_value,
                             mlir::UnitAttr(), ao.getAlignmentAttr());
    rewriter.setInsertionPoint(ao);
    auto getGlobalOp = memref::GetGlobalOp::create(rewriter, loc, type, name);

    rewriter.replaceOp(ao, getGlobalOp->getResults());

    return success();
  }
};

/// TODO implement code motion across the gpu_wrapper, then we would have
/// two options for gpu_wrappers without any parallel ops in them - we
/// could either hoist the computation to the cpu with added cpu-gpu copies or
/// we could run a single iteration gpu kernel - whichever we think might be
/// better for each case
///
/// gpu_wrapper {
///   A()
/// }
/// ->
/// gpu_wrapper {
///   parallel _ = 0 to 1 {
///     parallel _ = 0 to 1 {
///       A()
///     }
///   }
/// }
///
struct CreateParallelOps : public OpRewritePattern<enzymexla::GPUWrapperOp> {
  using OpRewritePattern<enzymexla::GPUWrapperOp>::OpRewritePattern;
  const char *PATTERN = "create-parallel-ops";
  LogicalResult matchAndRewrite(enzymexla::GPUWrapperOp wrapper,
                                PatternRewriter &rewriter) const override {
    scf::ParallelOp pop = nullptr;
    for (Operation &op : *wrapper.getBody()) {
      if (auto p = dyn_cast<scf::ParallelOp>(&op)) {
        pop = p;
      }
    }
    if (pop) {
      LLVM_DEBUG(DBGS() << "parallel already exists\n");
      return failure();
    }
    auto loc = wrapper->getLoc();
    auto terminator = wrapper.getBody()->getTerminator();
    rewriter.setInsertionPoint(wrapper);
    auto zeroindex = arith::ConstantIndexOp::create(rewriter, loc, 0);
    auto oneindex = arith::ConstantIndexOp::create(rewriter, loc, 1);
    SmallVector<Value, 1> one(1, oneindex);
    SmallVector<Value, 1> zero(1, zeroindex);
    rewriter.setInsertionPointToEnd(wrapper.getBody());
    auto gridPop = scf::ParallelOp::create(rewriter, loc, zero, one, one);
    rewriter.clone(*terminator);
    rewriter.setInsertionPointToStart(gridPop.getBody());
    auto blockPop = scf::ParallelOp::create(rewriter, loc, zero, one, one);
    rewriter.setInsertionPointToStart(blockPop.getBody());

    SmallVector<Operation *> toErase;
    IRMapping mapping;
    for (Operation &op : *wrapper.getBody()) {
      toErase.push_back(&op);
      if (terminator == &op)
        break;
      rewriter.clone(op, mapping);
    }
    for (Operation *op : llvm::reverse(toErase))
      rewriter.eraseOp(op);

    return success();
  }
};

/// Returns the kind of atomic that combines values as the region of
/// `reduce`'s `index`th reduction does: a single operation of the two block
/// arguments whose result the region returns.
static std::optional<arith::AtomicRMWKind>
getReductionKind(scf::ReduceOp reduce, unsigned index) {
  Block &block = reduce.getReductions()[index].front();
  if (block.getNumArguments() != 2 || !llvm::hasNItems(block, 2))
    return std::nullopt;
  Operation *combiner = &block.front();
  auto ret = dyn_cast<scf::ReduceReturnOp>(block.getTerminator());
  if (!ret || ret.getResult() != combiner->getResult(0) ||
      combiner->getNumOperands() != 2 ||
      !llvm::is_contained(combiner->getOperands(), block.getArgument(0)) ||
      !llvm::is_contained(combiner->getOperands(), block.getArgument(1)))
    return std::nullopt;
  return llvm::TypeSwitch<Operation *, std::optional<arith::AtomicRMWKind>>(
             combiner)
      .Case([](arith::AddFOp) { return arith::AtomicRMWKind::addf; })
      .Case([](arith::AddIOp) { return arith::AtomicRMWKind::addi; })
      .Case([](arith::MulFOp) { return arith::AtomicRMWKind::mulf; })
      .Case([](arith::MulIOp) { return arith::AtomicRMWKind::muli; })
      .Case([](arith::MaximumFOp) { return arith::AtomicRMWKind::maximumf; })
      .Case([](arith::MinimumFOp) { return arith::AtomicRMWKind::minimumf; })
      .Case([](arith::MaxNumFOp) { return arith::AtomicRMWKind::maxnumf; })
      .Case([](arith::MinNumFOp) { return arith::AtomicRMWKind::minnumf; })
      .Case([](arith::MaxSIOp) { return arith::AtomicRMWKind::maxs; })
      .Case([](arith::MinSIOp) { return arith::AtomicRMWKind::mins; })
      .Case([](arith::MaxUIOp) { return arith::AtomicRMWKind::maxu; })
      .Case([](arith::MinUIOp) { return arith::AtomicRMWKind::minu; })
      .Case([](arith::AndIOp) { return arith::AtomicRMWKind::andi; })
      .Case([](arith::OrIOp) { return arith::AtomicRMWKind::ori; })
      .Case([](arith::XOrIOp) { return arith::AtomicRMWKind::xori; })
      .Default([](Operation *) { return std::nullopt; });
}

/// Returns true if `ordering` orders no memory access other than the atomic
/// one.
static bool isRelaxedOrdering(enzyme::Ordering ordering) {
  return ordering == enzyme::Ordering::not_atomic ||
         ordering == enzyme::Ordering::unordered ||
         ordering == enzyme::Ordering::monotonic;
}

/// Returns the operation of gpu.all_reduce that combines values as an atomic
/// of `kind` does.
static std::optional<gpu::AllReduceOperation>
getAllReduceOperation(arith::AtomicRMWKind kind) {
  switch (kind) {
  case arith::AtomicRMWKind::addf:
  case arith::AtomicRMWKind::addi:
    return gpu::AllReduceOperation::ADD;
  case arith::AtomicRMWKind::mulf:
  case arith::AtomicRMWKind::muli:
    return gpu::AllReduceOperation::MUL;
  case arith::AtomicRMWKind::maxs:
    return gpu::AllReduceOperation::MAXSI;
  case arith::AtomicRMWKind::mins:
    return gpu::AllReduceOperation::MINSI;
  case arith::AtomicRMWKind::maxu:
    return gpu::AllReduceOperation::MAXUI;
  case arith::AtomicRMWKind::minu:
    return gpu::AllReduceOperation::MINUI;
  case arith::AtomicRMWKind::maxnumf:
    return gpu::AllReduceOperation::MAXNUMF;
  case arith::AtomicRMWKind::minnumf:
    return gpu::AllReduceOperation::MINNUMF;
  case arith::AtomicRMWKind::maximumf:
    return gpu::AllReduceOperation::MAXIMUMF;
  case arith::AtomicRMWKind::minimumf:
    return gpu::AllReduceOperation::MINIMUMF;
  case arith::AtomicRMWKind::andi:
    return gpu::AllReduceOperation::AND;
  case arith::AtomicRMWKind::ori:
    return gpu::AllReduceOperation::OR;
  case arith::AtomicRMWKind::xori:
    return gpu::AllReduceOperation::XOR;
  default:
    return std::nullopt;
  }
}

/// Returns true if each used result of `pop`, the parallel loop of a wrapper
/// or, if `nested`, one directly in the body of that loop, is only accumulated,
/// by an atomic of the kind that reduces it from its identity, into memory that
/// no other op touches between `pop` and that accumulation, and that the
/// threads of a block can combine with gpu.all_reduce. Each block can then
/// reduce its own iterations and accumulate that.
static bool isBlockReducible(const char *PATTERN, scf::ParallelOp pop,
                             bool nested = false) {
  auto reduce = cast<scf::ReduceOp>(pop.getBody()->getTerminator());
  SmallVector<Operation *> rmws;
  for (auto [index, result] : llvm::enumerate(pop.getResults())) {
    // A reduction nothing reads is dropped.
    if (result.use_empty())
      continue;
    if (!result.hasOneUse()) {
      LLVM_DEBUG(DBGS() << "reduction result has other uses\n");
      return false;
    }
    auto rmw = dyn_cast<enzyme::AtomicRMWOp>(*result.getUsers().begin());
    if (!rmw || rmw.getValue() != result ||
        rmw->getBlock() != pop->getBlock() || !rmw.getResult().use_empty() ||
        !isRelaxedOrdering(rmw.getOrdering())) {
      LLVM_DEBUG(DBGS() << "reduction result is not only accumulated\n");
      return false;
    }

    std::optional<arith::AtomicRMWKind> kind = getReductionKind(reduce, index);
    if (!kind || *kind != rmw.getKind() || !getAllReduceOperation(*kind)) {
      LLVM_DEBUG(DBGS() << "reduction does not combine as the atomic\n");
      return false;
    }

    // A block reduces from the identity too; reducing from anything else
    // would accumulate it once per block.
    Operation *combiner = &reduce.getReductions()[index].front().front();
    std::optional<TypedAttr> neutral = arith::getNeutralElement(combiner);
    Attribute init;
    if (!neutral ||
        !matchPattern(pop.getInitVals()[index], m_Constant(&init)) ||
        init != *neutral) {
      LLVM_DEBUG(DBGS() << "reduction does not start from its identity\n");
      return false;
    }

    // The accumulation moves into the grid loop: the memory it accesses must
    // be known there.
    for (Value v : rmw->getOperands()) {
      if (v == result || (nested && v != rmw.getMemref()))
        continue;
      Operation *def = v.getDefiningOp();
      if (def && def->getBlock() == pop->getBlock() &&
          !def->isBeforeInBlock(pop)) {
        LLVM_DEBUG(DBGS() << "accumulated memory is computed after loop\n");
        return false;
      }
    }
    rmws.push_back(rmw);
  }

  // The accumulations move before the ops between the loop and them.
  for (Operation *op = pop->getNextNode();
       op != pop->getBlock()->getTerminator(); op = op->getNextNode()) {
    if (!isPure(op) && !llvm::is_contained(rmws, op)) {
      LLVM_DEBUG(DBGS() << "op between the loop and accumulations\n");
      return false;
    }
  }
  return true;
}

// TODO this should differ from arch to arch
static constexpr int WARP_SIZE = 32;

/// Returns the number of iterations of `pop`, or `limit` if it is larger or
/// not known.
static int64_t getNumIterations(scf::ParallelOp pop, int64_t limit) {
  int64_t iterations = 1;
  for (Value bound : pop.getUpperBound()) {
    std::optional<int64_t> cst = getConstantInteger(bound);
    if (!cst)
      return limit;
    iterations = std::min(iterations * std::min(*cst, limit), limit);
  }
  return iterations;
}

/// Returns the value `memory`, a memref or pointer, is a view of.
static Value getViewedMemory(Value memory) {
  while (Operation *def = memory.getDefiningOp()) {
    if (auto view = dyn_cast<ViewLikeOpInterface>(def))
      memory = view.getViewSource();
    else if (isa<enzymexla::Pointer2MemrefOp, enzymexla::Memref2PointerOp,
                 LLVM::GEPOp, LLVM::AddrSpaceCastOp>(def))
      memory = def->getOperand(0);
    else
      break;
  }
  return memory;
}

/// Returns true if an op in `loop` uses the memory that the reductions of
/// `loop` are accumulated into, or synchronizes the iterations.
/// TODO: Two arguments of the function could alias.
static bool usesAccumulatedMemoryOrBarrier(scf::ParallelOp loop) {
  SmallPtrSet<Value, 4> accumulated;
  for (Operation *user : loop->getUsers())
    accumulated.insert(
        getViewedMemory(cast<enzyme::AtomicRMWOp>(user).getMemref()));
  return loop
      ->walk([&](Operation *op) {
        if (isa<enzymexla::BarrierOp>(op) ||
            llvm::any_of(op->getOperands(), [&](Value v) {
              return isa<MemRefType, LLVM::LLVMPointerType>(v.getType()) &&
                     accumulated.contains(getViewedMemory(v));
            }))
          return WalkResult::interrupt();
        return WalkResult::advance();
      })
      .wasInterrupted();
}

/// Returns the parallel loop in the body of `pop`, the parallel loop of a
/// wrapper, if all that the body does besides is accumulate the reductions of
/// that loop, so that the threads of a block can run the iterations of the
/// inner loop and combine them. Returns null otherwise.
static scf::ParallelOp getBlockReducedLoop(const char *PATTERN,
                                           scf::ParallelOp pop) {
  if (pop.getNumResults() != 0)
    return nullptr;
  scf::ParallelOp inner;
  for (Operation &op : pop.getBody()->without_terminator()) {
    if (auto loop = dyn_cast<scf::ParallelOp>(&op)) {
      if (inner)
        return nullptr;
      inner = loop;
    } else if (auto rmw = dyn_cast<enzyme::AtomicRMWOp>(&op)) {
      if (!inner || rmw.getValue().getDefiningOp() != inner ||
          !pop.isDefinedOutsideOfLoop(rmw.getMemref()))
        return nullptr;
    } else if (!isa<arith::ArithDialect>(op.getDialect()) || !isPure(&op)) {
      return nullptr;
    }
  }
  if (!inner || inner.getNumResults() == 0 ||
      !isBlockReducible(PATTERN, inner, /*nested=*/true))
    return nullptr;
  // Threads that each run a small inner loop do fewer atomics than a block
  // whose threads accumulate on their own, if there is work for enough of them.
  if (getNumIterations(inner, WARP_SIZE) < WARP_SIZE &&
      getNumIterations(pop, WARP_SIZE) == WARP_SIZE)
    return nullptr;
  // A block accumulates before others run iterations of the same inner loop.
  if (usesAccumulatedMemoryOrBarrier(inner))
    return nullptr;
  // The bounds of the merged loop are computed before it.
  if (!llvm::all_of(inner->getOperands(),
                    [&](Value v) { return pop.isDefinedOutsideOfLoop(v); }))
    return nullptr;
  return inner;
}

/// Replaces `parallelOp` with a nest of scf.for loops.
static void serializeParallel(PatternRewriter &rewriter,
                              scf::ParallelOp parallelOp) {
  OpBuilder::InsertionGuard insertionGuard(rewriter);
  rewriter.setInsertionPoint(parallelOp);
  Location loc = parallelOp.getLoc();
  auto reductionOp = cast<scf::ReduceOp>(parallelOp.getBody()->getTerminator());

  // For a parallel loop, we essentially need to create an n-dimensional loop
  // nest. We do this by translating to scf.for ops and have those lowered in
  // a further rewrite. If a parallel loop contains reductions (and thus
  // returns values), forward the initial values for the reductions down the
  // loop hierarchy and bubble up the results by modifying the "yield"
  // terminator.
  SmallVector<Value, 4> iterArgs = llvm::to_vector<4>(parallelOp.getInitVals());
  SmallVector<Value, 4> ivs;
  ivs.reserve(parallelOp.getNumLoops());
  bool first = true;
  SmallVector<Value, 4> loopResults(iterArgs);
  for (auto [iv, lower, upper, step] :
       llvm::zip(parallelOp.getInductionVars(), parallelOp.getLowerBound(),
                 parallelOp.getUpperBound(), parallelOp.getStep())) {
    scf::ForOp forOp =
        scf::ForOp::create(rewriter, loc, lower, upper, step, iterArgs);
    ivs.push_back(forOp.getInductionVar());
    auto iterRange = forOp.getRegionIterArgs();
    iterArgs.assign(iterRange.begin(), iterRange.end());

    if (first) {
      // Store the results of the outermost loop that will be used to replace
      // the results of the parallel loop when it is fully rewritten.
      loopResults.assign(forOp.result_begin(), forOp.result_end());
      first = false;
    } else if (!forOp.getResults().empty()) {
      // A loop is constructed with an empty "yield" terminator if there are
      // no results.
      rewriter.setInsertionPointToEnd(rewriter.getInsertionBlock());
      scf::YieldOp::create(rewriter, loc, forOp.getResults());
    }

    rewriter.setInsertionPointToStart(forOp.getBody());
  }

  // First, merge reduction blocks into the main region.
  SmallVector<Value> yieldOperands;
  yieldOperands.reserve(parallelOp.getNumResults());
  for (int64_t i = 0, e = parallelOp.getNumResults(); i < e; ++i) {
    Block &reductionBody = reductionOp.getReductions()[i].front();
    Value arg = iterArgs[yieldOperands.size()];
    yieldOperands.push_back(
        cast<scf::ReduceReturnOp>(reductionBody.getTerminator()).getResult());
    rewriter.eraseOp(reductionBody.getTerminator());
    rewriter.inlineBlockBefore(&reductionBody, reductionOp,
                               {arg, reductionOp.getOperands()[i]});
  }
  rewriter.eraseOp(reductionOp);

  // Then merge the loop body without the terminator.
  Block *newBody = rewriter.getInsertionBlock();
  if (newBody->empty())
    rewriter.mergeBlocks(parallelOp.getBody(), newBody, ivs);
  else
    rewriter.inlineBlockBefore(parallelOp.getBody(), newBody->getTerminator(),
                               ivs);

  // Finally, create the terminator if required (for loops with no results, it
  // has been already created in loop construction).
  if (!yieldOperands.empty()) {
    rewriter.setInsertionPointToEnd(rewriter.getInsertionBlock());
    scf::YieldOp::create(rewriter, loc, yieldOperands);
  }

  rewriter.replaceOp(parallelOp, loopResults);
}

/// Merges `inner`, found by getBlockReducedLoop in the body of `pop`, into
/// `pop`. Each iteration of the merged loop accumulates what `inner` reduced;
/// these atomics are added to `accumulations`. The dimensions of `pop` come
/// first in the merged loop.
///
/// parallel (%i) {
///   %r = parallel (%j) init(%identity) {
///     A()
///     reduce(%v)
///   }
///   enzyme.atomic_rmw addf %r, %m[%i]
/// }
/// ->
/// parallel (%i, %j) {
///   A()
///   enzyme.atomic_rmw addf %v, %m[%i]
/// }
static scf::ParallelOp
mergeReducedLoop(PatternRewriter &rewriter, scf::ParallelOp pop,
                 scf::ParallelOp inner,
                 SmallVectorImpl<enzyme::AtomicRMWOp> &accumulations) {
  auto concat = [](ValueRange outer, ValueRange inner) {
    SmallVector<Value> all(outer);
    llvm::append_range(all, inner);
    return all;
  };
  OpBuilder::InsertionGuard insertionGuard(rewriter);
  rewriter.setInsertionPoint(pop);
  auto merged = scf::ParallelOp::create(
      rewriter, pop.getLoc(),
      concat(pop.getLowerBound(), inner.getLowerBound()),
      concat(pop.getUpperBound(), inner.getUpperBound()),
      concat(pop.getStep(), inner.getStep()));
  merged->setDiscardableAttrs(pop->getDiscardableAttrDictionary());
  SmallVector<Value> ivs = llvm::to_vector_of<Value>(merged.getInductionVars());
  unsigned numOuterLoops = pop.getNumLoops();

  auto reduce = cast<scf::ReduceOp>(inner.getBody()->getTerminator());
  for (Operation *user : inner->getUsers())
    accumulations.push_back(cast<enzyme::AtomicRMWOp>(user));
  rewriter.inlineBlockBefore(inner.getBody(), inner,
                             ValueRange(ivs).drop_front(numOuterLoops));
  rewriter.replaceOp(inner, SmallVector<Value>(reduce.getOperands()));
  rewriter.eraseOp(reduce);

  rewriter.eraseOp(pop.getBody()->getTerminator());
  rewriter.inlineBlockBefore(pop.getBody(), merged.getBody()->getTerminator(),
                             ValueRange(ivs).take_front(numOuterLoops));
  rewriter.eraseOp(pop);
  return merged;
}

/// Once the body of `pop`, the parallel loop of a wrapper, is cloned through
/// `mapping` into `blockPop`, the block loop of a grid loop -- into `guard`
/// if one keeps the threads past the end of the iterations from running it
/// -- makes the block loop reduce what `pop` reduces and what
/// `accumulations`, atomics in the body of `pop` whose indices do not depend
/// on the dimensions of the block, accumulate. The grid loop accumulates each
/// block's reductions. A reduction whose result is unused is dropped. Returns
/// the new block loop.
///
/// grid {
///   block {
///     A()
///     enzyme.atomic_rmw addf %w, %n[%i]
///   }
/// }
/// ->
/// grid {
///   %b:2 = block init(%identity, %identity) {
///     A()
///     reduce(%v, %w)
///   }
///   enzyme.atomic_rmw addf %b#0, %m[]
///   enzyme.atomic_rmw addf %b#1, %n[%i]
/// }
static scf::ParallelOp
moveReductionsIntoBlock(PatternRewriter &rewriter, scf::ParallelOp pop,
                        scf::ParallelOp blockPop, scf::IfOp guard,
                        ArrayRef<enzyme::AtomicRMWOp> accumulations,
                        IRMapping &mapping) {
  SmallVector<unsigned> used;
  for (OpResult result : pop.getResults())
    if (!result.use_empty())
      used.push_back(result.getResultNumber());
  if (used.empty() && accumulations.empty())
    return blockPop;
  Location loc = pop.getLoc();
  auto reduce = cast<scf::ReduceOp>(pop.getBody()->getTerminator());
  SmallVector<Value> values, inits;
  for (unsigned i : used) {
    values.push_back(mapping.lookupOrDefault(reduce.getOperands()[i]));
    inits.push_back(pop.getInitVals()[i]);
  }
  rewriter.setInsertionPoint(blockPop);
  for (enzyme::AtomicRMWOp rmw : accumulations) {
    values.push_back(mapping.lookupOrDefault(rmw.getValue()));
    inits.push_back(arith::getIdentityValue(
        rmw.getKind(), rmw.getValue().getType(), rewriter, rmw.getLoc()));
  }

  // A thread past the end of the iterations reduces the identity.
  if (guard) {
    rewriter.setInsertionPoint(guard);
    auto newGuard =
        scf::IfOp::create(rewriter, loc, ValueRange(values).getTypes(),
                          guard.getCondition(), /*withElseRegion=*/true);
    rewriter.eraseOp(guard.thenBlock()->getTerminator());
    rewriter.mergeBlocks(guard.thenBlock(), newGuard.thenBlock());
    rewriter.setInsertionPointToEnd(newGuard.thenBlock());
    scf::YieldOp::create(rewriter, loc, values);
    rewriter.setInsertionPointToEnd(newGuard.elseBlock());
    scf::YieldOp::create(rewriter, loc, inits);
    rewriter.eraseOp(guard);
    values.assign(newGuard.getResults().begin(), newGuard.getResults().end());
  }

  rewriter.setInsertionPoint(blockPop);
  auto newBlockPop = scf::ParallelOp::create(
      rewriter, loc, blockPop.getLowerBound(), blockPop.getUpperBound(),
      blockPop.getStep(), inits);
  for (Value &value : values)
    if (auto arg = dyn_cast<BlockArgument>(value);
        arg && arg.getOwner() == blockPop.getBody())
      value = newBlockPop.getInductionVars()[arg.getArgNumber()];
  rewriter.eraseOp(blockPop.getBody()->getTerminator());
  rewriter.mergeBlocks(blockPop.getBody(), newBlockPop.getBody(),
                       newBlockPop.getInductionVars());
  rewriter.setInsertionPointToEnd(newBlockPop.getBody());
  auto newReduce = scf::ReduceOp::create(rewriter, loc, values);
  MutableArrayRef<Region> newReductions = newReduce.getReductions();
  for (auto [region, i] :
       llvm::zip_equal(newReductions.take_front(used.size()), used)) {
    rewriter.eraseBlock(&region.front());
    rewriter.cloneRegionBefore(reduce.getReductions()[i], region, region.end());
  }
  for (auto [region, accumulation] :
       llvm::zip_equal(newReductions.drop_front(used.size()), accumulations)) {
    enzyme::AtomicRMWOp rmw = accumulation;
    Block &block = region.front();
    rewriter.setInsertionPointToEnd(&block);
    Value combined =
        arith::getReductionOp(rmw.getKind(), rewriter, rmw.getLoc(),
                              block.getArgument(0), block.getArgument(1));
    scf::ReduceReturnOp::create(rewriter, rmw.getLoc(), combined);
  }

  // Accumulate the reduction of each block.
  rewriter.setInsertionPointAfter(newBlockPop);
  for (auto [i, blockResult] : llvm::zip_equal(
           used, newBlockPop.getResults().take_front(used.size()))) {
    OpResult result = pop->getResult(i);
    for (Operation *user : llvm::make_early_inc_range(result.getUsers())) {
      IRMapping accumulationMapping;
      accumulationMapping.map(result, blockResult);
      rewriter.clone(*user, accumulationMapping);
      rewriter.eraseOp(user);
    }
  }
  for (auto [accumulation, blockResult] : llvm::zip_equal(
           accumulations, newBlockPop.getResults().drop_front(used.size()))) {
    enzyme::AtomicRMWOp rmw = accumulation;
    auto blockRmw =
        mapping.lookup(rmw.getResult()).getDefiningOp<enzyme::AtomicRMWOp>();
    BackwardSliceOptions options;
    options.inclusive = true;
    options.omitBlockArguments = true;
    options.filter = [&](Operation *op) {
      return newBlockPop->isProperAncestor(op);
    };
    SetVector<Operation *> slice;
    for (Value index : blockRmw.getIndices()) {
      LogicalResult computed = getBackwardSlice(index, &slice, options);
      assert(succeeded(computed) && "indices are computed by arith ops");
      (void)computed;
    }
    IRMapping accumulationMapping;
    for (Operation *op : slice)
      rewriter.clone(*op, accumulationMapping);
    accumulationMapping.map(blockRmw.getValue(), blockResult);
    rewriter.clone(*blockRmw, accumulationMapping);
    rewriter.eraseOp(blockRmw);
  }
  rewriter.eraseOp(blockPop);
  return newBlockPop;
}

/// TODO Look or any barriers and if they are we must preserve the threads it
/// syncs at to be block threads
///
/// parallel {
///   A()
/// }
///
/// ->
///
/// parallel {
///   parallel {
///     A()
///   }
/// }
///
///
/// Splitting an iteration variable to grid/block one:
/// parallel i = 0 to i_bound {
///   A(i)
/// }
/// ->
/// parallel i = 0 to i_bound / BLOCK_SIZE {
///   parallel j = 0 to BLOCK_SIZE {
///     A(i * BLOCK_SIZE + j)
///   }
/// }
///
/// Making iteration variables with constant bounds block iteration variables:
/// parallel i = 0 to var_i_bound, j = 0 to const_j_bound {
///   A(i, j)
/// }
/// ->
/// parallel i = 0 to var_i_bound {
///   parallel j = 0 to const_j_bound {
///     A(i, j)
///   }
/// }
///
#if 1
struct SplitParallelOp : public OpRewritePattern<enzymexla::GPUWrapperOp> {
  bool emitAlternatives;
  /// Block size to split with, or 0 to pick one automatically.
  unsigned fixedBlockSize;
  explicit SplitParallelOp(MLIRContext *context, bool emitAlternatives,
                           unsigned fixedBlockSize)
      : OpRewritePattern<enzymexla::GPUWrapperOp>(context),
        emitAlternatives(emitAlternatives), fixedBlockSize(fixedBlockSize) {}
  const char *PATTERN = "split-parallel-op";

  // TODO this should differ from arch to arch
  const unsigned MAX_GPU_THREADS = 1024;

  const std::vector<unsigned> ALTERNATIVE_KERNEL_BLOCK_SIZES = {
      32 * 1, 32 * 2, 32 * 4, 32 * 8, 32 * 16, 32 * 32};

  LogicalResult matchAndRewrite(enzymexla::GPUWrapperOp wrapper,
                                PatternRewriter &rewriter) const override {
    scf::ParallelOp pop = getDirectlyNestedSingleParallel(
        wrapper.getBody(), /*allowAllocas=*/false,
        /*allowIndexComputation=*/false, /*allowAccumulations=*/true);
    if (!pop)
      return failure();
    if (pop.getNumResults() != 0 && !isBlockReducible(PATTERN, pop))
      return failure();
    bool child = false;
    for (Operation &op : *pop.getBody())
      if (isa<scf::ParallelOp>(&op))
        child = true;
    // Dimensions that index what the block accumulates stay in the grid.
    unsigned numGridOnlyDims = 0;
    SmallVector<enzyme::AtomicRMWOp> accumulations;
    enzymexla::GPUWrapperOp unmerged;
    if (child) {
      // The nested loops of an alternative are already a grid and a block.
      scf::ParallelOp inner;
      if (!wrapper->getParentOfType<enzymexla::AlternativesOp>())
        inner = getBlockReducedLoop(PATTERN, pop);
      if (!inner) {
        LLVM_DEBUG(DBGS() << "only single parallel ops\n");
        return failure();
      }
      rewriter.setInsertionPoint(wrapper);
      unmerged = cast<enzymexla::GPUWrapperOp>(rewriter.clone(*wrapper));
      // A launch has three grid dimensions.
      if (pop.getNumLoops() <= 3)
        numGridOnlyDims = pop.getNumLoops();
      rewriter.setInsertionPoint(wrapper);
      pop = mergeReducedLoop(rewriter, pop, inner, accumulations);
    }

    auto loc = pop->getLoc();
    auto cloneWrapper = [&](SmallVectorImpl<enzyme::AtomicRMWOp> &cloned) {
      IRMapping mapping;
      auto newWrapper = cast<enzymexla::GPUWrapperOp>(
          rewriter.clone(*wrapper.getOperation(), mapping));
      for (enzyme::AtomicRMWOp rmw : accumulations)
        cloned.push_back(mapping.lookup(rmw.getResult())
                             .getDefiningOp<enzyme::AtomicRMWOp>());
      return newWrapper;
    };

    int curRegion = 0;
    llvm::SmallSet<int, 6> emittedBlockSizes;
    std::vector<Attribute> descs;
    auto emitAlternative = [&](int defaultThreads,
                               enzymexla::AlternativesOp alternativesOp) {
      auto block = &*alternativesOp->getRegion(curRegion).begin();
      rewriter.setInsertionPointToStart(block);
      // TODO not very efficient...
      SmallVector<enzyme::AtomicRMWOp> newAccumulations;
      auto newWrapper = cloneWrapper(newAccumulations);
      auto blockSize = createSplitOp(newWrapper, defaultThreads, rewriter,
                                     newAccumulations, numGridOnlyDims);
      if (blockSize == -1) {
        // Failed: the wrapper is gone.
      } else if (emittedBlockSizes.contains(blockSize)) {
        rewriter.eraseOp(newWrapper);
      } else {
        emittedBlockSizes.insert(blockSize);
        descs.push_back(rewriter.getStringAttr(
            std::string("block_size=" + std::to_string(blockSize) + ",")));
        curRegion++;
      }
    };
    auto exactMatch = [&](enzymexla::AlternativesOp alternativesOp,
                          ArrayRef<int> dimOf) {
      auto block = &*alternativesOp->getRegion(curRegion).begin();
      rewriter.setInsertionPointToStart(block);
      // TODO not very efficient...
      SmallVector<enzyme::AtomicRMWOp> newAccumulations;
      auto newWrapper = cloneWrapper(newAccumulations);
      scf::ParallelOp pop = getDirectlyNestedSingleParallel(
          newWrapper.getBody(), /*allowAllocas=*/false,
          /*allowIndexComputation=*/false, /*allowAccumulations=*/true);
      auto loc = pop->getLoc();

      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(pop);
      Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
      Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);

      SmallVector<Value, 3> lbs[2], ubs[2], steps[2];
      for (unsigned i = 0; i < 6; i++) {
        unsigned half = i / 3;
        if (dimOf[i] < 0) {
          lbs[half].push_back(zero);
          ubs[half].push_back(one);
          steps[half].push_back(one);
        } else {
          lbs[half].push_back(pop.getLowerBound()[dimOf[i]]);
          ubs[half].push_back(pop.getUpperBound()[dimOf[i]]);
          steps[half].push_back(pop.getStep()[dimOf[i]]);
        }
      }

      auto gridPop =
          scf::ParallelOp::create(rewriter, loc, lbs[0], ubs[0], steps[0]);
      rewriter.setInsertionPointToStart(gridPop.getBody());
      auto blockPop =
          scf::ParallelOp::create(rewriter, loc, lbs[1], ubs[1], steps[1]);
      rewriter.setInsertionPointToStart(blockPop.getBody());

      IRMapping mapping;
      for (unsigned i = 0; i < 6; i++) {
        if (dimOf[i] < 0)
          continue;
        auto newPop = i < 3 ? gridPop : blockPop;
        mapping.map(pop.getBody()->getArgument(dimOf[i]),
                    newPop.getBody()->getArgument(i % 3));
      }

      for (auto &op : pop.getBody()->without_terminator())
        rewriter.clone(op, mapping);
      // The threads accumulate on their own if the block has a dimension that
      // indexes what they accumulate.
      if (llvm::any_of(dimOf.drop_front(3), [&](int dim) {
            return dim >= 0 && static_cast<unsigned>(dim) < numGridOnlyDims;
          }))
        newAccumulations.clear();
      moveReductionsIntoBlock(rewriter, pop, blockPop, /*guard=*/nullptr,
                              newAccumulations, mapping);
      rewriter.eraseOp(pop);
      emittedBlockSizes.insert(-1);
      descs.push_back(rewriter.getStringAttr(
          std::string("block_size=" + std::to_string(-1) + ",")));
      curRegion++;
    };

    SmallVector<int, 6> exactDims;
    bool hasExactMatch = matchWrapperShape(pop, wrapper, exactDims);

    // Pick a single launch shape when not emitting autotuning alternatives:
    // preserve the wrapper's exact grid/block bounds or recorded thread
    // indices when available, otherwise split with the first candidate block
    // size that fits.
    auto emitSingleFallback = [&](enzymexla::AlternativesOp alternativesOp) {
      if (hasExactMatch) {
        exactMatch(alternativesOp, exactDims);
      } else if (pop->hasAttr("enzymexla.kernel_thread_indices")) {
        // The exact-shape fallback needs the six grid and block bounds;
        // a collapsed parallel op does not have them, so reproduce the
        // recorded original block shape instead.
        emitAlternative(-1, alternativesOp);
      } else {
        // No exact shape and no recorded shape: try the alternative
        // block sizes until one splits.
        for (unsigned blockSize : ALTERNATIVE_KERNEL_BLOCK_SIZES) {
          emitAlternative(blockSize, alternativesOp);
          if (curRegion != 0)
            break;
        }
      }
      if (curRegion == 0)
        emitAlternative(-1, alternativesOp);
    };

    enzymexla::AlternativesOp alternativesOp = nullptr;
    if (fixedBlockSize != 0) {
      alternativesOp = enzymexla::AlternativesOp::create(rewriter, loc, 1);
      alternativesOp->setAttr("alternatives.type",
                              rewriter.getStringAttr("gpu_kernel"));
      emitAlternative(fixedBlockSize, alternativesOp);
      if (curRegion == 0) {
        LLVM_DEBUG(DBGS() << "block size " << fixedBlockSize
                          << " does not split the kernel, falling back\n");
        emitSingleFallback(alternativesOp);
      }
      alternativesOp->setAttr("alternatives.descs",
                              rewriter.getArrayAttr(descs));
    } else if (emitAlternatives && shouldEmitAlternatives(pop)) {
      alternativesOp = enzymexla::AlternativesOp::create(
          rewriter, loc, ALTERNATIVE_KERNEL_BLOCK_SIZES.size() + hasExactMatch);
      alternativesOp->setAttr("alternatives.type",
                              rewriter.getStringAttr("gpu_kernel"));
      for (unsigned blockSize : ALTERNATIVE_KERNEL_BLOCK_SIZES) {
        emitAlternative(blockSize, alternativesOp);
      }
      assert(wrapper.getOperands().size() == 6);
      if (hasExactMatch) {
        exactMatch(alternativesOp, exactDims);
      }
      alternativesOp->setAttr("alternatives.descs",
                              rewriter.getArrayAttr(descs));
      if (curRegion != 0)
        shrinkAlternativesOp(alternativesOp, curRegion, rewriter);
    } else {
      alternativesOp = enzymexla::AlternativesOp::create(rewriter, loc, 1);
      alternativesOp->setAttr("alternatives.type",
                              rewriter.getStringAttr("gpu_kernel"));
      emitSingleFallback(alternativesOp);
      alternativesOp->setAttr("alternatives.descs",
                              rewriter.getArrayAttr(descs));
    }

    if (curRegion == 0 && unmerged) {
      // Too many dimensions remain with those of the inner loop.
      rewriter.eraseOp(alternativesOp);
      scf::ParallelOp outer = getDirectlyNestedSingleParallel(
          unmerged.getBody(), /*allowAllocas=*/false,
          /*allowIndexComputation=*/false, /*allowAccumulations=*/true);
      serializeParallel(rewriter,
                        *outer.getBody()->getOps<scf::ParallelOp>().begin());
      rewriter.replaceOp(wrapper, unmerged->getResults());
      return success();
    }
    if (unmerged)
      rewriter.eraseOp(unmerged);

    if (curRegion == 0) {
      // Nothing split: every candidate block size failed, and the shape could
      // not be recovered from the wrapper either. Dropping the kernel here
      // silently turns the launch into a no-op that leaves its outputs
      // untouched, so say so rather than miscompiling.
      wrapper.emitError()
          << "no block size splits this kernel and its " << pop.getNumLoops()
          << " parallel dimensions do not match the wrapper's grid and block "
             "bounds; the kernel would be dropped";
      rewriter.eraseOp(alternativesOp);
      rewriter.setInsertionPoint(wrapper);
      auto err = arith::ConstantIndexOp::create(
          rewriter, loc, CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES);
      rewriter.replaceOp(wrapper, err->getResults());
      return success();
    }

    rewriter.setInsertionPoint(wrapper);
    auto zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    rewriter.replaceOp(wrapper, zero->getResults());

    return success();
  }

  // Get the IVs that are synced over
  llvm::SmallVector<BlockArgument, 3> getSyncIVs(scf::ParallelOp pop) const {
    llvm::SmallVector<BlockArgument, 3> syncIVs;
    pop->walk([&](enzymexla::BarrierOp barrier) {
      for (auto o : barrier.getOperands())
        if (auto ba = dyn_cast<BlockArgument>(o))
          if (std::find(syncIVs.begin(), syncIVs.end(), ba) == syncIVs.end())
            syncIVs.push_back(ba);
    });
    return syncIVs;
  }

  // If the parallel op is suitable for emitting alternatives
  bool shouldEmitAlternatives(scf::ParallelOp pop) const {
    auto dea = pop->getAttrOfType<DenseElementsAttr>(
        "enzymexla.kernel_thread_indices");

    auto syncIVs = getSyncIVs(pop);

    if (!dea && syncIVs.empty())
      return true;

    auto upperBounds = getUpperBounds<6>(pop);

    // If any of the original dimensions were not consts we cannot effectively
    // vary the block size as we cannot make proper assumptions about the
    // resulting block size and transforming what was originally a block dim
    // into a grid dim usually has bad effects on performance
    return (!dea ||
            llvm::all_of(dea.getValues<IntegerAttr>(),
                         [&](auto index_) {
                           auto index = index_.getValue().getLimitedValue();
                           auto cst = getConstantInteger(upperBounds[index]);
                           return cst;
                         })) &&
           llvm::all_of(syncIVs, [&](BlockArgument bo) {
             auto cst = getConstantInteger(upperBounds[bo.getArgNumber()]);
             return cst;
           });
  }

  // If maxThreads == -1, then pick the original block dims, otherwise try to
  // maximize the block size up to maxThreads
  //
  // Returns the resulting block size if it is static; if it is dynamic, returns
  // 0, if we failed to split the parallel op, then returns -1
  //
  // The threads of a block combine the accumulations, whose indices depend on
  // the first numGridOnlyDims dimensions only, unless that leaves less than a
  // warp to a block
  int createSplitOp(enzymexla::GPUWrapperOp wrapper, int maxThreads,
                    PatternRewriter &rewriter,
                    ArrayRef<enzyme::AtomicRMWOp> accumulations,
                    unsigned numGridOnlyDims) const {
    mlir::OpBuilder::InsertionGuard guard(rewriter);

    scf::ParallelOp pop = getDirectlyNestedSingleParallel(
        wrapper.getBody(), /*allowAllocas=*/false,
        /*allowIndexComputation=*/false, /*allowAccumulations=*/true);

    auto loc = pop->getLoc();

    auto upperBounds = getUpperBounds<6>(pop);
    int totalDims = upperBounds.size();

    SmallVector<Value, 6> origLowerBounds(pop.getLowerBound().begin(),
                                          pop.getLowerBound().end());

    SmallVector<Value, 3> blockDims;
    SmallVector<Value, 3> gridDims;
    // Arg ids in the original parallel block
    SmallVector<int, 3> blockArgId;
    SmallVector<int, 3> gridArgId;

    SmallVector<int, 3> originalBlockDimIndices = [&]() {
      SmallVector<int, 3> tmp;
      if (maxThreads == -1) {
        auto dea = pop->getAttrOfType<DenseElementsAttr>(
            "enzymexla.kernel_thread_indices");
        // Without the recorded thread indices there is no original block
        // shape to reproduce; the caller falls back to a chosen size.
        if (!dea)
          return tmp;
        for (auto index_ : dea.getValues<IntegerAttr>()) {
          auto index = index_.getValue().getLimitedValue();
          tmp.push_back(index);
        }
      }
      return tmp;
    }();
    auto isOriginalBlockDim = [&](int index) {
      return std::find(originalBlockDimIndices.begin(),
                       originalBlockDimIndices.end(),
                       index) != originalBlockDimIndices.end();
    };

    auto mustBeBlockIVs = getSyncIVs(pop);
    auto isMustBeBlockIV = [&](int index) {
      auto ba = pop.getBody()->getArgument(index);
      return std::find(mustBeBlockIVs.begin(), mustBeBlockIVs.end(), ba) !=
             mustBeBlockIVs.end();
    };

    if (maxThreads != -1 && numGridOnlyDims != 0) {
      int64_t threads = 1;
      for (unsigned i = numGridOnlyDims; i < upperBounds.size(); ++i) {
        std::optional<int64_t> bound = getConstantInteger(upperBounds[i]);
        // A dimension too large for the block is split to fill it.
        threads = bound ? std::min<int64_t>(threads * *bound, maxThreads)
                        : maxThreads;
      }
      if (threads < WARP_SIZE)
        numGridOnlyDims = 0;
    }
    auto isGridOnlyDim = [&](int index) {
      return static_cast<unsigned>(index) < numGridOnlyDims;
    };

    int threadNum = 1;

    for (int i = totalDims - 1; i >= 0; i--) {
      auto &bound = upperBounds[i];
      int val = 0;
      APInt aval;
      if (matchPattern(bound, m_ConstantInt(&aval)))
        val = (int)aval.getSExtValue();
      if (isMustBeBlockIV(i)) {
        blockDims.insert(blockDims.begin(), bound);
        blockArgId.insert(blockArgId.begin(), i);
        threadNum *= val;
      }
    }
    assert(threadNum >= 0 && threadNum <= (int)MAX_GPU_THREADS);

    if (mustBeBlockIVs.empty()) {
      // TODO We can actually add more block dims even if there were IVs that
      // need to be synced over if we can prove that there will be no barriers
      // in divergent branches (i.e. same loop trip count or if conditions of
      // regions containing barriers, check the parallel loop unroll logic)
      for (int i = totalDims - 1; i >= 0; i--) {
        if (isMustBeBlockIV(i))
          // Already added
          continue;
        auto &bound = upperBounds[i];
        int val = 1;
        APInt aval;
        bool cst = false;
        if (matchPattern(bound, m_ConstantInt(&aval))) {
          val = (int)aval.getSExtValue();
          cst = true;
        }
        bool isBlockDim = [&]() {
          if (maxThreads != -1) {
            return cst && !isGridOnlyDim(i) && blockDims.size() < 3 &&
                   threadNum * val <= maxThreads;
          } else {
            return isOriginalBlockDim(i);
          }
        }();

        if (isBlockDim) {
          blockDims.insert(blockDims.begin(), bound);
          blockArgId.insert(blockArgId.begin(), i);
          threadNum *= val;
        } else {
          gridDims.insert(gridDims.begin(), bound);
          gridArgId.insert(gridArgId.begin(), i);
        }
      }
    } else {
      for (int i = totalDims - 1; i >= 0; i--) {
        if (isMustBeBlockIV(i))
          // Already added
          continue;
        auto &bound = upperBounds[i];
        gridDims.insert(gridDims.begin(), bound);
        gridArgId.insert(gridArgId.begin(), i);
      }
    }

    // TODO if we have too many dims, we have to merge some of them - currently
    // unsupported - we need to have some kernel structure preservation to
    // support all cases currently
    if (gridDims.size() > 3) {
      rewriter.setInsertionPoint(wrapper);
      auto err = arith::ConstantIndexOp::create(
          rewriter, loc, CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES);
      rewriter.replaceOp(wrapper, err->getResults());
      return -1;
    }

    rewriter.setInsertionPoint(pop);
    auto zeroindex = arith::ConstantIndexOp::create(rewriter, loc, 0);
    auto oneindex = arith::ConstantIndexOp::create(rewriter, loc, 1);

    SmallVector<Value, 6> tripCounts(totalDims);
    for (int i = 0; i < totalDims; i++) {
      if (matchPattern(origLowerBounds[i], m_Zero()))
        tripCounts[i] = upperBounds[i];
      else
        tripCounts[i] = arith::SubIOp::create(rewriter, loc, upperBounds[i],
                                              origLowerBounds[i]);
    }

    for (unsigned i = 0; i < gridDims.size(); i++)
      gridDims[i] = tripCounts[gridArgId[i]];
    for (unsigned i = 0; i < blockDims.size(); i++)
      blockDims[i] = tripCounts[blockArgId[i]];

    unsigned splitDims = 0;
    SmallVector<int, 3> gi;
    SmallVector<int, 3> bi;
    if (gridDims.size() == 0) {
      gridDims.push_back(oneindex);
      // Put a random index, we will override it
      gridArgId.push_back(0);
    } else if (maxThreads != -1 && threadNum <= maxThreads / 2 &&
               mustBeBlockIVs.empty() && blockDims.size() < 3 &&
               !isGridOnlyDim(gridArgId.back()) &&
               (numGridOnlyDims == 0 || threadNum < WARP_SIZE)) {
      // If we are not getting enough parallelism in the block, use part of the
      // grid dims. A warp is enough for a block that combines accumulations.

      // TODO we have to be careful to not exceed max z dimension in block, it
      // is lower than the 1024 max for the x and y

      // TODO we can actually generate multiple kernels here and dynamically
      // split from the grid dimension that has enough parallelism in it

      unsigned threadsLeft =
          (llvm::bit_floor(static_cast<unsigned>(maxThreads) /
                           static_cast<unsigned>(threadNum)));
      threadNum *= threadsLeft;
      assert(threadNum <= maxThreads);

      // TODO what should the number here be
      // How many dims to take from the grid
      splitDims = 1;
      assert(splitDims <= gridDims.size());
      assert(splitDims + blockDims.size() <= 3);

      // Which grid dims to take
      for (unsigned i = 0; i < splitDims; i++)
        gi.push_back(gridDims.size() - 1 - i);
      // Which block dims they correspond to
      for (unsigned i = 0; i < splitDims; i++) {
        bi.push_back(i);
        blockArgId.insert(blockArgId.begin(), gridArgId[gi[i]]);
      }

      SmallVector<Value, 3> newBlockDims;
      // TODO try our best to make them divisors of the gridDims
      rewriter.setInsertionPoint(pop);
      if (splitDims == 1)
        newBlockDims = {
            arith::ConstantIndexOp::create(rewriter, loc, threadsLeft),
        };
      else if (splitDims == 2)
        // TODO
        assert(0);
      else if (splitDims == 3)
        // TODO
        assert(0);
      else
        assert(0);
      newBlockDims.insert(newBlockDims.end(), blockDims.begin(),
                          blockDims.end());

      for (unsigned i = 0; i < splitDims; i++) {
        // newGridDims[j] = ((gridDims[j] - 1) / newBlockDims[i]) + 1;
        auto sub =
            arith::SubIOp::create(rewriter, loc, gridDims[gi[i]], oneindex);
        auto div =
            arith::DivUIOp::create(rewriter, loc, sub, newBlockDims[bi[i]]);
        gridDims[gi[i]] = arith::AddIOp::create(rewriter, loc, div, oneindex);
      }
      blockDims = newBlockDims;
    }

    LLVM_DEBUG(DBGS() << "converting to block with threadNum: " << threadNum
                      << ", dims: " << blockDims.size() << "\n";);

    SmallVector<Value, 3> lowerBoundsGrid(gridDims.size(), zeroindex);
    SmallVector<Value, 3> stepsGrid(gridDims.size(), oneindex);
    SmallVector<Value, 3> lowerBoundsBlock(blockDims.size(), zeroindex);
    SmallVector<Value, 3> stepsBlock(blockDims.size(), oneindex);

    rewriter.setInsertionPoint(pop);
    auto gridPop = scf::ParallelOp::create(rewriter, loc, lowerBoundsGrid,
                                           gridDims, stepsGrid);
    rewriter.setInsertionPointToStart(gridPop.getBody());
    auto blockPop = scf::ParallelOp::create(rewriter, loc, lowerBoundsBlock,
                                            blockDims, stepsBlock);
    rewriter.setInsertionPointToStart(blockPop.getBody());

    IRMapping mapping;
    for (unsigned i = 0; i < gridDims.size(); i++) {
      Value iv;
      if (matchPattern(origLowerBounds[gridArgId[i]], m_Zero()))
        iv = gridPop.getBody()->getArgument(i);
      else
        iv = arith::AddIOp::create(rewriter, loc,
                                   gridPop.getBody()->getArgument(i),
                                   origLowerBounds[gridArgId[i]]);
      mapping.map(pop.getBody()->getArgument(gridArgId[i]), iv);
    }

    for (unsigned i = 0; i < blockDims.size(); i++) {
      Value iv;
      if (matchPattern(origLowerBounds[blockArgId[i]], m_Zero()))
        iv = blockPop.getBody()->getArgument(i);
      else
        iv = arith::AddIOp::create(rewriter, loc,
                                   blockPop.getBody()->getArgument(i),
                                   origLowerBounds[blockArgId[i]]);
      mapping.map(pop.getBody()->getArgument(blockArgId[i]), iv);
    }

    // For the split dims, calculate the equivalent threadId and map that
    // instead
    scf::IfOp boundsGuard;
    if (splitDims > 0) {
      Value cond;
      // SmallVector<Value, 3> threadId(splitDims);
      for (unsigned i = 0; i < splitDims; i++) {
        // threadIndex = blockIdx * blockDim + threadIdx
        // threadIndex < original upperBound
        //
        // Currently we do not care if the split dim correspond to the same
        // block/thread index, so we might do something like blockIdx.x *
        // blockDim.x + threadIdx.y, should we try to rearrange dims to match
        // them?
        auto mul = arith::MulIOp::create(rewriter, loc,
                                         gridPop.getBody()->getArgument(gi[i]),
                                         blockDims[bi[i]]);
        auto threadId = arith::AddIOp::create(
            rewriter, loc, mul, blockPop.getBody()->getArgument(bi[i]));
        assert(blockArgId[bi[i]] == gridArgId[gi[i]]);
        // Add lower bound offset: mapped IV = threadId + lb
        auto adjustedThreadId = arith::AddIOp::create(
            rewriter, loc, threadId, origLowerBounds[gridArgId[gi[i]]]);
        mapping.map(pop.getBody()->getArgument(gridArgId[gi[i]]),
                    adjustedThreadId);
        // Bound check against trip count (ub - lb), not upper bound
        auto threadCond =
            arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::ult,
                                  threadId, tripCounts[gridArgId[gi[i]]]);
        if (i == 0)
          cond = threadCond.getResult();
        else
          cond = arith::AndIOp::create(rewriter, loc, threadCond, cond)
                     .getResult();
      }
      boundsGuard = scf::IfOp::create(rewriter, loc, cond);
      rewriter.setInsertionPointToStart(boundsGuard.thenBlock());
    }

    for (auto &op : pop.getBody()->without_terminator())
      rewriter.clone(op, mapping);
    // Without a dimension kept in the grid, the indices vary within the block.
    if (numGridOnlyDims == 0 || llvm::any_of(blockArgId, isGridOnlyDim))
      accumulations = {};
    moveReductionsIntoBlock(rewriter, pop, blockPop, boundsGuard, accumulations,
                            mapping);

    rewriter.eraseOp(pop);

    return threadNum;
  }
};
#endif

// TODO handle something like this if it happens
//
// scf.parallel {
//   scf.parallel {
//     A()
//   }
//   scf.parallel {
//     B()
//   }
// }
//

/// scf.parallel {
///   A()
///   scf.parallel {
///     B()
///   }
///   C()
/// }
///
/// ->
///
/// scf.parallel {
///   scf.parallel {
///     A'()
///     barrier
///     B()
///     barrier
///     C'()
///   }
/// }
static Operation *ancestorOpInBlock(Operation *op, Block *block) {
  while (op && op->getBlock() != block)
    op = op->getParentOp();
  return op;
}

struct ParallelizeBlockOps : public OpRewritePattern<scf::ParallelOp> {
  using OpRewritePattern<scf::ParallelOp>::OpRewritePattern;

  const char *PATTERN = "parallelize-block-ops";
  LogicalResult matchAndRewrite(scf::ParallelOp pop,
                                PatternRewriter &rewriter) const override {
    if (!pop->getParentOfType<scf::ParallelOp>()) {
      LLVM_DEBUG(DBGS() << "ignoring non nested parallel op\n");
      return failure();
    }
    if (pop.getNumResults()) {
      LLVM_DEBUG(DBGS() << "cannot parallelize around a reduction\n");
      return failure();
    }
    auto parentPar = dyn_cast<scf::ParallelOp>(pop->getParentOp());
    if (!parentPar || !isa<enzymexla::GPUWrapperOp>(parentPar->getParentOp())) {
      LLVM_DEBUG(DBGS() << "parallel is serialized in a thread\n");
      return failure();
    }
    auto loc = pop->getLoc();
    Block *outerBlock = pop->getBlock();
    Block *innerBlock = pop.getBody();

    if (getDirectlyNestedSingleParallel(outerBlock, /* allowAllocas */ true)) {
      LLVM_DEBUG(DBGS() << "no ops to parallelize\n");
      return failure();
    }

    // Two things read values of this block from outside the inner parallel's
    // body, where moving their computation inside cannot rewrite them: the
    // parallel's own bounds, and the block's terminator -- which, when the
    // parallel sits in a loop body rather than directly in the grid parallel,
    // is an scf.condition or scf.yield reading values computed beside it.
    // Only the uses within the body are replaced, so erasing what those read
    // leaves them pointing at a corpse. They, and everything they are in turn
    // computed from in this block, have to stay where they are.
    // This application owns the ops between the previous sibling parallel
    // and pop, and between pop and the next sibling parallel: everything
    // before that sibling precedes it in program order, so it is that
    // parallel's application that may move it, and likewise after.
    auto end = outerBlock->getTerminator()->getIterator();
    auto walkBegin = outerBlock->begin();
    for (auto it = pop->getIterator(); it != outerBlock->begin();) {
      --it;
      if (isa<scf::ParallelOp>(&*it)) {
        walkBegin = std::next(it);
        break;
      }
    }
    auto walkEnd = end;
    for (auto it = std::next(pop->getIterator()); it != end; ++it)
      if (isa<scf::ParallelOp>(&*it)) {
        walkEnd = it;
        break;
      }

    DenseSet<Operation *> pinned;
    {
      SmallVector<Value> todo(pop->getOperands().begin(),
                              pop->getOperands().end());
      llvm::append_range(todo, outerBlock->getTerminator()->getOperands());
      // The same goes for the values read by the next sibling parallel or
      // after it, which this application does not rewrite either. Only pure
      // values can stay; others would have to be passed on through memory.
      Operation *terminator = outerBlock->getTerminator();
      auto usedPastWalkEnd = [&](Operation &op) {
        return llvm::any_of(op.getUsers(), [&](Operation *user) {
          Operation *anc = ancestorOpInBlock(user, outerBlock);
          return anc != terminator &&
                 (anc == &*walkEnd || walkEnd->isBeforeInBlock(anc));
        });
      };
      for (auto it = walkBegin; it != walkEnd; ++it) {
        Operation &op = *it;
        if (&op == pop.getOperation() ||
            isa<memref::AllocaOp, LLVM::AllocaOp>(&op) || !usedPastWalkEnd(op))
          continue;
        if (pop->isBeforeInBlock(&op) || op.getNumRegions() != 0 ||
            !isMemoryEffectFree(&op))
          return rewriter.notifyMatchFailure(
              pop, "a value used past the next sibling parallel cannot stay");
        llvm::append_range(todo, op.getResults());
      }
      while (!todo.empty()) {
        Value cur = todo.pop_back_val();
        Operation *def = cur.getDefiningOp();
        if (!def || def->getParentRegion() != outerBlock->getParent())
          continue;
        assert(def->getNumRegions() == 0 &&
               "bounds computed by an op with regions");
        if (!pinned.insert(def).second)
          continue;
        llvm::append_range(todo, def->getOperands());
      }
      // Leaving an op in place is always sound, but reporting a change while
      // leaving everything in place is not: the greedy driver would rescan
      // for ever.
      bool anyWork = false;
      for (auto it = walkBegin; &*it != pop.getOperation(); ++it)
        if (!isa<memref::AllocaOp, LLVM::AllocaOp>(&*it) && !pinned.count(&*it))
          anyWork = true;
      for (auto it = std::next(pop->getIterator()); it != walkEnd; ++it)
        if (!isa<memref::AllocaOp, LLVM::AllocaOp>(&*it) && !pinned.count(&*it))
          anyWork = true;
      if (!anyWork)
        return rewriter.notifyMatchFailure(
            pop, "every op beside the parallel computes its bounds");
    }

    // Handle ops before the parallel, in three traversals. First, in block
    // order: the ops with write effects must run once, in a thread-zero if.
    llvm::SetVector<Operation *> needsIf;
    for (auto it = walkBegin; &*it != pop.getOperation(); ++it) {
      Operation &op = *it;
      if (pinned.count(&op))
        continue;
      if (it == end)
        llvm_unreachable("Impossible");
      if (isa<memref::AllocaOp, LLVM::AllocaOp>(&op))
        continue;
      SmallVector<MemoryEffects::EffectInstance> effects;
      collectEffects(&op, effects, /*ignoreBarriers*/ false);
      if (hasEffect<MemoryEffects::Allocate>(effects))
        llvm_unreachable("??");
      if (hasEffect<MemoryEffects::Free>(effects))
        llvm_unreachable("??");
      if (hasEffect<MemoryEffects::Write>(effects))
        needsIf.insert(&op);
    }

    // Second, in reverse order from the parallel: an op whose value feeds
    // the if runs in it too, so the guarded ops read what they read at their
    // original position.
    llvm::SetVector<Operation *> feedsIf;
    for (auto it = pop->getIterator(); it != walkBegin;) {
      --it;
      Operation &op = *it;
      if (pinned.count(&op) || isa<memref::AllocaOp, LLVM::AllocaOp>(&op) ||
          needsIf.contains(&op))
        continue;
      for (Value res : op.getResults())
        for (Operation *user : res.getUsers()) {
          Operation *anc = ancestorOpInBlock(user, outerBlock);
          if (anc && (needsIf.contains(anc) || feedsIf.contains(anc))) {
            feedsIf.insert(&op);
            break;
          }
        }
    }

    // A moved value used outside the if is recomputed after it, and so is
    // every moved value such a recomputation reads in turn.
    llvm::DenseSet<Operation *> needClone;
    for (auto it = pop->getIterator(); it != walkBegin;) {
      --it;
      Operation &op = *it;
      if (!feedsIf.contains(&op))
        continue;
      for (Operation *user : op.getUsers()) {
        Operation *anc = ancestorOpInBlock(user, outerBlock);
        if (!anc || (!needsIf.contains(anc) && !feedsIf.contains(anc)) ||
            needClone.count(anc)) {
          needClone.insert(&op);
          break;
        }
      }
    }

    // Third: recompute and forward what the parallel's body reads, then
    // move the guarded slice into the if, in original order.
    rewriter.setInsertionPointToStart(innerBlock);
    scf::IfOp ifOp = nullptr;
    if (!needsIf.empty()) {
      Value cond;
      for (unsigned i = 0; i < innerBlock->getNumArguments(); i++) {
        auto threadId = innerBlock->getArgument(i);
        auto threadCond =
            arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq,
                                  threadId, pop.getLowerBound()[i]);
        if (i == 0)
          cond = threadCond.getResult();
        else
          cond = arith::AndIOp::create(rewriter, loc, threadCond, cond)
                     .getResult();
      }
      ifOp = scf::IfOp::create(rewriter, loc, cond);
      mlir::enzymexla::BarrierOp::create(rewriter, loc,
                                         innerBlock->getArguments());
    }
    SmallVector<Operation *> toErase;
    IRMapping mapping;
    for (auto it = walkBegin; &*it != pop.getOperation(); ++it) {
      Operation &op = *it;
      if (pinned.count(&op) || isa<memref::AllocaOp, LLVM::AllocaOp>(&op))
        continue;
      if (needsIf.contains(&op)) {
        // TODO currently we assume that ops with write effects will have no
        // uses outside the if - we have to introduce shared mem otherwise
        for (Operation *user : op.getUsers()) {
          Operation *anc = ancestorOpInBlock(user, outerBlock);
          if (!anc || (!needsIf.contains(anc) && !feedsIf.contains(anc)) ||
              needClone.count(anc))
            llvm_unreachable("could not fix parallel fusion");
        }
        continue;
      }
      if (feedsIf.contains(&op)) {
        if (!needClone.count(&op))
          continue;
        Operation *newOp = rewriter.clone(op, mapping);
        for (auto [oldRes, newRes] :
             llvm::zip(op.getResults(), newOp->getResults()))
          rewriter.replaceUsesWithIf(oldRes, newRes, [&](OpOperand &use) {
            Operation *anc = ancestorOpInBlock(use.getOwner(), outerBlock);
            return !anc || (!needsIf.contains(anc) && !feedsIf.contains(anc));
          });
        continue;
      }
      Operation *newOp = rewriter.clone(op, mapping);
      rewriter.replaceOpUsesWithinBlock(&op, newOp->getResults(), innerBlock);
      toErase.push_back(&op);
    }
    if (ifOp)
      for (auto it = walkBegin; &*it != pop.getOperation();) {
        Operation &op = *it;
        ++it;
        if (needsIf.contains(&op) || feedsIf.contains(&op))
          rewriter.moveOpBefore(&op, ifOp.thenBlock()->getTerminator());
      }
    auto it = std::next(pop->getIterator());

    // Handle ops after the parallel
    bool anyAfter = false;
    for (auto probe = it; probe != walkEnd; ++probe)
      if (!pinned.count(&*probe))
        anyAfter = true;
    if (anyAfter) {
      rewriter.setInsertionPoint(innerBlock->getTerminator());
      mlir::enzymexla::BarrierOp::create(rewriter, loc,
                                         innerBlock->getArguments());
      auto zeroindex = arith::ConstantIndexOp::create(rewriter, loc, 0);
      auto cmpOp =
          arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq,
                                zeroindex, innerBlock->getArgument(0));
      Value condition = cmpOp.getResult();
      for (unsigned i = 1; i < innerBlock->getNumArguments(); i++) {
        auto cmpOp2 =
            arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq,
                                  zeroindex, innerBlock->getArgument(i));
        auto andOp = arith::AndIOp::create(rewriter, loc, condition, cmpOp2);
        condition = andOp.getResult();
      }
      auto ifOp = scf::IfOp::create(rewriter, loc, condition);
      rewriter.setInsertionPointToStart(ifOp.thenBlock());
      for (; it != walkEnd; ++it) {
        Operation &op = *it;
        if (pinned.count(&op)) {
          continue;
        } else if (isa<scf::ParallelOp>(&op)) {
          llvm_unreachable("Unhandled case");
          break;
        } else if (auto alloca = dyn_cast<memref::AllocaOp>(&op)) {
          llvm_unreachable("Unhandled case");
          break;
        } else if (auto alloca = dyn_cast<LLVM::AllocaOp>(&op)) {
          llvm_unreachable("Unhandled case");
          break;
        } else {
          rewriter.clone(op, mapping);
        }
        toErase.push_back(&op);
      }
    }

    for (Operation *op : llvm::reverse(toErase))
      rewriter.eraseOp(op);

    return success();
  }
};

bool hasNestedParallel(Operation *topLevelOp) {
  auto walkRes = topLevelOp->walk(
      [&](scf::ParallelOp) { return WalkResult::interrupt(); });
  return walkRes.wasInterrupted();
}

/// If we find an alloca at top level in the wrapper it means (currently at
/// least, as we are only lowering cuda kernels to wrapped parallels and nothing
/// else) that that alloca is shared mem allocation and the single trip grid
/// parallel was removed - this pass restores it
struct HandleWrapperRootAlloca
    : public OpRewritePattern<enzymexla::GPUWrapperOp> {
  using OpRewritePattern<enzymexla::GPUWrapperOp>::OpRewritePattern;

  const char *PATTERN = "handle wrapper root alloca";
  LogicalResult matchAndRewrite(enzymexla::GPUWrapperOp wrapper,
                                PatternRewriter &rewriter) const override {
    auto loc = wrapper->getLoc();
    auto wrapperBody = wrapper.getBody();
    if (!hasNestedParallel(wrapper)) {
      LLVM_DEBUG(DBGS() << "wrapper has no parallel\n");
      return failure();
    }
    bool allocFound = false;
    for (Operation &op : *wrapperBody) {
      if (isa<memref::AllocaOp>(&op)) {
        allocFound = true;
        break;
      }
    }
    if (!allocFound) {
      LLVM_DEBUG(DBGS() << "no alloc in \n");
      return failure();
    }

    auto terminator = wrapper.getBody()->getTerminator();
    rewriter.setInsertionPoint(wrapper);
    auto zeroindex = arith::ConstantIndexOp::create(rewriter, loc, 0);
    auto oneindex = arith::ConstantIndexOp::create(rewriter, loc, 1);
    SmallVector<Value, 1> one(1, oneindex);
    SmallVector<Value, 1> zero(1, zeroindex);
    rewriter.setInsertionPointToEnd(wrapper.getBody());
    auto gridPop = scf::ParallelOp::create(rewriter, loc, zero, one, one);
    rewriter.clone(*terminator);
    rewriter.setInsertionPointToStart(gridPop.getBody());

    SmallVector<Operation *> toErase;
    IRMapping mapping;
    for (Operation &op : *wrapper.getBody()) {
      toErase.push_back(&op);
      if (terminator == &op)
        break;
      rewriter.clone(op, mapping);
    }
    for (Operation *op : llvm::reverse(toErase))
      rewriter.eraseOp(op);

    return success();
  }
};

// TODO
// this doesnt work if we actually have two parallels like this:
//
// gpu_wrapper {
//   A()
//   parallel {
//   }
//   parallel {
//   }
// }
//

/// gpu_wrapper {
///   A()
///   parallel {
///     ...
///   }
///   ...
/// }
/// ->
/// A1()
/// gpu_wrapper {
///   A2()
/// }
/// gpu_wrapper {
///   parallel {
///     A3()
///     ...
///   }
///   ...
/// }
struct HandleWrapperRootOps : public OpRewritePattern<enzymexla::GPUWrapperOp> {
  using OpRewritePattern<enzymexla::GPUWrapperOp>::OpRewritePattern;

  const char *PATTERN = "handle-wrapper-root-ops";
  LogicalResult matchAndRewrite(enzymexla::GPUWrapperOp wrapper,
                                PatternRewriter &rewriter) const override {
    auto loc = wrapper->getLoc();
    auto wrapperBody = wrapper.getBody();
    auto it = wrapperBody->begin();
    if (isa<scf::ParallelOp>(&*it)) {
      LLVM_DEBUG(DBGS() << "first op is a parellel\n");
      return failure();
    }
    SmallVector<Operation *> toHandle;
    Operation *pop;
    Operation *firstGridOp;
    for (;; ++it) {
      if (&*it == wrapperBody->getTerminator())
        return failure();
      if (hasNestedParallel(&*it) && isa<scf::ParallelOp, scf::IfOp>(&*it)) {
        pop = &*it;
        // TODO handle ifs with elses
        if (auto ifOp = dyn_cast<scf::IfOp>(&*it))
          assert(ifOp.getElseRegion().empty());
        firstGridOp = &*pop->getRegion(0).begin()->begin();
        break;
      }
      toHandle.push_back(&*it);
    }
    if (toHandle.size() == 0) {
      LLVM_DEBUG(DBGS() << "empty wrapper\n");
      return failure();
    }
    // Where each root op goes:
    // - Hoist: above the new wrappers, and recomputed in the grid.
    // - Replicate: in the split wrapper, and recomputed in the grid.
    // - SplitOnly: in the split wrapper only.
    // - Cache: in the split wrapper, with its results passed to the grid
    //   through device memory.
    enum class Placement { Hoist, Replicate, SplitOnly, Cache };
    SmallVector<Placement> placements;
    placements.reserve(toHandle.size());
    // The root values available above the new wrappers and in the grid.
    DenseSet<Value> hoisted, inGrid;
    // Whether every root value used by `op` or by its nested ops is in
    // `available`.
    auto usesOnly = [&](Operation *op, const DenseSet<Value> &available) {
      return !op->walk([&](Operation *nested) {
                  for (Value v : nested->getOperands())
                    if (v.getParentBlock() == wrapperBody &&
                        !available.contains(v))
                      return WalkResult::interrupt();
                  return WalkResult::advance();
                }).wasInterrupted();
    };
    auto usedOnlyBeforePop = [&](Operation *op) {
      for (Operation *user : op->getUsers()) {
        while (user->getBlock() != pop->getBlock())
          user = user->getBlock()->getParentOp();
        if (!user->isBeforeInBlock(pop))
          return false;
      }
      return true;
    };
    for (Operation *op : toHandle) {
      SmallVector<MemoryEffects::EffectInstance> effects;
      collectEffects(op, effects, /*ignoreBarriers*/ false);
      bool read = hasEffect<MemoryEffects::Read>(effects);
      bool write = hasEffect<MemoryEffects::Write>(effects);
      Placement placement;
      // Special case for get_global because what if actually refers to is the
      // device-side global, so this must remain in the gpu wrapper
      if (isa<memref::GetGlobalOp>(op)) {
        placement = Placement::Replicate;
      } else if (effects.empty()) {
        if (usesOnly(op, hoisted))
          placement = Placement::Hoist;
        else if (usedOnlyBeforePop(op))
          placement = Placement::SplitOnly;
        else if (usesOnly(op, inGrid))
          placement = Placement::Replicate;
        else
          placement = Placement::Cache;
      } else if (hasEffect<MemoryEffects::Allocate>(effects)) {
        // I think this can actually happen if we lower a kernel with a barrier
        // and shared memory with gridDim = 1 TODO handle
        llvm_unreachable("what?");
      } else if (hasEffect<MemoryEffects::Free>(effects)) {
        llvm_unreachable("what?");
      } else if (write) {
        // TODO if we find that this has results that get used later in the
        // final parallel we need to introduce temporary gpu cache memory to
        // pass it on
        placement = Placement::SplitOnly;
      } else if (read) {
        // Check if we can safely put the read in the grid parallel op, i.e. the
        // ops up to and including the next parallel op may not write to where
        // we read from

        // TODO for recursive mem effects ops, try to collect all memrefs we
        // load from and do the checks on them
        bool canParallelize = false;
        if (auto loadOp = dyn_cast<memref::LoadOp>(op)) {
          canParallelize = usesOnly(op, inGrid);
          auto loadMemRef = loadOp.getMemref();
          for (Operation *next = op->getNextNode(); next != pop->getNextNode();
               next = next->getNextNode())
            if (mayWriteTo(next, loadMemRef, /*ignoreBarrier*/ false))
              canParallelize = false;
        }
        if (canParallelize) {
          placement = Placement::Replicate;
        } else if (usedOnlyBeforePop(op)) {
          // If it is not used beyond the parallel, we can just put it out in
          // the newWrapper
          placement = Placement::SplitOnly;
        } else {
          // TODO it might be better to load this from the host and pass it as
          // a parameter
          placement = Placement::Cache;
        }
      } else {
        llvm_unreachable("are there other effects?");
      }

      if (placement == Placement::Cache &&
          !llvm::all_of(op->getResultTypes(), MemRefType::isValidElementType))
        return failure();
      if (placement == Placement::Hoist)
        hoisted.insert_range(op->getResults());
      if (placement != Placement::SplitOnly)
        inGrid.insert_range(op->getResults());
      placements.push_back(placement);
    }

    rewriter.setInsertionPoint(wrapper);
    auto newWrapper =
        enzymexla::GPUWrapperOp::create(rewriter, loc, wrapper.getOperands());
    newWrapper->setDiscardableAttrs(wrapper->getDiscardableAttrDictionary());
    IRMapping hoistMapping;
    IRMapping splitMapping;
    IRMapping parallelizedMapping;
    for (auto [op, placement] : llvm::zip_equal(toHandle, placements)) {
      rewriter.setInsertionPoint(newWrapper.getBody()->getTerminator());
      Operation *split = rewriter.clone(*op, splitMapping);
      SmallVector<Value, 1> cloned;
      switch (placement) {
      case Placement::Hoist:
        rewriter.setInsertionPoint(firstGridOp);
        rewriter.clone(*op, parallelizedMapping);
        rewriter.setInsertionPoint(newWrapper);
        cloned = rewriter.clone(*op, hoistMapping)->getResults();
        break;
      case Placement::Replicate:
        rewriter.setInsertionPoint(firstGridOp);
        cloned = rewriter.clone(*op, parallelizedMapping)->getResults();
        break;
      case Placement::SplitOnly:
        // We will be trying to replace uses of this in the pop but it does
        // not matter as we confirmed there are none
        cloned = split->getResults();
        break;
      case Placement::Cache:
        for (auto [result, v] :
             llvm::zip_equal(op->getResults(), split->getResults())) {
          rewriter.setInsertionPoint(newWrapper);
          auto mt = MemRefType::get({}, v.getType());
          // TODO we never actually free this...
          auto alloc = gpu::AllocOp::create(
              rewriter, loc, mt, /* asyncToken type */ nullptr,
              /* TODO asyncDependencies */ ValueRange(),
              /* dynamicSizes */ ValueRange(),
              /* symbolOperands */ ValueRange());

          rewriter.setInsertionPoint(newWrapper.getBody()->getTerminator());
          memref::StoreOp::create(rewriter, loc, v, alloc.getMemref());

          rewriter.setInsertionPoint(firstGridOp);
          auto cacheLoad =
              memref::LoadOp::create(rewriter, loc, alloc.getMemref());
          parallelizedMapping.map(result, cacheLoad);
          cloned.push_back(cacheLoad);
        }
        break;
      }
      rewriter.replaceUsesWithIf(op->getResults(), cloned, [&](OpOperand &use) {
        Operation *owner = use.getOwner();
        while (owner->getBlock() != pop->getBlock())
          owner = owner->getParentOp();
        return pop->getPrevNode()->isBeforeInBlock(owner);
      });
    }
    for (Operation *op : llvm::reverse(toHandle)) {
      assert(op->use_empty());
      rewriter.eraseOp(op);
    }

    return success();
  }
};

/// Removes the enzymexla.noop ops that is used to prevent optimizations from
/// changing the GPU kernel structure
///
/// Currently, this is the structure we expect when we encounter a noop:
///
/// gpu_wrapper {
///   ...
///   parallel bix, biy, biz {
///     noop(bix, biy, biz)
///     ...
///     parallel tix, tiy, tiz {
///       noop(tix, tiy, tiz)
///       ...
///     }
///   }
/// }
///
/// or:
///
/// gpu_wrapper {
///   ...
///   parallel bix, biy, biz {
///     ...
///     parallel tix, tiy, tiz {
///       noop(tix, tiy, tiz)
///       ...
///     }
///   }
/// }
///
/// or in case the block and thread parallels were merged:
///
/// gpu_wrapper {
///   ...
///   parallel bix, [biy, biz,] tix, [tiy, tiz] {
///       noop(tix, tiy, tiz)
///       ...
///     }
///   }
/// }
struct RemovePolygeistNoopOp : public OpRewritePattern<enzymexla::NoopOp> {
  using OpRewritePattern<enzymexla::NoopOp>::OpRewritePattern;
  const char *PATTERN = "remove-enzymexla-noop";
  LogicalResult matchAndRewrite(enzymexla::NoopOp noop,
                                PatternRewriter &rewriter) const override {
    if (!noop->getParentOfType<enzymexla::GPUWrapperOp>()) {
      LLVM_DEBUG(DBGS() << "not in a gpu wrapper\n");
      return failure();
    }
    auto noopType =
        noop->getAttrOfType<StringAttr>("enzymexla.noop_type").getValue();
    if (!noopType.starts_with("gpu_kernel.")) {
      LLVM_DEBUG(DBGS() << "noop does not have the appropriate attribute\n");
      return failure();
    }
    // TODO rotate the parallel loop dims in the order they appear in the
    // noop op to completely restore the original structure
    auto loc = noop->getLoc();
    // If all of the operands to the block/thread noop are not block args
    // that means the parallel loop whose indices were used for the operands got
    // optimized away (trip count = 1), reinsert it
    if (llvm::all_of(noop.getOperands(),
                     [](Value v) { return !isa<BlockArgument>(v); })) {
      // TODO check that the args _are actually_ constants = 1
      Block *block = noop->getBlock();
      auto term = block->getTerminator();
      rewriter.setInsertionPointToStart(block);
      auto zeroindex = arith::ConstantIndexOp::create(rewriter, loc, 0);
      auto oneindex = arith::ConstantIndexOp::create(rewriter, loc, 1);
      SmallVector<Value, 1> one(1, oneindex);
      SmallVector<Value, 1> zero(1, zeroindex);
      auto pop = scf::ParallelOp::create(rewriter, loc, zero, one, one);

      Operation *toClone = pop->getNextNode();
      SmallVector<Operation *> toErase;
      IRMapping mapping;
      rewriter.setInsertionPointToStart(pop.getBody());
      while (toClone != term) {
        Operation *cloned = rewriter.clone(*toClone, mapping);
        toErase.push_back(toClone);
        if (toClone == noop.getOperation())
          noop = cast<enzymexla::NoopOp>(cloned);
        toClone = toClone->getNextNode();
      }
      for (Operation *op : llvm::reverse(toErase))
        rewriter.eraseOp(op);
    }

    // If the type is gpu_kernel.thread_only we need to indicate which of the
    // parallel dims were originally the block dims in case the block and thread
    // parallel ops got merged
    //
    // If the type is gpu_kernel.thread, then that means we have inserted
    // gpu_kernel.block noop as well to prevent the merge so we already have the
    // information
    if (noopType == "gpu_kernel.thread_only") {
      // Find which parallel op args originally correspond to thread indices
      assert(noop.getNumOperands() == 3 &&
             "noop must have 3 args corresponding to the thread indices");
      scf::ParallelOp pop = nullptr;
      SmallVector<int, 3> threadIndices;
      for (auto operand : noop.getOperands()) {
        if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
          if (auto _pop = dyn_cast<scf::ParallelOp>(
                  blockArg.getOwner()->getParentOp())) {
            if (!pop)
              pop = _pop;
            assert(_pop == pop && "noop operands take thread indices so they "
                                  "must belong to the same parallel op");
            threadIndices.push_back(blockArg.getArgNumber());
          } else {
            llvm_unreachable(
                "noop block arg operands must be scf parallel op args");
          }
        } else {
          auto cst = getConstantInteger(operand);
          (void)cst;
          assert(cst && *cst == 0 && "non block arg operands must be const 0");
        }
      }
      pop->setAttr("enzymexla.kernel_thread_indices",
                   rewriter.getI32VectorAttr(threadIndices));
    }

    rewriter.eraseOp(noop);
    return success();
  }
};

/// Removes the enzymexla.gpu_{block,thread} ops that are used to prevent
/// optimizations from changing the GPU kernel structure
template <typename OpType>
struct RemovePolygeistGPUWrapperOp : public OpRewritePattern<OpType> {
  using OpRewritePattern<OpType>::OpRewritePattern;
  const char *PATTERN = "remove-enzymexla-gpu-wrapper-op";
  LogicalResult matchAndRewrite(OpType wrapper,
                                PatternRewriter &rewriter) const override {
    // TODO rotate the parallel loop dims in the order they appear in the
    // wrapper op to completely restore the original structure
    auto loc = wrapper->getLoc();
    // If all of the operands to the block/thread wrapper are not block args
    // that means the parallel loop whose indices were used for the operands got
    // optimized away (trip count = 1), reinsert it
    if (llvm::all_of(wrapper.getOperands(),
                     [](Value v) { return !isa<BlockArgument>(v); }) &&
        !isa<scf::ParallelOp>(wrapper->getParentOp())) {
      // TODO check that the args _are actually_ constants = 1
      Block *block = wrapper->getBlock();
      auto term = block->getTerminator();
      rewriter.setInsertionPointToStart(block);
      auto zeroindex = arith::ConstantIndexOp::create(rewriter, loc, 0);
      auto oneindex = arith::ConstantIndexOp::create(rewriter, loc, 1);
      SmallVector<Value, 1> one(1, oneindex);
      SmallVector<Value, 1> zero(1, zeroindex);
      auto pop = scf::ParallelOp::create(rewriter, loc, zero, one, one);

      Operation *toClone = pop->getNextNode();
      SmallVector<Operation *> toErase;
      IRMapping mapping;
      rewriter.setInsertionPointToStart(pop.getBody());
      while (toClone != term) {
        Operation *cloned = rewriter.clone(*toClone, mapping);
        toErase.push_back(toClone);
        if (toClone == wrapper.getOperation())
          wrapper = cast<OpType>(cloned);
        toClone = toClone->getNextNode();
      }
      for (Operation *op : llvm::reverse(toErase))
        rewriter.eraseOp(op);
    }
    rewriter.eraseOp(wrapper.getBody()->getTerminator());
    rewriter.setInsertionPoint(wrapper);
    rewriter.inlineBlockBefore(wrapper.getBody(), wrapper);
    rewriter.eraseOp(wrapper);
    return success();
  }
};

struct InterchangeIfOp : public OpRewritePattern<enzymexla::GPUWrapperOp> {
  using OpRewritePattern<enzymexla::GPUWrapperOp>::OpRewritePattern;
  const char *PATTERN = "interchange-if-op";
  LogicalResult matchAndRewrite(enzymexla::GPUWrapperOp wrapper,
                                PatternRewriter &rewriter) const override {
    auto loc = wrapper->getLoc();
    auto wrapperBody = wrapper.getBody();
    auto ifOp = dyn_cast<scf::IfOp>(&*wrapperBody->begin());
    if (!ifOp) {
      LLVM_DEBUG(DBGS() << "first op is not an if\n");
      return failure();
    }
    if (&*std::prev(wrapperBody->end(), 2) != ifOp.getOperation()) {
      LLVM_DEBUG(DBGS() << "if is not the only op\n");
      return failure();
    }

    // TODO Currently it has to be the only remaining op in the wrapper
    // and we assume it only has a then
    assert(ifOp.getElseRegion().empty());
    rewriter.setInsertionPoint(wrapper);
    auto newIf = rewriter.cloneWithoutRegions(ifOp);
    newIf.getThenRegion().push_back(new Block());
    rewriter.setInsertionPointToStart(&*newIf.getThenRegion().begin());
    auto newWrapper = rewriter.cloneWithoutRegions(wrapper);
    scf::YieldOp::create(rewriter, loc);
    rewriter.inlineRegionBefore(ifOp.getThenRegion(), newWrapper.getRegion(),
                                newWrapper.getRegion().end());
    rewriter.eraseOp(newWrapper.getBody()->getTerminator());
    rewriter.setInsertionPointToEnd(newWrapper.getBody());
    enzymexla::PolygeistYieldOp::create(rewriter, loc);

    rewriter.eraseOp(wrapper);

    return success();
  }
};

/// gpu_wrapper {
///   parallel {
///     ...
///   }
///   A()
/// }
/// ->
/// gpu_wrapper {
///   parallel {
///     ...
///   }
/// }
/// gpu_wrapper {
///   A()
/// }
struct SplitOffParallel : public OpRewritePattern<enzymexla::GPUWrapperOp> {
  using OpRewritePattern<enzymexla::GPUWrapperOp>::OpRewritePattern;
  const char *PATTERN = "split-off-parallel";
  LogicalResult matchAndRewrite(enzymexla::GPUWrapperOp wrapper,
                                PatternRewriter &rewriter) const override {
    auto loc = wrapper->getLoc();
    auto pop = dyn_cast<scf::ParallelOp>(&(*wrapper.getBody()->begin()));
    if (!pop) {
      LLVM_DEBUG(DBGS() << "first op is not a parellel\n");
      return failure();
    }
    if (pop->getNextNode() == wrapper.getBody()->getTerminator()) {
      LLVM_DEBUG(DBGS() << "pop is the only op in the block\n");
      return failure();
    }
    // The ops after a parallel op that reduces may accumulate what it reduces
    // (see isBlockReducible); splitting them off would leave them without it.
    if (pop->getNumResults() != 0) {
      LLVM_DEBUG(DBGS() << "pop has reductions\n");
      return failure();
    }

    rewriter.setInsertionPoint(wrapper);
    auto newWrapper =
        enzymexla::GPUWrapperOp::create(rewriter, loc, wrapper.getOperands());
    newWrapper->setDiscardableAttrs(wrapper->getDiscardableAttrDictionary());
    rewriter.setInsertionPointToStart(newWrapper.getBody());
    rewriter.clone(*pop.getOperation());
    rewriter.eraseOp(pop);
    return success();
  }
};

/// gpu_wrapper {
///   parallel grid_bounds {
///     parallel block_bounds {
///       A()
///     }
///   }
/// }
/// ->
/// gpu.launch grid_bounds, block_bounds {
///   A()
/// }
struct ParallelToGPULaunch : public OpRewritePattern<enzymexla::GPUWrapperOp> {
  using OpRewritePattern<enzymexla::GPUWrapperOp>::OpRewritePattern;
  const char *PATTERN = "parallel-to-gpu-launch";
  LogicalResult matchAndRewrite(enzymexla::GPUWrapperOp wrapper,
                                PatternRewriter &rewriter) const override {
    auto loc = wrapper->getLoc();
    if (wrapper->getParentOfType<enzymexla::GPUWrapperOp>()) {
      LLVM_DEBUG(DBGS() << "[pop-to-launch] ignoring nested parallel op\n");
      return failure();
    }
    // TODO we currently assume that all parallel ops we encouter are already
    // prepared for conversion to gpu.launch, i.e. two nested parallel loops
    // with lower bounds zero and constant upper bounds for the inner parallel,
    // the memory they use is on the gpu, are there more conditions?
    scf::ParallelOp gridPop =
        getDirectlyNestedSingleParallel(wrapper.getBody());
    if (!gridPop)
      return failure();
    scf::ParallelOp blockPop = getDirectlyNestedSingleParallel(
        gridPop.getBody(), /*allowAllocas=*/true,
        /*allowIndexComputation=*/false, /*allowAccumulations=*/true);
    if (!blockPop)
      return failure();
    // The threads of a block combine the reductions of the block loop.
    SmallVector<gpu::AllReduceOperation> reductions;
    if (blockPop.getNumResults() != 0) {
      auto reduce = cast<scf::ReduceOp>(blockPop.getBody()->getTerminator());
      for (unsigned i = 0, e = blockPop.getNumResults(); i < e; ++i) {
        std::optional<arith::AtomicRMWKind> kind = getReductionKind(reduce, i);
        std::optional<gpu::AllReduceOperation> op =
            kind ? getAllReduceOperation(*kind) : std::nullopt;
        if (!op) {
          LLVM_DEBUG(DBGS() << "reduction has no gpu.all_reduce\n");
          return failure();
        }
        reductions.push_back(*op);
      }
    }

    // Only mutate once the match is certain: an op created before a bail
    // marks the IR changed on every scan, so a wrapper this pattern cannot
    // convert -- such as one whose bounds have to stay beside the parallel,
    // below -- keeps the greedy driver from ever converging, and it reports
    // failure with no diagnostic when it gives up.
    rewriter.setInsertionPoint(wrapper);
    auto oneindex = arith::ConstantIndexOp::create(rewriter, loc, 1);

    rewriter.setInsertionPoint(wrapper);
    auto errOp = enzymexla::GPUErrorOp::create(rewriter, loc);

    for (auto atname : {"passthrough", "target_features", "target_cpu"})
      if (auto attr = wrapper->getAttr(atname)) {
        errOp->setAttr(atname, attr);
      }
    // The launch bounds riding the passthrough promise a specific block
    // shape: record the original block size so their consumer can tell a
    // reproduced shape from a re-blocked one.
    {
      int64_t orig = 1;
      bool known = true;
      for (unsigned i = 3; i < 6 && known; i++) {
        if (auto c = getConstantInteger(wrapper.getOperand(i)))
          orig *= *c;
        else
          known = false;
      }
      if (known)
        errOp->setAttr("reactant.launch_block_size",
                       rewriter.getI64IntegerAttr(orig));
    }
    rewriter.setInsertionPointToStart(errOp.getBody());
    rewriter.eraseOp(wrapper.getBody()->getTerminator());
    rewriter.inlineBlockBefore(wrapper.getBody(),
                               errOp.getBody()->getTerminator());
    rewriter.replaceOp(wrapper, errOp->getResults());

    // TODO make sure we start at zero or else convert the parallel ops to start
    // at 0
    Value gridBounds[3];
    auto popGridBounds = getUpperBounds(gridPop);
    for (unsigned int i = 0; i < 3; i++) {
      if (i < popGridBounds.size())
        gridBounds[i] = popGridBounds[i];
      else
        gridBounds[i] = oneindex;
    }
    Value blockBounds[3];
    auto popBlockBounds = getUpperBounds(blockPop);
    for (unsigned int i = 0; i < 3; i++) {
      if (i < popBlockBounds.size())
        blockBounds[i] = popBlockBounds[i];
      else
        blockBounds[i] = oneindex;
    }

    // TODO handle stream and dependencies - we would have to convert an
    // async{parallel {parallel {}}} to a gpu.launch
    // TODO handle dyn shmem
    rewriter.setInsertionPoint(gridPop);

    // Launch only if the grid size > 0 because launching with 0 blocks is an
    // error in cuda (we do not need the same for blocks because this only
    // happens when we coarsen the blocks with an epilogue loop)
    auto one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    auto cond0 = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::sge,
                                       gridBounds[0], one);
    auto cond1 = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::sge,
                                       gridBounds[1], one);
    auto cond2 = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::sge,
                                       gridBounds[2], one);
    auto cond = arith::AndIOp::create(rewriter, loc, cond0, cond1);
    cond = arith::AndIOp::create(rewriter, loc, cond, cond2);
    auto ifOp = scf::IfOp::create(rewriter, loc, cond, /*hasElse*/ false);

    rewriter.setInsertionPointToStart(&*ifOp.getThenRegion().begin());
    auto launchOp = gpu::LaunchOp::create(
        rewriter, loc, gridBounds[0], gridBounds[1], gridBounds[2],
        blockBounds[0], blockBounds[1], blockBounds[2],
        /*dynamic shmem size*/ nullptr,
        /*token type*/ nullptr,
        /*dependencies*/ SmallVector<Value, 1>());
    // gpu-kernel-outlining names the kernel after the parent function unless
    // the launch names it, so name it when that is not a valid PTX identifier,
    // e.g. after Julia's `##kernel#123`.
    if (auto parent = launchOp->getParentOfType<SymbolOpInterface>()) {
      std::string kernelName = (parent.getName() + "_kernel").str();
      std::string legalName = getLegalPTXIdentifier(kernelName);
      if (legalName != kernelName)
        launchOp.setFunctionAttr(
            FlatSymbolRefAttr::get(rewriter.getContext(), legalName));
    }

    auto getDim = [](unsigned index) {
      // TODO what should the order be
      if (index == 0)
        return gpu::Dimension::x;
      if (index == 1)
        return gpu::Dimension::y;
      if (index == 2)
        return gpu::Dimension::z;
      llvm_unreachable("Invalid index");
      return gpu::Dimension::z;
    };

    auto launchBlock = &launchOp.getRegion().front();
    rewriter.setInsertionPointToStart(launchBlock);
    SmallVector<Value, 3> argReplacements;
    for (auto en : llvm::enumerate(blockPop.getBody()->getArguments())) {
      gpu::Dimension dim = getDim(en.index());
      auto blockIdx = gpu::ThreadIdOp::create(
          rewriter, loc, mlir::IndexType::get(rewriter.getContext()), dim);
      argReplacements.push_back(blockIdx);
    }
    rewriter.mergeBlocks(blockPop.getBody(), launchBlock, argReplacements);
    rewriter.setInsertionPointToStart(launchBlock);
    for (auto it = gridPop.begin(); !isa<scf::ParallelOp>(&*it); it++) {
      if (auto alloca = dyn_cast<memref::AllocaOp>(&*it)) {
        auto mt = alloca.getType();
        auto type = MemRefType::get(mt.getShape(), mt.getElementType(), {},
                                    /* memspace */ 5);
        auto newAlloca =
            memref::AllocaOp::create(rewriter, alloca.getLoc(), type);
        if (auto align = alloca.getAlignment())
          newAlloca.setAlignment(*align);
        // memref.cast cannot change the memory space; that is what
        // memref.memory_space_cast is for, and with C-style memrefs it
        // lowers to an addrspacecast.
        auto cast = memref::MemorySpaceCastOp::create(
            rewriter, alloca.getLoc(), alloca.getType(), newAlloca);
        it->replaceAllUsesWith(cast.getOperation());
      } else {
        assert(0);
      }
    }
    rewriter.setInsertionPointToStart(launchBlock);

    for (auto en : llvm::enumerate(gridPop.getBody()->getArguments())) {
      gpu::Dimension dim = getDim(en.index());
      auto gridIdx = gpu::BlockIdOp::create(
          rewriter, loc, mlir::IndexType::get(rewriter.getContext()), dim);
      en.value().replaceAllUsesWith(gridIdx);
      argReplacements.push_back(gridIdx);
    }

    rewriter.setInsertionPointToEnd(launchBlock);
    auto terminator = gpu::TerminatorOp::create(rewriter, loc);

    // The block loop's reduction is one across the threads of the block, and
    // what the grid loop does after it, each block does once.
    if (!reductions.empty()) {
      auto reduce = cast<scf::ReduceOp>(terminator->getPrevNode());
      rewriter.setInsertionPoint(reduce);
      for (auto [result, value, op] : llvm::zip_equal(
               blockPop.getResults(), reduce.getOperands(), reductions)) {
        // gpu.all_reduce does not take index values.
        bool isIndex = value.getType().isIndex();
        Value operand = value;
        if (isIndex) {
          bool isUnsigned = op == gpu::AllReduceOperation::MAXUI ||
                            op == gpu::AllReduceOperation::MINUI;
          Type i64 = rewriter.getI64Type();
          operand =
              isUnsigned
                  ? arith::IndexCastUIOp::create(rewriter, loc, i64, value)
                        .getResult()
                  : arith::IndexCastOp::create(rewriter, loc, i64, value)
                        .getResult();
        }
        Value reduced = gpu::AllReduceOp::create(
            rewriter, loc, operand.getType(), operand,
            gpu::AllReduceOperationAttr::get(getContext(), op),
            rewriter.getUnitAttr());
        if (isIndex)
          reduced = arith::IndexCastOp::create(
              rewriter, loc, rewriter.getIndexType(), reduced);
        rewriter.replaceAllUsesWith(result, reduced);
      }

      rewriter.setInsertionPoint(terminator);
      Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
      Value isLeader;
      for (gpu::Dimension dim :
           {gpu::Dimension::x, gpu::Dimension::y, gpu::Dimension::z}) {
        Value tid = gpu::ThreadIdOp::create(rewriter, loc,
                                            rewriter.getIndexType(), dim);
        Value isZero = arith::CmpIOp::create(
            rewriter, loc, arith::CmpIPredicate::eq, tid, zero);
        isLeader = isLeader
                       ? arith::AndIOp::create(rewriter, loc, isLeader, isZero)
                             .getResult()
                       : isZero;
      }
      auto ifOp = scf::IfOp::create(rewriter, loc, isLeader,
                                    /*withElseRegion=*/false);
      for (Operation &op : llvm::make_early_inc_range(llvm::make_range(
               std::next(blockPop->getIterator()),
               gridPop.getBody()->getTerminator()->getIterator())))
        rewriter.moveOpBefore(&op, ifOp.thenBlock()->getTerminator());
    }

    rewriter.eraseOp(gridPop);

    Operation *yieldOp = nullptr;
    for (auto &op : *launchBlock) {
      if (auto y = dyn_cast<scf::ReduceOp>(&op)) {
        assert(!yieldOp && "Multiple yields in the final block? why?");
        yieldOp = y;
      }
    }
    rewriter.eraseOp(yieldOp);

    launchBlock->walk([&](mlir::enzymexla::BarrierOp op) {
      rewriter.setInsertionPoint(op);
      rewriter.replaceOpWithNewOp<gpu::BarrierOp>(op);
    });

    return success();

    // enzymexla::BarrierOp barrier = nullptr;
    // std::vector<BlockArgument> barrierArgs;
    // gridPop->walk([&](enzymexla::BarrierOp b) {
    //   // TODO maybe do some barrier checks here, but for now we just assume
    //   // verything is fine and is generated from gpu code
    //   auto args = b->getOpOperands();
    //   if (barrier) {
    //     // assert(args == barrierArgs);
    //   }
    //   barrier = b;
    //   // barrierArgs = args;
    // });
    // return success();
  }
};

struct AsyncGPULaunch : public OpRewritePattern<async::ExecuteOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(async::ExecuteOp async,
                                PatternRewriter &rewriter) const override {
    for (auto res : async.getResults()) {
      if (!res.use_empty()) {
        return failure();
      }
    }
    for (auto dep : async.getDependencies()) {
      if (!dep.getDefiningOp<enzymexla::StreamToTokenOp>()) {
        return failure();
      }
    }
    SmallVector<gpu::LaunchFuncOp> launches;
    SmallVector<gpu::LaunchOp> launches2;
    if (async
            ->walk<WalkOrder::PreOrder>([&](Operation *op) {
              if (auto launch = dyn_cast<gpu::LaunchFuncOp>(op)) {
                launches.push_back(launch);
                return WalkResult::skip();
              }
              if (auto launch = dyn_cast<gpu::LaunchOp>(op)) {
                launches2.push_back(launch);
                return WalkResult::skip();
              }
              if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()) {
                return WalkResult::advance();
              }
              if (isa<enzymexla::AlternativesOp>(op)) {
                return WalkResult::advance();
              }
              if (isPure(op))
                return WalkResult::advance();
              return WalkResult::interrupt();
            })
            .wasInterrupted())
      return failure();

    SmallVector<Value> streams;
    for (auto dep : async.getDependencies())
      streams.push_back(
          dep.getDefiningOp<enzymexla::StreamToTokenOp>().getOperand());

    // Both launch ops carry the stream on their asyncObject operand: a
    // dependency operand without a result token no longer verifies, and
    // neither launch built here returns one. The operand is a single value,
    // so more than one stream cannot be said.
    if ((!launches.empty() || !launches2.empty()) &&
        (streams.size() != 1 ||
         llvm::any_of(launches,
                      [](gpu::LaunchFuncOp launch) {
                        return launch.getAsyncObject() != nullptr;
                      }) ||
         llvm::any_of(launches2, [](gpu::LaunchOp launch) {
           return launch.getAsyncObject() != nullptr;
         })))
      return failure();

    for (auto launch : launches)
      rewriter.modifyOpInPlace(
          launch, [&]() { launch.getAsyncObjectMutable().assign(streams[0]); });

    for (auto launch : launches2)
      rewriter.modifyOpInPlace(
          launch, [&]() { launch.getAsyncObjectMutable().assign(streams[0]); });

    rewriter.eraseOp(async.getBody()->getTerminator());
    rewriter.inlineBlockBefore(async.getBody(), async);
    rewriter.eraseOp(async);

    return success();
  }
};

uint64_t getSharedMemUsage(scf::ParallelOp pop) {
  uint64_t shmem = 0;
  ModuleOp moduleOp = pop->getParentOfType<ModuleOp>();
  DataLayout DLI(moduleOp);
  for (auto &op : *pop.getBody()) {
    if (auto alloca = dyn_cast<memref::AllocaOp>(&op)) {
      auto mt = alloca.getType();
      auto elTy = mt.getElementType();
      auto elSize = DLI.getTypeSize(elTy);
      auto size = elSize * mt.getNumElements();
      shmem += size;
    }
  }
  return shmem;
}

struct InnerParallelSerialization : public OpRewritePattern<scf::ParallelOp> {
  using OpRewritePattern<scf::ParallelOp>::OpRewritePattern;
  const char *PATTERN = "inner-parallel-serialization";

  LogicalResult matchAndRewrite(scf::ParallelOp parallelOp,
                                PatternRewriter &rewriter) const {
    if (!parallelOp->getParentOfType<enzymexla::GPUWrapperOp>()) {
      return failure();
    }
    size_t parallelCount = 0;
    auto par = parallelOp;
    while ((par = par->getParentOfType<scf::ParallelOp>())) {
      parallelCount++;
    }
    // is presently one of the three outer parallel loops; a parallel
    // carrying reductions can be one of those only if the threads of a block
    // can combine them; otherwise it is an inner loop wherever it sits,
    // including directly under the single parallel left when grid and
    // block were fused
    if (parallelCount < 2 &&
        !(parallelCount == 1 && parallelOp.getNumResults()))
      return failure();
    auto outer = dyn_cast<scf::ParallelOp>(parallelOp->getParentOp());
    if (parallelCount == 1 && outer &&
        isa<enzymexla::GPUWrapperOp>(outer->getParentOp()) &&
        getBlockReducedLoop(PATTERN, outer))
      return failure();

    serializeParallel(rewriter, parallelOp);

    return success();
  }
};

// TODO parallel wrapper LICM
/// Returns true if a parallel op of `wrapper` reduces: the block loop the
/// wrapper's parallel op was split into, by then.
static bool hasBlockReduction(enzymexla::GPUWrapperOp wrapper) {
  return wrapper
      ->walk([](scf::ParallelOp pop) {
        return pop.getNumResults() != 0 ? WalkResult::interrupt()
                                        : WalkResult::advance();
      })
      .wasInterrupted();
}

struct ConvertParallelToGPU1Pass
    : public enzyme::impl::ConvertParallelToGPU1Base<
          ConvertParallelToGPU1Pass> {
  using ConvertParallelToGPU1Base::ConvertParallelToGPU1Base;
  void runOnOperation() override {
    auto m = getOperation();
    {
      RewritePatternSet patterns(&getContext());
      patterns.insert<InnerParallelSerialization>(&getContext());
      GreedyRewriteConfig config;
      config.enableFolding();
      // Aggressive region simplification (the greedy default) merges
      // identical blocks by adding their differing values as block arguments
      // and appending them to every predecessor's successor operands --
      // including llvm.invoke's, which cannot carry index- or memref-typed
      // successor operands. These functions still hold raised llvm CFGs;
      // keep block merging off.
      config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
      if (failed(applyPatternsGreedily(m, std::move(patterns), config))) {
        signalPassFailure();
        return;
      }
    }
    // TODO we need to transform all parallels in gpu_wrappers to have lower
    // bounds of 0 and steps of 1 as we kind of assume that in many patterns (or
    // have the patterns check)
    auto removeNoops = [&]() {
      RewritePatternSet patterns(&getContext());
      // clang-format off
      patterns.insert<
        RemovePolygeistGPUWrapperOp<enzymexla::GPUThreadOp>,
        RemovePolygeistGPUWrapperOp<enzymexla::GPUBlockOp>,
        RemovePolygeistNoopOp
        >(&getContext());
      // clang-format on
      GreedyRewriteConfig config;
      config.enableFolding();
      // Aggressive region simplification (the greedy default) merges
      // identical blocks by adding their differing values as block arguments
      // and appending them to every predecessor's successor operands --
      // including llvm.invoke's, which cannot carry index- or memref-typed
      // successor operands. These functions still hold raised llvm CFGs;
      // keep block merging off.
      config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
      if (failed(applyPatternsGreedily(m, std::move(patterns), config))) {
        signalPassFailure();
        return;
      }
    };
    auto populateNormalizationPatterns = [&](RewritePatternSet &patterns) {
      // clang-format off
      patterns.insert<
        //BarrierElim</*TopLevelOnly*/ false>,
        InterchangeIfOp,
        SplitOffParallel,
        HandleWrapperRootAlloca,
        HandleWrapperRootOps,
        CreateParallelOps,
        ParallelizeBlockOps
        >(&getContext());
      patterns.insert<SplitParallelOp>(&getContext(), emitAlternatives,
                                       blockSize);
      // clang-format on
    };
    auto runNormalization = [&]() {
      removeNoops();
      RewritePatternSet patterns(&getContext());
      populateNormalizationPatterns(patterns);
      GreedyRewriteConfig config;
      config.enableFolding();
      // Aggressive region simplification (the greedy default) merges
      // identical blocks by adding their differing values as block arguments
      // and appending them to every predecessor's successor operands --
      // including llvm.invoke's, which cannot carry index- or memref-typed
      // successor operands. These functions still hold raised llvm CFGs;
      // keep block merging off.
      config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
      if (failed(applyPatternsGreedily(m, std::move(patterns), config))) {
        signalPassFailure();
        return;
      }
    };
    runNormalization();

    // Thread/Block coarsening
    {
      auto runLICM = [&]() {
        m->walk([&](LoopLikeOpInterface loopLike) {
          auto op = (Operation *)loopLike;
          if (auto par = dyn_cast<scf::ParallelOp>(op)) {
            // Only LICM outermost parallel loops in GPU regions which would be
            // the ones affected by thread/block coarsening
            if (op->getParentOfType<enzymexla::GPUWrapperOp>() &&
                !op->getParentOfType<scf::ParallelOp>()) {
              moveParallelLoopInvariantCode(par);
            }
          }
        });
      };

      auto getBlockUnrollFactors = [&](uint64_t unrollFactor,
                                       unsigned gridDims) {
        std::vector<uint64_t> divisors;
        for (unsigned i = 2; unrollFactor != 1; ++i) {
          while (unrollFactor % i == 0) {
            divisors.push_back(i);
            unrollFactor /= i;
          }
        }
        SmallVector<uint64_t, 3> unrollFactors;
        for (unsigned i = 0; i < gridDims; i++)
          unrollFactors.push_back(1);
        for (unsigned i = 0; i < divisors.size(); i++)
          unrollFactors[i % gridDims] *= divisors[i];
        std::sort(unrollFactors.begin(), unrollFactors.end(),
                  [](auto a, auto b) { return a > b; });
        for (unsigned i = 0; i < gridDims; i++)
          llvm::errs() << unrollFactors[i] << " ";
        llvm::errs() << "\n";
        return unrollFactors;
      };
      auto getThreadUnrollFactors = [&](unsigned unrollFactor,
                                        unsigned blockDims) {
        unsigned powsOf2 = std::log2(unrollFactor);
        unsigned initial = std::pow(2, powsOf2 / blockDims);
        unsigned currentFactor = 1;
        SmallVector<uint64_t, 3> unrollFactors;
        for (unsigned i = 0; i < blockDims; i++) {
          unrollFactors.push_back(initial);
          currentFactor *= initial;
        }
        for (unsigned i = blockDims - 1; currentFactor < unrollFactor; i--) {
          currentFactor *= 2;
          unrollFactors[i] *= 2;
        }
        return unrollFactors;
      };
      SmallVector<uint64_t, 3> noCoarsening = {1, 1, 1};
      auto convertToFactors = [&](char *str_, unsigned dims, auto fun) {
        if (!str_)
          return noCoarsening;
        StringRef str(str_);
        uint64_t x, y, z;
        str.consumeInteger(10, x);
        if (str.size() == 0)
          return fun(x, dims);
        str.consume_front(",");
        str.consumeInteger(10, y);
        str.consume_front(",");
        str.consumeInteger(10, z);
        return SmallVector<uint64_t, 3>({x, y, z});
      };
      auto isValid = [&](SmallVectorImpl<uint64_t> &c) {
        return llvm::all_of(c, [&](auto x) { return x >= 1; });
      };

      // These can either be one number `total_factor` or three factors for the
      // three dimensions `x_factor,y_factor,z_factor`
      char *coarsenThreads = getenv("POLYGEIST_GPU_KERNEL_COARSEN_THREADS");
      char *coarsenBlocks = getenv("POLYGEIST_GPU_KERNEL_COARSEN_BLOCKS");

      if (coarsenThreads || coarsenBlocks) {
        std::vector<enzymexla::GPUWrapperOp> toHandle;
        m->walk([&](enzymexla::GPUWrapperOp wrapper) {
          // TODO: Coarsen a block loop that reduces.
          if (!hasBlockReduction(wrapper))
            toHandle.push_back(wrapper);
        });
        for (enzymexla::GPUWrapperOp wrapper : toHandle) {
          const char *PATTERN = "coarsen-threads";
          scf::ParallelOp gridPop =
              getDirectlyNestedSingleParallel(wrapper.getBody());
          assert(gridPop);
          scf::ParallelOp blockPop = getDirectlyNestedSingleParallel(
              gridPop.getBody(), /* allowAllocas */ true);
          assert(blockPop);

          auto ubs = gridPop.getUpperBound();
          int gridDims = ubs.size();
          assert(gridDims >= 1 && gridDims <= 3);

          SmallVector<uint64_t, 3> blockUnrollFactors =
              convertToFactors(coarsenBlocks, gridDims, getBlockUnrollFactors);

          if (blockUnrollFactors != noCoarsening &&
              isValid(blockUnrollFactors)) {
            if (enzymexla::scfParallelUnrollByFactors(
                    gridPop, ArrayRef<uint64_t>(blockUnrollFactors),
                    /* generateEpilogueLoop */ true,
                    /* coalescingFriendlyIndexing */ false, nullptr)
                    .failed())
              wrapper->emitRemark("Failed to coarsen blocks");
          }
          blockPop = getDirectlyNestedSingleParallel(
              gridPop.getBody(), /*allowAllocas*/ true,
              /*allowIndexComputation*/ true);
          ubs = blockPop.getUpperBound();
          int blockDims = ubs.size();
          assert(blockDims >= 1 && blockDims <= 3);

          SmallVector<uint64_t, 3> threadUnrollFactors = convertToFactors(
              coarsenThreads, blockDims, getThreadUnrollFactors);

          if (threadUnrollFactors != noCoarsening &&
              isValid(threadUnrollFactors)) {
            // TODO We kind of assume that the upper bounds will be divisible by
            // the factors and in that case this will succeed if the upper
            // bounds are dynamic - we need to insert runtime checks and
            // fallback to a non-coarsened kernel, or have an 'if' statement in
            // the unrolled parallel that will do the "epilogue" part
            if (enzymexla::scfParallelUnrollByFactors(
                    blockPop, ArrayRef<uint64_t>(threadUnrollFactors),
                    /* generateEpilogueLoop */ false,
                    GPUKernelEnableCoalescingFriendlyUnroll, nullptr)
                    .failed())
              wrapper->emitRemark("Failed to coarsen threads");
          }
        }
        runLICM();
      } else if (GPUKernelEmitCoarsenedAlternatives) {
        // If the user did not specify coarsening factors, generate
        // pre-determined set of alternative coarsened kernels

        std::vector<enzymexla::GPUWrapperOp> toHandle;
        m->walk([&](enzymexla::GPUWrapperOp wrapper) {
          // TODO: Coarsen a block loop that reduces.
          if (!hasBlockReduction(wrapper))
            toHandle.push_back(wrapper);
        });
        for (enzymexla::GPUWrapperOp wrapper : toHandle) {
          // clang-format off
          const std::vector<std::vector<std::vector<uint64_t>>> UNROLL_FACTORS =
              {{},
               {
                 {32},
                 {16},
                 {8},
                 {4},
                 {2},
                 {1}
               },
               {
                 {4, 8},
                 {4, 4},
                 {2, 4},
                 {2, 2},
                 {1, 2},
                 {1, 1}
               },
               {
                 {2, 4, 4},
                 {2, 2, 4},
                 {2, 2, 2},
                 {1, 2, 2},
                 {1, 1, 2},
                 {1, 1, 1}
               },
              };
          // clang-format on

          const char *PATTERN = "coarsen-threads";
          scf::ParallelOp gridPop =
              getDirectlyNestedSingleParallel(wrapper.getBody());
          assert(gridPop);
          scf::ParallelOp blockPop = getDirectlyNestedSingleParallel(
              gridPop.getBody(), /* allowAllocas */ true);
          assert(blockPop);

          auto ubs = blockPop.getUpperBound();
          int blockDims = ubs.size();
          assert(blockDims >= 1 && blockDims <= 3);
          auto gubs = gridPop.getUpperBound();
          int gridDims = gubs.size();
          assert(gridDims >= 1 && gridDims <= 3);

          unsigned originalThreadNum = 1;
          for (auto ub : ubs) {
            if (auto cio = ub.getDefiningOp<arith::ConstantIndexOp>()) {
              originalThreadNum *= cio.value();
            } else {
              originalThreadNum = 0;
              break;
            }
          }
          unsigned firstUnrollFactorId = 0;
          if (originalThreadNum > 0)
            while (firstUnrollFactorId < UNROLL_FACTORS[1].size() - 1 &&
                   originalThreadNum /
                           UNROLL_FACTORS[1][firstUnrollFactorId][0] <
                       32)
              firstUnrollFactorId++;

          // If we have already varied the block size in SplitParallelOp, avoid
          // doing that here too.
          bool altBlockSize = false;
          if (auto aop = wrapper->getParentOfType<enzymexla::AlternativesOp>())
            if (aop->getAttrOfType<StringAttr>("alternatives.type")
                    .getValue() == "gpu_kernel")
              altBlockSize = true;

          auto loc = wrapper->getLoc();

          auto getMaxSharedMem = [](StringRef arch) -> unsigned {
            if (arch.consume_front("sm_")) {
              return 48 * 1024;
              // TODO we can use more than 48KB (below) but it is only
              // available as dynamic shared mem
              int sm;
              arch.getAsInteger(10, sm);
              if (50 <= sm && sm <= 62)
                return 48 * 1024;
              else if (70 <= sm && sm <= 72)
                return 96 * 1024;
              else if (75 == sm)
                return 64 * 1024;
              else if (80 == sm)
                return 163 * 1024;
              else if (86 == sm || 89 == sm)
                return 99 * 1024;
              else if (90 == sm)
                return 227 * 1024;
            } else if (arch.consume_front("gfx")) {
              // TODO find the proper value for this
              return 48 * 1024;
            }
            return 48 * 1024;
          };

          OpBuilder builder(wrapper);

          auto emitBlockRemCheck = [&](unsigned iThread) {
            auto zero = arith::ConstantIndexOp::create(builder, loc, 0);
            auto unrollFactors = UNROLL_FACTORS[blockDims][iThread];
            Value cond = nullptr;
            for (unsigned i = 0; i < unrollFactors.size(); i++) {
              auto unrollFactor = unrollFactors[i];
              auto unrollFactorCst =
                  arith::ConstantIndexOp::create(builder, loc, unrollFactor);
              auto rem =
                  arith::RemUIOp::create(builder, loc, ubs[i], unrollFactorCst);
              auto cmp = arith::CmpIOp::create(
                  builder, loc, arith::CmpIPredicate::eq, rem, zero);
              if (cond)
                cond = arith::AndIOp::create(builder, loc, cond, cmp);
              else
                cond = cmp;
            }

            auto ifOp = scf::IfOp::create(builder, loc, cond, /*hasElse*/ true);
            auto elseBuilder = ifOp.getElseBodyBuilder();
            GpuRuntimeCallBuilders callBuilder(
                ifOp.getContext(), /*pointerBitwidth, doesnt matter*/ 64);
            callBuilder.abortCallBuilder(loc, elseBuilder, {});
          };

          // Coarsen blocks with all factors, and coarsen threads only by
          // factors which do not bring the number of threads under 32
          unsigned numAlternatives =
              UNROLL_FACTORS[gridDims].size() *
              (UNROLL_FACTORS[blockDims].size() - firstUnrollFactorId);
          auto alternativesOp =
              enzymexla::AlternativesOp::create(builder, loc, numAlternatives);
          alternativesOp->setAttr("alternatives.type",
                                  builder.getStringAttr("gpu_kernel"));
          std::vector<Attribute> descs;
          unsigned curRegion = 0;

          auto emitAlternative = [&](unsigned iBlock, unsigned iThread) {
            // Do not coarsen with factor of over 32
            if (UNROLL_FACTORS[1][iThread][0] * UNROLL_FACTORS[1][iBlock][0] >
                32)
              return failure();
            auto block = &*alternativesOp->getRegion(curRegion).begin();
            builder.setInsertionPointToStart(block);
            emitBlockRemCheck(iThread);
            auto newWrapper = cast<enzymexla::GPUWrapperOp>(
                builder.clone(*wrapper.getOperation()));
            scf::ParallelOp gridPop =
                getDirectlyNestedSingleParallel(newWrapper.getBody());
            assert(gridPop);
            bool succeeded = true;
            auto unrollFactors = UNROLL_FACTORS[gridDims][iBlock];
            if (enzymexla::scfParallelUnrollByFactors(
                    gridPop, ArrayRef<uint64_t>(unrollFactors),
                    /* generateEpilogueLoop */ true,
                    /* coalescingFriendlyIndexing */ false, nullptr)
                    .failed()) {
              wrapper->emitRemark("Failed to coarsen blocks");
              succeeded = false;
            }
            scf::ParallelOp blockPop = getDirectlyNestedSingleParallel(
                gridPop.getBody(), /*allowAllocas*/ true,
                /*allowIndexComputation*/ true);
            assert(blockPop);
            unrollFactors = UNROLL_FACTORS[blockDims][iThread];
            if (enzymexla::scfParallelUnrollByFactors(
                    blockPop, ArrayRef<uint64_t>(unrollFactors),
                    /* generateEpilogueLoop */ false,
                    GPUKernelEnableCoalescingFriendlyUnroll, nullptr)
                    .failed()) {
              wrapper->emitRemark("Failed to coarsen threads");
              llvm::errs() << "Failed to coarsen threads\n";
              succeeded = false;
            }

            if (getSharedMemUsage(gridPop) > getMaxSharedMem(arch))
              succeeded = false;

            if (succeeded) {
              curRegion++;
              descs.push_back(builder.getStringAttr(
                  std::string("block_factor=") +
                  std::to_string(UNROLL_FACTORS[1][iBlock][0]) + "," +
                  std::string("thread_factor=") +
                  std::to_string(UNROLL_FACTORS[1][iThread][0]) + ","));
              return success();
            } else {
              // Clear block
              auto newBlock = new Block();
              block->getParent()->push_front(newBlock);
              OpBuilder::atBlockBegin(newBlock).clone(*block->getTerminator());
              block->erase();
              return failure();
            }
          };

          if (altBlockSize) {
            bool failed = false;
            unsigned unrollFactorOne = UNROLL_FACTORS[blockDims].size() - 1;
            if (GPUKernelEnableBlockCoarsening) {
              for (unsigned iBlock = 0;
                   iBlock < UNROLL_FACTORS[gridDims].size(); iBlock++) {
                if ((failed =
                         emitAlternative(iBlock, unrollFactorOne).failed()))
                  break;
              }
            } else {
              failed = true;
            }
            if (failed) {
              curRegion = 0;
              for (unsigned iThread = firstUnrollFactorId;
                   iThread < UNROLL_FACTORS[blockDims].size(); iThread++) {
                auto succeeded =
                    emitAlternative(unrollFactorOne, iThread).succeeded();
                (void)succeeded;
                assert(succeeded);
              }
            }
          } else {
            for (unsigned iThread = firstUnrollFactorId;
                 iThread < UNROLL_FACTORS[blockDims].size(); iThread++) {
              for (unsigned iBlock = GPUKernelEnableBlockCoarsening
                                         ? 0
                                         : UNROLL_FACTORS[gridDims].size() - 1;
                   iBlock < UNROLL_FACTORS[gridDims].size(); iBlock++) {
                (void)emitAlternative(iBlock, iThread);
              }
            }
          }

          wrapper->erase();

          alternativesOp->setAttr("alternatives.descs",
                                  builder.getArrayAttr(descs));

          shrinkAlternativesOp(alternativesOp, curRegion, builder);
        }
        // Make sure LICM doesnt change the structure
        m->walk([&](scf::ParallelOp pop) {
          if (!pop->getParentOfType<enzymexla::GPUWrapperOp>())
            return;
          auto loc = pop->getLoc();
          OpBuilder builder = OpBuilder::atBlockBegin(pop.getBody());
          auto noop = enzymexla::NoopOp::create(builder, loc,
                                                pop.getBody()->getArguments());
          if (pop->getParentOfType<scf::ParallelOp>()) {
            noop->setAttr(
                "enzymexla.noop_type",
                StringAttr::get(noop->getContext(), "gpu_kernel.thread"));
          } else {
            noop->setAttr(
                "enzymexla.noop_type",
                StringAttr::get(noop->getContext(), "gpu_kernel.block"));
          }
        });
        runLICM();
      }
    }

    runNormalization();

    {
      RewritePatternSet patterns(&getContext());
      // clang-format off
      patterns.insert<
        ParallelToGPULaunch
        >(&getContext());
      // clang-format on
      GreedyRewriteConfig config;
      config.enableFolding();
      // Aggressive region simplification (the greedy default) merges
      // identical blocks by adding their differing values as block arguments
      // and appending them to every predecessor's successor operands --
      // including llvm.invoke's, which cannot carry index- or memref-typed
      // successor operands. These functions still hold raised llvm CFGs;
      // keep block merging off.
      config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
      if (failed(applyPatternsGreedily(m, std::move(patterns), config))) {
        signalPassFailure();
        return;
      }
    }
    {
      RewritePatternSet patterns(&getContext());
      // clang-format off
      patterns.insert<
	AsyncGPULaunch
        >(&getContext());
      // clang-format on
      GreedyRewriteConfig config;
      config.enableFolding();
      // Aggressive region simplification (the greedy default) merges
      // identical blocks by adding their differing values as block arguments
      // and appending them to every predecessor's successor operands --
      // including llvm.invoke's, which cannot carry index- or memref-typed
      // successor operands. These functions still hold raised llvm CFGs;
      // keep block merging off.
      config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
      if (failed(applyPatternsGreedily(m, std::move(patterns), config))) {
        signalPassFailure();
        return;
      }
    }

    // Sink constants in the body
    m->walk([](gpu::LaunchOp launchOp) {
      Region &launchOpBody = launchOp.getBody();
      SetVector<Value> sinkCandidates;
      getUsedValuesDefinedAbove(launchOpBody, sinkCandidates);
      SetVector<Operation *> toBeSunk;
      for (Value operand : sinkCandidates) {
        Operation *operandOp = operand.getDefiningOp();
        if (operandOp && operandOp->hasTrait<OpTrait::ConstantLike>() &&
            operandOp->getNumOperands() == 0)
          toBeSunk.insert(operandOp);
      }

      if (toBeSunk.empty())
        return;

      OpBuilder builder(launchOpBody);
      builder.setInsertionPointToStart(&launchOpBody.front());
      for (Operation *op : toBeSunk) {
        Operation *clonedOp = builder.clone(*op);
        // Only replace uses within the launch op.
        for (auto pair : llvm::zip(op->getResults(), clonedOp->getResults()))
          replaceAllUsesInRegionWith(std::get<0>(pair), std::get<1>(pair),
                                     launchOp.getBody());
      }
    });

    m->walk([](scf::ParallelOp pop) {
      if (pop->getParentOfType<gpu::GPUModuleOp>()) {
        POLYGEIST_REMARK(
            pop->emitRemark("Could not use parallel loop for parallelism in "
                            "GPU kernel - serializing instead"));
        // TODO the gpu.funcs we created and serialize any stray
        // parallels that may remain (optimally we would want to use them for
        // the gpu.launch op but there may be cases where we cannot?)
      }
    });
  }
};

/// Returns the value that \p v is a view or offset of, looking through the ops
/// that derive one pointer or memref from another.
static Value getUnderlyingPointer(Value v) {
  while (Operation *op = v.getDefiningOp()) {
    if (auto view = dyn_cast<ViewLikeOpInterface>(op))
      v = view.getViewSource();
    else if (auto gep = dyn_cast<LLVM::GEPOp>(op))
      v = gep.getBase();
    else if (auto cast = dyn_cast<LLVM::AddrSpaceCastOp>(op))
      v = cast.getArg();
    else if (auto p2m = dyn_cast<enzymexla::Pointer2MemrefOp>(op))
      v = p2m.getSource();
    else if (auto m2p = dyn_cast<enzymexla::Memref2PointerOp>(op))
      v = m2p.getSource();
    else
      break;
  }
  return v;
}

/// Returns true if \p v cannot be based on the host function argument \p arg:
/// it is not a pointer, or it is a view of another argument, an allocation or
/// a global.
static bool isNotBasedOn(Value v, BlockArgument arg) {
  if (!isa<LLVM::LLVMPointerType, MemRefType>(v.getType()))
    return true;
  Value root = getUnderlyingPointer(v);
  if (auto rootArg = dyn_cast<BlockArgument>(root))
    return rootArg != arg && rootArg.getOwner() == arg.getOwner();
  Operation *def = root.getDefiningOp();
  if (isa<LLVM::AddressOfOp, memref::GetGlobalOp>(def))
    return true;
  auto memEffects = dyn_cast<MemoryEffectOpInterface>(def);
  return memEffects &&
         memEffects.getEffectOnValue<MemoryEffects::Allocate>(root).has_value();
}

/// Returns the LLVM argument attributes of the host function argument that
/// \p launch passes as kernel operand \p idx, keeping only those that still
/// hold for the kernel argument.
static NamedAttrList getHostArgAttrs(gpu::LaunchFuncOp launch, unsigned idx) {
  NamedAttrList attrs;
  auto arg = dyn_cast<BlockArgument>(launch.getKernelOperand(idx));
  if (!arg)
    return attrs;
  auto func = dyn_cast<FunctionOpInterface>(arg.getOwner()->getParentOp());
  if (!func || arg.getOwner() != &func.getFunctionBody().front() ||
      !func->isProperAncestor(launch))
    return attrs;
  DictionaryAttr argAttrs = func.getArgAttrDict(arg.getArgNumber());
  if (!argAttrs)
    return attrs;

  // These describe the value or the accesses through it within the host
  // function, so they hold for the kernel, which runs within it. Attributes
  // describing the calling convention, such as byval, do not.
  static constexpr StringLiteral kValueAttrs[] = {
      "llvm.align",     "llvm.dereferenceable", "llvm.dereferenceable_or_null",
      "llvm.nocapture", "llvm.nofree",          "llvm.nonnull",
      "llvm.noundef",   "llvm.readnone",        "llvm.readonly",
      "llvm.writeonly"};
  for (StringRef name : kValueAttrs)
    if (Attribute attr = argAttrs.get(name))
      attrs.set(name, attr);

  // noalias only holds if the kernel does not also get another pointer based
  // on the argument.
  StringRef noAlias = LLVM::LLVMDialect::getNoAliasAttrName();
  if (Attribute attr = argAttrs.get(noAlias)) {
    bool othersDisjoint = true;
    for (auto [i, operand] : llvm::enumerate(launch.getKernelOperands()))
      if (i != idx && !isNotBasedOn(operand, arg))
        othersDisjoint = false;
    if (othersDisjoint)
      attrs.set(noAlias, attr);
  }
  return attrs;
}

/// Outlining a kernel into a gpu.func drops the LLVM attributes of the host
/// function arguments it uses. Copy those that hold for every launch back onto
/// the kernel arguments.
static void propagateHostArgAttrs(Operation *root,
                                  SymbolTableCollection &symbolTable) {
  llvm::MapVector<gpu::GPUFuncOp, SmallVector<gpu::LaunchFuncOp>> launches;
  root->walk([&](gpu::LaunchFuncOp launch) {
    if (auto func = dyn_cast_or_null<gpu::GPUFuncOp>(
            symbolTable.lookupNearestSymbolFrom(launch, launch.getKernel())))
      launches[func].push_back(launch);
  });

  for (auto &[func, funcLaunches] : launches) {
    for (unsigned idx = 0, e = func.getNumArguments(); idx < e; ++idx) {
      if (funcLaunches.front().getKernelOperand(idx).getType() !=
          func.getArgumentTypes()[idx])
        continue;
      NamedAttrList attrs = getHostArgAttrs(funcLaunches.front(), idx);
      for (gpu::LaunchFuncOp launch : ArrayRef(funcLaunches).drop_front()) {
        NamedAttrList other = getHostArgAttrs(launch, idx);
        for (NamedAttribute attr : llvm::to_vector(attrs))
          if (other.get(attr.getName()) != attr.getValue())
            attrs.erase(attr.getName());
      }
      for (NamedAttribute attr : attrs)
        if (!func.getArgAttr(idx, attr.getName()))
          func.setArgAttr(idx, attr.getName(), attr.getValue());
    }
  }
}

/// Pack CUDA block-scope static arrays into one dynamic shared region when
/// their aligned size exceeds 48 KiB and launches have no dynamic request.
static void moveLargeSharedArraysToDynamic(Operation *root, StringRef backend) {
  if (backend != "cuda")
    return;
  constexpr int64_t staticSharedLimit = 48 * 1024;
  auto module = dyn_cast<ModuleOp>(root);
  if (!module)
    module = root->getParentOfType<ModuleOp>();
  if (!module)
    return;
  MLIRContext *ctx = root->getContext();
  // TODO: Use DataLayout::closest per allocation to honor gpu.module layouts.
  DataLayout layout(module);
  SmallVector<gpu::GPUFuncOp> kernels;
  root->walk([&](gpu::GPUFuncOp f) {
    if (f.isKernel())
      kernels.push_back(f);
  });
  SmallVector<gpu::LaunchFuncOp> launches;
  root->walk([&](gpu::LaunchFuncOp l) { launches.push_back(l); });

  for (gpu::GPUFuncOp kernel : kernels) {
    SmallVector<memref::AllocaOp> arrays;
    kernel.walk([&](memref::AllocaOp a) {
      if (a.getType().getMemorySpaceAsInt() == 5 &&
          a.getType().hasStaticShape())
        arrays.push_back(a);
    });
    if (arrays.empty())
      continue;
    SmallVector<int64_t> offsets;
    int64_t bytes = 0;
    int64_t regionAlignment = 16;
    for (memref::AllocaOp a : arrays) {
      Type element = a.getType().getElementType();
      int64_t alignment =
          std::max<int64_t>({16, (int64_t)a.getAlignment().value_or(0),
                             (int64_t)layout.getTypeABIAlignment(element)});
      regionAlignment = std::max(regionAlignment, alignment);
      bytes = llvm::alignTo(bytes, alignment);
      offsets.push_back(bytes);
      bytes += a.getType().getNumElements() * layout.getTypeSize(element);
    }
    if (bytes <= staticSharedLimit)
      continue;

    auto gpuModule = kernel->getParentOfType<gpu::GPUModuleOp>();
    SmallVector<gpu::LaunchFuncOp> kernelLaunches;
    for (gpu::LaunchFuncOp launch : launches)
      if (launch.getKernelModuleName().getValue() == gpuModule.getName() &&
          launch.getKernelName().getValue() == kernel.getName())
        kernelLaunches.push_back(launch);

    if (llvm::any_of(kernelLaunches, [](gpu::LaunchFuncOp launch) {
          return launch.getDynamicSharedMemorySize();
        })) {
      kernel.emitWarning("kernel is launched with dynamic shared memory of "
                         "its own; its ")
          << bytes << " bytes of block-scope arrays stay static, over the "
          << staticSharedLimit << "-byte limit";
      continue;
    }

    OpBuilder b(ctx);
    Type i32 = b.getI32Type();
    auto hostPtr = LLVM::LLVMPointerType::get(ctx);
    FailureOr<LLVM::LLVMFuncOp> setAttribute = LLVM::lookupOrCreateFn(
        b, module, "cudaFuncSetAttribute", {hostPtr, i32, i32}, i32);
    if (failed(setAttribute))
      continue;

    b.setInsertionPointToStart(gpuModule.getBody());
    auto region = LLVM::GlobalOp::create(
        b, kernel.getLoc(), LLVM::LLVMArrayType::get(b.getI8Type(), 0),
        /*isConstant=*/false, LLVM::Linkage::External,
        (kernel.getName() + "_dynamic_shared_memory").str(), Attribute(),
        regionAlignment, /*addrSpace=*/3);
    auto sharedPtr = LLVM::LLVMPointerType::get(ctx, 3);
    for (auto [a, offset] : llvm::zip(arrays, offsets)) {
      b.setInsertionPoint(a);
      Value base = LLVM::AddressOfOp::create(b, a.getLoc(), region);
      Value ptr =
          LLVM::GEPOp::create(b, a.getLoc(), sharedPtr, b.getI8Type(), base,
                              ArrayRef<LLVM::GEPArg>{(int32_t)offset});
      auto type = MemRefType::get(a.getType().getShape(),
                                  a.getType().getElementType(), {},
                                  /* memspace */ 3);
      Value view =
          enzymexla::Pointer2MemrefOp::create(b, a.getLoc(), type, ptr);
      a.getResult().replaceAllUsesWith(view);
      a.erase();
    }

    for (gpu::LaunchFuncOp launch : kernelLaunches) {
      Location loc = launch.getLoc();
      b.setInsertionPoint(launch);
      Value size = arith::ConstantIntOp::create(b, loc, bytes, 32);
      launch.getDynamicSharedMemorySizeMutable().assign(size);
      // Opt in to the larger limit on the current device at launch time.
      Value address = enzymexla::GPUKernelAddressOp::create(b, loc, hostPtr,
                                                            launch.getKernel());

      // cudaFuncAttributeMaxDynamicSharedMemorySize.
      Value attribute = arith::ConstantIntOp::create(b, loc, 8, 32);
      LLVM::CallOp::create(b, loc, *setAttribute,
                           ValueRange{address, attribute, size});
    }
  }
}

struct ConvertParallelToGPU2Pass
    : public enzyme::impl::ConvertParallelToGPU2Base<
          ConvertParallelToGPU2Pass> {
  using ConvertParallelToGPU2Base::ConvertParallelToGPU2Base;
  void runOnOperation() override {

    /*
std::vector<enzymexla::GetDeviceGlobalOp> gdgops;
getOperation()->walk(
 [&](enzymexla::GetDeviceGlobalOp gdgo) { gdgops.push_back(gdgo); });
for (auto gdgo : gdgops) {
auto builder = OpBuilder(gdgo);
auto ggo = memref::GetGlobalOp::create(builder,
   gdgo->getLoc(), gdgo.getType(), gdgo.getNameAttr());
gdgo->replaceAllUsesWith(ggo);
gdgo->erase();
}
*/

    {
      // Lower the reductions across the threads of a block. They keep their
      // partial results in workgroup memory, which they declare as attributions
      // of the kernel; the lowering to LLVM takes shared memory as a global,
      // so make each one an alloca SharedMemrefAllocaToGlobal turns into one.
      RewritePatternSet patterns(&getContext());
      populateGpuAllReducePatterns(patterns);
      GreedyRewriteConfig config;
      config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
      if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                       config))) {
        signalPassFailure();
        return;
      }
      getOperation()->walk([&](gpu::GPUFuncOp func) {
        unsigned numAttributions = func.getNumWorkgroupAttributions();
        if (numAttributions == 0)
          return;
        assert(func.getNumPrivateAttributions() == 0 &&
               "expected no private attributions");
        Block &entry = func.getBody().front();
        OpBuilder builder(&entry, entry.begin());
        for (BlockArgument arg : func.getWorkgroupAttributionBBArgs()) {
          auto type = cast<MemRefType>(arg.getType());
          auto alloca = memref::AllocaOp::create(
              builder, arg.getLoc(),
              MemRefType::get(type.getShape(), type.getElementType(), {},
                              /* memspace */ 5));
          arg.replaceAllUsesWith(alloca);
        }
        entry.eraseArguments(func.getFirstWorkgroupAttributionIndex(),
                             numAttributions);
        func->removeAttr(func.getWorkgroupAttributionsAttrName());
        func->removeAttr(func.getWorkgroupAttribAttrsAttrName());
      });
    }

    moveLargeSharedArraysToDynamic(getOperation(), backend);

    RewritePatternSet patterns(&getContext());
    if (emitGPUKernelLaunchBounds)
      patterns.insert<AddLaunchBounds>(&getContext());
    patterns
        .insert<SharedLLVMAllocaToGlobal, SharedMemrefAllocaToGlobal,
                RemoveFunction<func::FuncOp>, RemoveFunction<LLVM::LLVMFuncOp>>(
            &getContext());
    GreedyRewriteConfig config;
    config.enableFolding();
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
      return;
    }
    SymbolTableCollection symbolTable;
    symbolTable.getSymbolTable(getOperation());
    propagateHostArgAttrs(getOperation(), symbolTable);
    getOperation()->walk([&](GPUErrorOp err) {
      std::string sm;
      // The host symbol whose address the program passes around; outlined
      // kernels reach here without one, and registration binds it.
      StringRef hostSymbol;
      if (auto attr =
              dyn_cast_or_null<ArrayAttr>(err->getAttr("passthrough"))) {
        for (auto a : attr) {
          if (auto ar = dyn_cast<ArrayAttr>(a)) {
            if (ar.size() != 2)
              continue;
            auto s0 = dyn_cast<StringAttr>(ar[0]);
            auto s1 = dyn_cast<StringAttr>(ar[1]);
            if (!s0 || !s1)
              continue;
            if (s0.getValue() == "target-cpu")
              sm = s1.getValue();
            if (s0.getValue() == "polygeist.host_symbol")
              hostSymbol = s1.getValue();
            if (backend == "rocm") {
              if (sm.find("sm_") != std::string::npos) {
                llvm::errs() << "Error: Found NVIDIA architecture while "
                                "targeting ROCm.\n";
                std::abort();
              }
            }
          }
        }
      }
      std::string feat;
      if (auto attr = dyn_cast_or_null<LLVM::TargetFeaturesAttr>(
              err->getAttr("target_features"))) {
        feat = attr.getFeaturesString();
      }

      if (sm.empty())
        if (auto arch =
                dyn_cast_or_null<StringAttr>(err->getAttr("target_cpu")))
          sm = arch.getValue().str();

      err->walk([&](gpu::LaunchFuncOp launch) {
        auto gfunc = dyn_cast_or_null<gpu::GPUFuncOp>(
            symbolTable.lookupNearestSymbolFrom(launch, launch.getKernel()));
        if (!gfunc)
          return;
        if (!hostSymbol.empty() && !gfunc->hasAttr("polygeist.host_symbol"))
          gfunc->setAttr("polygeist.host_symbol",
                         StringAttr::get(gfunc->getContext(), hostSymbol));
        auto gmod = cast<gpu::GPUModuleOp>(gfunc->getParentOp());
        if (!gmod.getTargetsAttr()) {
          Attribute target;
          bool hasFastMath = false;
          if (auto attr =
                  gfunc->getAttrOfType<BoolAttr>("no_signed_zeros_fp_math"))
            hasFastMath = attr.getValue();

          if (backend == "rocm") {
            auto chip = "gfx900";
            auto features = "+wavefront64";
            target = ROCDL::ROCDLTargetAttr::get(
                gmod.getContext(),
                /*optLevel=*/3, /*triple=*/"amdgcn-amd-amdhsa", chip, features,
                /*abiVersion=*/"600");
          } else if (!sm.empty()) {
            // Without a chip from the kernel, leave the target to a later
            // nvvm-attach-target: that pass appends to the existing targets,
            // so a guessed chip here would be serialized and loaded alongside
            // the one it asks for.
            auto chip = sm;
            auto features = feat;
            if (features.size() == 0)
              features = "+ptx73";

            auto ctx = gmod.getContext();
            DictionaryAttr flags;
            if (hasFastMath) {
              auto fastAttr = BoolAttr::get(ctx, true);
              flags = DictionaryAttr::get(ctx, {{"fast", fastAttr}});
            } else {
              flags = DictionaryAttr::get(ctx, {});
            }
            target = NVVM::NVVMTargetAttr::get(
                gmod.getContext(), /*optLevel*/ 3,
                /*triple*/ "nvptx64-nvidia-cuda", chip, features, flags);
          }
          if (target)
            gmod.setTargetsAttr(ArrayAttr::get(gmod.getContext(), target));

          MLIRContext *ctx = gmod.getContext();
          DataLayoutSpecInterface dataLayout = DataLayoutSpecAttr::get(
              ctx,
              {DataLayoutEntryAttr::get(
                  IndexType::get(ctx),
                  IntegerAttr::get(IntegerType::get(ctx, 64), indexBitwidth))});
          // gpuModule->setAttr(
          //     LLVM::LLVMDialect::getDataLayoutAttrName(),
          //     deviceModule->getAttr(LLVM::LLVMDialect::getDataLayoutAttrName()));
          gmod->setAttr(DLTIDialect::kDataLayoutAttrName, dataLayout);
        }
      });
    });
  }
};

struct MergeGPUModulesPass
    : public enzyme::impl::MergeGPUModulesPassBase<MergeGPUModulesPass> {
  using MergeGPUModulesPassBase::MergeGPUModulesPassBase;
  void runOnOperation() override {
    auto m = getOperation();
    Region &moduleRegion = m->getRegion(0);
    OpBuilder mBuilder(moduleRegion);
    std::string newModuleName = "__enzymexla_gpu_module";
    auto newGpuModule =
        gpu::GPUModuleOp::create(mBuilder, m->getLoc(), newModuleName);
    OpBuilder gpumBuilder(newGpuModule->getRegion(0));
    std::vector<gpu::GPUModuleOp> toErase;
    m->walk([&](gpu::GPUModuleOp gpum) {
      if (gpum == newGpuModule)
        return;
      toErase.push_back(gpum);
      for (auto &op : *gpum.getBody()) {
        auto cloneIf = [&](auto op) {
          if (op) {
            if (!SymbolTable::lookupSymbolIn(newGpuModule, op.getName())) {
              gpumBuilder.clone(*op.getOperation());
            }
            return true;
          }
          return false;
        };

        if (auto f = dyn_cast<gpu::GPUFuncOp>(&op)) {
          auto newF = cast<gpu::GPUFuncOp>(gpumBuilder.clone(op));
          if (SymbolTable::lookupSymbolIn(newGpuModule, f.getName())) {
            auto newKernelName =
                std::string(f.getName()) +
                std::to_string(reinterpret_cast<intptr_t>(f.getOperation()));
            newF.setName(newKernelName);
          }
          auto symbolUses = SymbolTable::getSymbolUses(f.getOperation(), m);
          assert(symbolUses);
          for (auto symbolUse : *symbolUses) {
            if (auto launchOp =
                    dyn_cast<gpu::LaunchFuncOp>(symbolUse.getUser())) {
              auto kernelSymbol =
                  SymbolRefAttr::get(newGpuModule.getNameAttr(),
                                     {SymbolRefAttr::get(newF.getNameAttr())});
              launchOp->setAttr(
                  gpu::LaunchFuncOp::getKernelAttrName(launchOp->getName()),
                  kernelSymbol);
            } else {
              f.emitError("Unexpected user of gpu func op");
              assert(0);
            }
          }
        } else if (!(cloneIf(dyn_cast<memref::GlobalOp>(&op)) ||
                     cloneIf(dyn_cast<LLVM::GlobalOp>(&op)) ||
                     cloneIf(dyn_cast<func::FuncOp>(&op)) ||
                     cloneIf(dyn_cast<LLVM::LLVMFuncOp>(&op)))) {
          op.emitError("Unexpected global type in gpu module");
          llvm::errs() << op << "\n";
          assert(0);
        }
      }
    });

    if (toErase.size() == 0)
      newGpuModule->erase();

    for (auto gpum : toErase)
      gpum->erase();
  }
};

} // namespace
