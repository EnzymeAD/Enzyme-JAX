//===- PrintPass.cpp - Print the MLIR module                     ------------ //
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass to print the MLIR module
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "stablehlo/dialect/StablehloOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/PointerLikeTypeTraits.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#define DEBUG_TYPE "lower-kernel"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_LOWERKERNELPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzyme;
using namespace mlir::gpu;
using namespace enzyme;
using namespace mlir::enzymexla;
using namespace enzymexla;

using namespace stablehlo;

/// Returns `origSymRef` with its leaf symbol name replaced by `newName`.
static SymbolRefAttr replaceLeafSymbolName(SymbolRefAttr origSymRef,
                                           StringAttr newName) {
  FlatSymbolRefAttr newNameRef = FlatSymbolRefAttr::get(newName);
  ArrayRef<FlatSymbolRefAttr> nestedRefsAttr = origSymRef.getNestedReferences();
  if (nestedRefsAttr.empty())
    return newNameRef;

  SmallVector<FlatSymbolRefAttr> nestedRefs(nestedRefsAttr.drop_back());
  nestedRefs.push_back(newNameRef);
  return SymbolRefAttr::get(origSymRef.getRootReference(), nestedRefs);
}

/// Returns the `SymbolTable` of `symbolOp`'s immediate parent, or emits a
/// diagnostic and returns `failure()` if `symbolOp` does not reside directly in
/// a `SymbolTable` operation.
static FailureOr<SymbolTable *>
getParentSymbolTable(SymbolTableCollection &symbolTables, Operation *symbolOp) {
  Operation *parentOp = symbolOp->getParentOp();
  Operation *parentSymTableOp =
      parentOp ? SymbolTable::getNearestSymbolTable(parentOp) : nullptr;
  if (!parentSymTableOp || parentOp != parentSymTableOp)
    return symbolOp->emitOpError(
        "expected kernel function to reside directly in a symbol table");
  return &symbolTables.getSymbolTable(parentSymTableOp);
}

/// Creates an empty `func.func` wrapper before `kernelOp` with a name of the
/// form `<kernel><suffix><id>` unique in `parentSymTable`, copies discardable
/// attributes from `kernelOp`, applies `visibility`, and registers the symbol
/// in `parentSymTable`.
static func::FuncOp createUniqueWrapperFunc(
    RewriterBase &rewriter, SymbolTable &parentSymTable, size_t &nextId,
    Location loc, FunctionOpInterface kernelOp, StringRef suffix,
    FunctionType wrapperType, SymbolTable::Visibility visibility) {
  SmallString<64> candidateName;
  do {
    candidateName.clear();
    (kernelOp.getName() + suffix + Twine(nextId++)).toVector(candidateName);
  } while (parentSymTable.lookup(candidateName));

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(kernelOp);
  auto wrapperFunc =
      func::FuncOp::create(rewriter, loc, candidateName, wrapperType);
  wrapperFunc->setDiscardableAttrs(kernelOp->getDiscardableAttrDictionary());
  wrapperFunc.setVisibility(visibility);
  parentSymTable.insert(wrapperFunc);
  return wrapperFunc;
}

/// Replaces `kernelCall` with an `enzymexla.jit_call` targeting `wrapperName`
/// within the same symbol-table path, forwarding discardable attributes.
static void replaceKernelCallWithJITCall(RewriterBase &rewriter,
                                         KernelCallOp kernelCall,
                                         StringAttr wrapperName) {
  rewriter.setInsertionPoint(kernelCall);
  auto replacement = enzymexla::JITCallOp::create(
      rewriter, kernelCall.getLoc(), kernelCall.getResultTypes(),
      replaceLeafSymbolName(kernelCall.getFn(), wrapperName),
      kernelCall.getInputs(), kernelCall.getBackendConfigAttr(),
      kernelCall.getOperandLayoutsAttr(), kernelCall.getArgAttrsAttr(),
      kernelCall.getResAttrsAttr(), kernelCall.getOutputOperandAliasesAttr(),
      kernelCall.getXlaSideEffectFreeAttr());
  replacement->setDiscardableAttrs(kernelCall->getDiscardableAttrDictionary());
  rewriter.replaceOp(kernelCall, replacement);
}

namespace {

/// Cache key identifying a lowered kernel host wrapper function.
/// Two `kernel_call` operations can share a wrapper iff they invoke the same
/// callee with identical launch configuration (grid/block dims, plus shmem and
/// cluster dims on GPU) and compatible call-site input types (on CPU).
struct KernelWrapperKey {
  /// Target kernel function operation being lowered.
  Operation *callee;
  /// Constant launch dimensions ordered as {gridX, gridY, gridZ, blockX,
  /// blockY, blockZ}.
  std::array<size_t, 6> launchDims;
  /// Dynamic shared memory size in bytes (0 on CPU, which ignores shmem).
  size_t shmem;
  /// Constant cluster dimensions ordered as {clusterX, clusterY, clusterZ}.
  std::array<size_t, 3> clusterDims;
  /// Call-site input operand types encoded as a zero-result `FunctionType`
  /// (populated on CPU so `llvm-to-memref-access` preserves static memref
  /// types; null on GPU where wrappers forward raw pointers to
  /// `gpu.launch_func`).
  FunctionType inputTypes;
};

/// `DenseMapInfo` traits for `KernelWrapperKey`.
/// Constructs pointer sentinels via `PointerLikeTypeTraits` alignment bits so
/// the key works with both sentinel-free `DenseMap` and revisions that query
/// `getEmptyKey`/`getTombstoneKey`.
struct KernelWrapperKeyInfo {
  /// Returns an aligned non-dereferenceable sentinel pointer for empty slots.
  static Operation *getEmptySentinel() {
    uintptr_t sentinelBits = static_cast<uintptr_t>(-1);
    sentinelBits <<=
        llvm::PointerLikeTypeTraits<Operation *>::NumLowBitsAvailable;
    return reinterpret_cast<Operation *>(sentinelBits);
  }

  /// Returns an aligned non-dereferenceable sentinel pointer for tombstones.
  static Operation *getTombstoneSentinel() {
    uintptr_t sentinelBits = static_cast<uintptr_t>(-2);
    sentinelBits <<=
        llvm::PointerLikeTypeTraits<Operation *>::NumLowBitsAvailable;
    return reinterpret_cast<Operation *>(sentinelBits);
  }

  /// Returns the `DenseMap` empty sentinel key.
  static KernelWrapperKey getEmptyKey() {
    return {getEmptySentinel(), {}, 0, {}, FunctionType()};
  }

  /// Returns the `DenseMap` tombstone sentinel key.
  static KernelWrapperKey getTombstoneKey() {
    return {getTombstoneSentinel(), {}, 0, {}, FunctionType()};
  }

  /// Computes a hash code combining callee pointer, launch dims, shmem,
  /// cluster dims, and input types.
  static unsigned getHashValue(const KernelWrapperKey &key) {
    return static_cast<unsigned>(llvm::hash_combine(
        key.callee, key.launchDims[0], key.launchDims[1], key.launchDims[2],
        key.launchDims[3], key.launchDims[4], key.launchDims[5], key.shmem,
        key.clusterDims[0], key.clusterDims[1], key.clusterDims[2],
        static_cast<Type>(key.inputTypes)));
  }

  /// Returns true if `lhs` and `rhs` identify the same wrapper specialization.
  static bool isEqual(const KernelWrapperKey &lhs,
                      const KernelWrapperKey &rhs) {
    return lhs.callee == rhs.callee && lhs.launchDims == rhs.launchDims &&
           lhs.shmem == rhs.shmem && lhs.clusterDims == rhs.clusterDims &&
           lhs.inputTypes == rhs.inputTypes;
  }
};

/// Maps each unique kernel wrapper specialization to its emitted host wrapper
/// function.
using KernelWrapperCache =
    llvm::DenseMap<KernelWrapperKey, func::FuncOp, KernelWrapperKeyInfo>;

} // namespace

/// Looks up `key` in `wrapperCache`, widening a cached `private` wrapper's
/// visibility to `nested` when `isNestedRef` is set. Returns a null
/// `func::FuncOp` on cache miss.
static func::FuncOp lookupCachedWrapper(RewriterBase &rewriter,
                                        KernelWrapperCache &wrapperCache,
                                        const KernelWrapperKey &key,
                                        bool isNestedRef) {
  func::FuncOp wrapperFunc = wrapperCache.lookup(key);
  if (wrapperFunc && isNestedRef && wrapperFunc.isPrivate()) {
    // Widen visibility when a wrapper created for a local call is also
    // referenced through a nested symbol path from an outer scope.
    rewriter.modifyOpInPlace(wrapperFunc, [&]() {
      wrapperFunc.setVisibility(SymbolTable::Visibility::Nested);
    });
  }
  return wrapperFunc;
}

/// Lowers `kcall` to a `jit_call` invoking a cached GPU launch wrapper for
/// `(op, launchDims, shmem, clusterDims)` in `parentSymTable`, creating the
/// wrapper on cache miss. Returns `failure()` after emitting a diagnostic if
/// lowering is unsupported.
static LogicalResult
CompileGPUKernel(RewriterBase &rewriter, SymbolTableCollection &symbolTable,
                 SymbolTable &parentSymTable, KernelWrapperCache &wrapperCache,
                 size_t &nextCallId, mlir::Location loc, FunctionOpInterface op,
                 const std::array<size_t, 6> &launchDims, size_t shmem,
                 const std::array<size_t, 3> &clusterDims,
                 enzymexla::KernelCallOp kcall) {
  bool isNestedRef = !kcall.getFn().getNestedReferences().empty();
  // GPU host wrappers forward raw pointers to `gpu.launch_func` and are not
  // raised by `llvm-to-memref-access`, so call-site input types need not be
  // part of the cache key.
  KernelWrapperKey key{op.getOperation(), launchDims, shmem, clusterDims,
                       /*inputTypes=*/FunctionType()};
  func::FuncOp func =
      lookupCachedWrapper(rewriter, wrapperCache, key, isNestedRef);
  if (func) {
    replaceKernelCallWithJITCall(rewriter, kcall, func.getSymNameAttr());
    return success();
  }

  OpBuilder builder(op);

  FunctionType gpuTy0 = dyn_cast<FunctionType>(op.getFunctionType());
  if (!gpuTy0) {
    if (auto lty = dyn_cast<LLVM::LLVMFunctionType>(op.getFunctionType())) {
      gpuTy0 = builder.getFunctionType(lty.getParams(), {});
    } else {
      return op.emitOpError("expected FunctionType or LLVMFunctionType");
    }
  }
  SmallVector<Type, 1> newParams;
  for (Type p : gpuTy0.getInputs()) {
    if (auto AT = dyn_cast<LLVM::LLVMArrayType>(p)) {
      p = AT.getElementType();
    }
    newParams.push_back(p);
  }
  FunctionType gpuTy = builder.getFunctionType(newParams, {});

  std::string legalName = enzyme::getLegalPTXIdentifier(op.getName());
  std::string gpumodname = "gpumod_" + legalName;

  gpu::GPUModuleOp gpumod = nullptr;
  gpu::GPUFuncOp gpufunc = nullptr;

  for (auto &gop : *op.getOperation()->getBlock()) {
    auto gmod = dyn_cast<gpu::GPUModuleOp>(gop);
    if (!gmod)
      continue;
    if (gmod.getName() == gpumodname) {
      gpumod = gmod;
      break;
    }
  }

  DenseI32ArrayAttr blockDimsAttr;
  if (launchDims[3] > 0 && launchDims[4] > 0 && launchDims[5] > 0 &&
      launchDims[3] <= std::numeric_limits<int32_t>::max() &&
      launchDims[4] <= std::numeric_limits<int32_t>::max() &&
      launchDims[5] <= std::numeric_limits<int32_t>::max()) {
    blockDimsAttr =
        builder.getDenseI32ArrayAttr({static_cast<int32_t>(launchDims[3]),
                                      static_cast<int32_t>(launchDims[4]),
                                      static_cast<int32_t>(launchDims[5])});
  }

  if (gpumod) {
    for (auto &gop : *(gpumod.getBody())) {
      auto gfunc = dyn_cast<gpu::GPUFuncOp>(gop);
      if (!gfunc)
        continue;
      if (gfunc.getName() == legalName) {
        gpufunc = gfunc;
        break;
      }
    }
    assert(gpufunc);
    if (auto existing = gpufunc.getKnownBlockSizeAttr();
        existing && existing != blockDimsAttr)
      gpufunc.removeKnownBlockSizeAttr();
  } else {
    gpumod = gpu::GPUModuleOp::create(builder, loc, gpumodname);
    builder.setInsertionPointToStart(&gpumod.getBodyRegion().front());

    gpufunc = gpu::GPUFuncOp::create(builder, loc, legalName, gpuTy);
    if (blockDimsAttr)
      gpufunc.setKnownBlockSizeAttr(blockDimsAttr);
    {
      auto entry = &gpufunc.getBody().front();
      builder.setInsertionPointToEnd(entry);
      IRMapping map;
      for (auto &&[oldarg, newarg] :
           zip(op.getArguments(), gpufunc.getArguments())) {
        Value newval = newarg;

        if (auto AT = dyn_cast<LLVM::LLVMArrayType>(oldarg.getType())) {
          auto ud =
              LLVM::UndefOp::create(builder, newarg.getLoc(), oldarg.getType());
          int64_t c0[1] = {0};
          newval = LLVM::InsertValueOp::create(
              builder, newarg.getLoc(), oldarg.getType(), ud, newval, c0);
        }

        map.map(oldarg, newval);
      }

      op.getFunctionBody().cloneInto(&gpufunc.getBody(), map);
      gpufunc.setKernelAttr(builder.getUnitAttr());

      auto second = entry->getNextNode();
      entry->getOperations().splice(entry->getOperations().end(),
                                    second->getOperations());

      second->erase();

      gpufunc->walk([](LLVM::ReturnOp op) {
        OpBuilder rewriter(op);
        gpu::ReturnOp::create(rewriter, op.getLoc());
        op.erase();
      });

      gpufunc->walk([](LLVM::UnreachableOp op) {
        OpBuilder rewriter(op);
        gpu::ReturnOp::create(rewriter, op.getLoc());
        op.erase();
      });

      gpufunc->walk([](func::ReturnOp op) {
        OpBuilder rewriter(op);
        gpu::ReturnOp::create(rewriter, op.getLoc());
        op.erase();
      });
    }
    SmallVector<Operation *> tocopy;
    op->walk([&](CallOpInterface cop) {
      if (auto op2 = cop.resolveCallable())
        tocopy.push_back(op2);
    });
    op->walk([&](LLVM::AddressOfOp cop) {
      if (auto op2 = cop.getGlobal(symbolTable))
        tocopy.push_back(op2);
      else if (auto op2 = cop.getFunction(symbolTable))
        tocopy.push_back(op2);
    });
    SmallPtrSet<Operation *, 1> done;

    builder.setInsertionPointToStart(&gpumod.getBodyRegion().front());
    while (tocopy.size()) {
      auto cur = tocopy.pop_back_val();
      if (done.count(cur))
        continue;
      done.insert(cur);
      builder.clone(*cur);
      cur->walk([&](CallOpInterface cop) {
        if (auto op2 = cop.resolveCallable())
          tocopy.push_back(op2);
      });
      cur->walk([&](LLVM::AddressOfOp cop) {
        if (auto op2 = cop.getGlobal(symbolTable))
          tocopy.push_back(op2);
        else if (auto op2 = cop.getFunction(symbolTable))
          tocopy.push_back(op2);
      });
    }
  }

  SymbolTable::Visibility visibility = isNestedRef
                                           ? SymbolTable::Visibility::Nested
                                           : SymbolTable::Visibility::Private;
  func = createUniqueWrapperFunc(rewriter, parentSymTable, nextCallId, loc, op,
                                 "$call$", gpuTy, visibility);

  auto &entryBlock = *func.addEntryBlock();
  builder.setInsertionPointToStart(&entryBlock);

  auto idx = builder.getIntegerType(64);
  auto i32 = builder.getIntegerType(32);
  gpu::KernelDim3 gridSize{
      arith::ConstantIntOp::create(builder, loc, idx, launchDims[0]),
      arith::ConstantIntOp::create(builder, loc, idx, launchDims[1]),
      arith::ConstantIntOp::create(builder, loc, idx, launchDims[2]),
  };

  gpu::KernelDim3 blockSize{
      arith::ConstantIntOp::create(builder, loc, idx, launchDims[3]),
      arith::ConstantIntOp::create(builder, loc, idx, launchDims[4]),
      arith::ConstantIntOp::create(builder, loc, idx, launchDims[5]),
  };

  auto dynshmem = arith::ConstantIntOp::create(builder, loc, i32, shmem);

  Value stream = enzymexla::GetStreamOp::create(
      builder, loc, gpu::AsyncTokenType::get(kcall.getContext()));

  if (clusterDims[0] != 1 || clusterDims[1] != 1 || clusterDims[2] != 1) {
    gpu::KernelDim3 clusterSize{
        arith::ConstantIntOp::create(builder, loc, idx, clusterDims[0]),
        arith::ConstantIntOp::create(builder, loc, idx, clusterDims[1]),
        arith::ConstantIntOp::create(builder, loc, idx, clusterDims[2]),
    };

    gpu::LaunchFuncOp::create(builder, loc, gpufunc, gridSize, blockSize,
                              dynshmem, entryBlock.getArguments(),
                              stream.getType(), ValueRange(stream),
                              /*asyncObject=*/nullptr, clusterSize);
  } else {
    gpu::LaunchFuncOp::create(builder, loc, gpufunc, gridSize, blockSize,
                              dynshmem, entryBlock.getArguments(),
                              stream.getType(), ValueRange(stream));
  }

  mlir::func::ReturnOp::create(builder, loc);

  if (!op->getParentOp()->hasAttr(
          gpu::GPUDialect::getContainerModuleAttrName()))
    op->getParentOp()->setAttr(gpu::GPUDialect::getContainerModuleAttrName(),
                               UnitAttr::get(kcall.getContext()));

  wrapperCache.try_emplace(key, func);
  replaceKernelCallWithJITCall(rewriter, kcall, func.getSymNameAttr());
  return success();
}

/// Returns the 0-based axis index (`0=x`, `1=y`, `2=z`) for `dimension`.
static unsigned getDimensionOffset(gpu::Dimension dimension) {
  switch (dimension) {
  case gpu::Dimension::x:
    return 0;
  case gpu::Dimension::y:
    return 1;
  case gpu::Dimension::z:
    return 2;
  }
  llvm_unreachable("unknown gpu::Dimension value");
}

/// Replaces an NVVM thread or block index op with an unsigned index cast of
/// `inductionVar` at `indexOp`'s location using `rewriter`.
static void replaceNVVMIdWithIV(RewriterBase &rewriter, Operation *indexOp,
                                Value inductionVar) {
  rewriter.setInsertionPoint(indexOp);
  rewriter.replaceOpWithNewOp<arith::IndexCastUIOp>(
      indexOp, indexOp->getResult(0).getType(), inductionVar);
}

/// Creates a CPU host wrapper function for `kernelOp` executing its body inside
/// a 6-D `affine.parallel` loop over `launchDims`, registers it in
/// `parentSymTable`, and returns the new `func.func`.
static func::FuncOp
createCPUKernelWrapper(RewriterBase &rewriter, SymbolTable &parentSymTable,
                       size_t &nextParId, Location loc,
                       FunctionOpInterface kernelOp, FunctionType wrapperType,
                       const std::array<size_t, 6> &launchDims,
                       SymbolTable::Visibility visibility) {
  OpBuilder::InsertionGuard guard(rewriter);
  func::FuncOp wrapperFunc =
      createUniqueWrapperFunc(rewriter, parentSymTable, nextParId, loc,
                              kernelOp, "$par", wrapperType, visibility);

  Block *entryBlock = wrapperFunc.addEntryBlock();
  rewriter.setInsertionPointToStart(entryBlock);

  SmallVector<Value> upperBounds;
  upperBounds.reserve(launchDims.size());
  for (size_t dimExtent : launchDims)
    upperBounds.push_back(
        arith::ConstantIndexOp::create(rewriter, loc, dimExtent));

  IRMapping valueMap;
  valueMap.map(kernelOp.getArguments(), entryBlock->getArguments());

  MLIRContext *context = loc.getContext();
  SmallVector<AffineMap> lowerMaps(6, AffineMap::getConstantMap(0, context));
  SmallVector<AffineMap> upperMaps;
  upperMaps.reserve(6);
  for (unsigned dimIndex = 0; dimIndex < 6; ++dimIndex)
    upperMaps.push_back(
        AffineMap::get(0, 6, getAffineSymbolExpr(dimIndex, context)));

  SmallVector<int64_t> steps(6, 1);
  auto parallelOp = affine::AffineParallelOp::create(
      rewriter, loc, TypeRange(), ArrayRef<arith::AtomicRMWKind>(), lowerMaps,
      ValueRange(), upperMaps, upperBounds, steps);
  func::ReturnOp::create(rewriter, loc);

  rewriter.setInsertionPointToStart(&parallelOp.getRegion().front());
  auto executeRegion = scf::ExecuteRegionOp::create(rewriter, loc, TypeRange());
  rewriter.cloneRegionBefore(kernelOp.getFunctionBody(),
                             executeRegion.getRegion(),
                             executeRegion.getRegion().end(), valueMap);

  ValueRange inductionVars = parallelOp.getIVs();
  executeRegion.walk([&](Operation *nestedOp) {
    llvm::TypeSwitch<Operation *>(nestedOp)
        .Case<LLVM::ReturnOp, func::ReturnOp, LLVM::UnreachableOp>(
            [&](Operation *termOp) {
              rewriter.setInsertionPoint(termOp);
              rewriter.replaceOpWithNewOp<scf::YieldOp>(termOp);
            })
        .Case<NVVM::BlockIdXOp>([&](NVVM::BlockIdXOp indexOp) {
          replaceNVVMIdWithIV(rewriter, indexOp, inductionVars[0]);
        })
        .Case<NVVM::BlockIdYOp>([&](NVVM::BlockIdYOp indexOp) {
          replaceNVVMIdWithIV(rewriter, indexOp, inductionVars[1]);
        })
        .Case<NVVM::BlockIdZOp>([&](NVVM::BlockIdZOp indexOp) {
          replaceNVVMIdWithIV(rewriter, indexOp, inductionVars[2]);
        })
        .Case<NVVM::ThreadIdXOp>([&](NVVM::ThreadIdXOp indexOp) {
          replaceNVVMIdWithIV(rewriter, indexOp, inductionVars[3]);
        })
        .Case<NVVM::ThreadIdYOp>([&](NVVM::ThreadIdYOp indexOp) {
          replaceNVVMIdWithIV(rewriter, indexOp, inductionVars[4]);
        })
        .Case<NVVM::ThreadIdZOp>([&](NVVM::ThreadIdZOp indexOp) {
          replaceNVVMIdWithIV(rewriter, indexOp, inductionVars[5]);
        })
        .Case<gpu::BlockIdOp>([&](gpu::BlockIdOp indexOp) {
          rewriter.replaceOp(
              indexOp,
              inductionVars[getDimensionOffset(indexOp.getDimension())]);
        })
        .Case<gpu::ThreadIdOp>([&](gpu::ThreadIdOp indexOp) {
          rewriter.replaceOp(
              indexOp,
              inductionVars[3 + getDimensionOffset(indexOp.getDimension())]);
        });
  });

  return wrapperFunc;
}

/// Lowers `kernelCall` to a `jit_call` invoking a cached CPU wrapper for
/// `(kernelOp, launchDims, call-site input types)` in `parentSymTable`,
/// creating the wrapper on cache miss. Returns `failure()` after emitting a
/// diagnostic if lowering is unsupported.
static LogicalResult compileCPUKernel(RewriterBase &rewriter,
                                      SymbolTable &parentSymTable,
                                      KernelWrapperCache &wrapperCache,
                                      size_t &nextParId, Location loc,
                                      FunctionOpInterface kernelOp,
                                      const std::array<size_t, 6> &launchDims,
                                      const std::array<size_t, 3> &clusterDims,
                                      enzymexla::KernelCallOp kernelCall) {
  if (clusterDims[0] != 1 || clusterDims[1] != 1 || clusterDims[2] != 1)
    return kernelCall.emitOpError(
        "CPU backend does not support cluster launches");

  FunctionType wrapperType = dyn_cast<FunctionType>(kernelOp.getFunctionType());
  if (wrapperType) {
    if (wrapperType.getNumResults() != 0)
      return kernelOp.emitOpError("expected kernel function with no results");
  } else if (auto llvmFuncType =
                 dyn_cast<LLVM::LLVMFunctionType>(kernelOp.getFunctionType())) {
    wrapperType = rewriter.getFunctionType(llvmFuncType.getParams(), {});
  } else {
    return kernelOp.emitOpError("expected FunctionType or LLVMFunctionType");
  }

  // Include call-site input types because `llvm-to-memref-access` unifies
  // memref parameter types across all callers of a wrapper.
  FunctionType inputTypes = rewriter.getFunctionType(
      kernelCall.getInputs().getTypes(), /*results=*/{});
  KernelWrapperKey key{kernelOp.getOperation(), launchDims, /*shmem=*/0,
                       clusterDims, inputTypes};

  bool isNestedRef = !kernelCall.getFn().getNestedReferences().empty();
  func::FuncOp wrapperFunc =
      lookupCachedWrapper(rewriter, wrapperCache, key, isNestedRef);
  if (!wrapperFunc) {
    SymbolTable::Visibility visibility = isNestedRef
                                             ? SymbolTable::Visibility::Nested
                                             : SymbolTable::Visibility::Private;
    wrapperFunc =
        createCPUKernelWrapper(rewriter, parentSymTable, nextParId, loc,
                               kernelOp, wrapperType, launchDims, visibility);
    wrapperCache.try_emplace(key, wrapperFunc);
  }
  replaceKernelCallWithJITCall(rewriter, kernelCall,
                               wrapperFunc.getSymNameAttr());
  return success();
}

// Whether `op` is a symbol nothing outside of this module can refer to.
static bool isLocalSymbol(Operation *op) {
  if (auto sym = dyn_cast<SymbolOpInterface>(op);
      sym && sym.canDiscardOnUseEmpty())
    return true;
  auto isLocal = [](LLVM::Linkage linkage) {
    return linkage == LLVM::Linkage::Internal ||
           linkage == LLVM::Linkage::Private;
  };
  if (auto fn = dyn_cast<LLVM::LLVMFuncOp>(op))
    return !fn.isExternal() && isLocal(fn.getLinkage());
  if (auto global = dyn_cast<LLVM::GlobalOp>(op))
    return isLocal(global.getLinkage());
  return false;
}

namespace {

struct LowerKernelPass
    : public mlir::enzyme::impl::LowerKernelPassBase<LowerKernelPass> {
  using LowerKernelPassBase::LowerKernelPassBase;

  void runOnOperation() override {
    Operation *root = getOperation();
    if (!root->hasTrait<OpTrait::SymbolTable>()) {
      root->emitError("expected operation with SymbolTable trait");
      return signalPassFailure();
    }

    SmallVector<KernelCallOp> kernelCalls;
    root->walk(
        [&](KernelCallOp kernelCall) { kernelCalls.push_back(kernelCall); });
    if (kernelCalls.empty()) {
      markAllAnalysesPreserved();
      return;
    }

    SymbolTableCollection symbolTable;
    symbolTable.getSymbolTable(root);
    IRRewriter rewriter(root->getContext());
    KernelWrapperCache wrapperCache;
    size_t nextCallId = 1;
    size_t nextParId = 0;

    SetVector<Operation *> lowered;
    for (KernelCallOp kernelCall : kernelCalls) {
      Operation *symbolOp = symbolTable.lookupNearestSymbolFrom(
          kernelCall, kernelCall.getFnAttr());
      assert(isa_and_present<FunctionOpInterface>(symbolOp) &&
             "expected verified kernel callee function");
      auto kernelOp = cast<FunctionOpInterface>(symbolOp);
      if (kernelOp.isExternal()) {
        kernelCall.emitOpError("cannot lower external kernel function '")
            << kernelOp.getName() << "'";
        return signalPassFailure();
      }
      if (kernelOp.getNumArguments() != kernelCall.getInputs().size()) {
        kernelCall.emitOpError("had ")
            << kernelCall.getInputs().size()
            << " inputs whereas called kernel requires "
            << kernelOp.getNumArguments();
        return signalPassFailure();
      }

      FailureOr<SymbolTable *> parentSymTable =
          getParentSymbolTable(symbolTable, kernelOp);
      if (failed(parentSymTable))
        return signalPassFailure();

      constexpr StringLiteral launchDimNames[] = {
          "grid x", "grid y", "grid z", "block x", "block y", "block z"};
      Value launchDimValues[] = {
          kernelCall.getGridx(),  kernelCall.getGridy(),
          kernelCall.getGridz(),  kernelCall.getBlockx(),
          kernelCall.getBlocky(), kernelCall.getBlockz()};
      std::array<size_t, 6> launchDims;
      for (auto [dimIndex, dimValue, dimName] :
           llvm::enumerate(launchDimValues, launchDimNames)) {
        std::optional<size_t> constantDim = getConstantValue(dimValue);
        if (!constantDim) {
          kernelCall.emitOpError("expected constant scalar integer tensor for ")
              << dimName;
          return signalPassFailure();
        }
        launchDims[dimIndex] = *constantDim;
      }

      std::optional<size_t> shmem = getConstantValue(kernelCall.getShmem());
      if (!shmem) {
        kernelCall.emitOpError(
            "expected constant scalar integer tensor for shared memory size");
        return signalPassFailure();
      }

      constexpr StringLiteral clusterDimNames[] = {"cluster x", "cluster y",
                                                   "cluster z"};
      Value clusterValues[] = {kernelCall.getClusterx(),
                               kernelCall.getClustery(),
                               kernelCall.getClusterz()};
      std::array<size_t, 3> clusterDims = {1, 1, 1};
      for (auto [dimIndex, dimValue, dimName] :
           llvm::enumerate(clusterValues, clusterDimNames)) {
        if (!dimValue)
          continue;
        std::optional<size_t> constantDim = getConstantValue(dimValue);
        if (!constantDim) {
          kernelCall.emitOpError("expected constant scalar integer tensor for ")
              << dimName;
          return signalPassFailure();
        }
        clusterDims[dimIndex] = *constantDim;
      }

      // Compiled kernel goes here once ready
      if (backend == "cuda") {
        if (failed(CompileGPUKernel(rewriter, symbolTable, **parentSymTable,
                                    wrapperCache, nextCallId,
                                    kernelCall.getLoc(), kernelOp, launchDims,
                                    *shmem, clusterDims, kernelCall)))
          return signalPassFailure();
        lowered.insert(kernelOp);
      } else if (backend == "cpu") {
        if (failed(compileCPUKernel(rewriter, **parentSymTable, wrapperCache,
                                    nextParId, kernelCall.getLoc(), kernelOp,
                                    launchDims, clusterDims, kernelCall)))
          return signalPassFailure();
        lowered.insert(kernelOp);
      } else {
        kernelCall.emitOpError("cannot lower kernel to unknown backend \"")
            << backend << "\"";
        return signalPassFailure();
      }
    }

    // The lowered kernels were cloned into GPU modules or host functions:
    // erase the originals once unused, along with what only they referenced.
    SmallVector<Operation *> worklist(lowered.begin(), lowered.end());
    DenseSet<Operation *> erased;
    while (!worklist.empty()) {
      Operation *op = worklist.pop_back_val();
      if (erased.contains(op) || !isLocalSymbol(op) ||
          !SymbolTable::symbolKnownUseEmpty(op, root))
        continue;
      Operation *table = op->getParentOp();
      if (auto uses = SymbolTable::getSymbolUses(op))
        for (auto use : *uses)
          if (auto *ref =
                  symbolTable.lookupNearestSymbolFrom(op, use.getSymbolRef()))
            if (ref != op && ref->getParentOp() == table)
              worklist.push_back(ref);
      erased.insert(op);
      symbolTable.getSymbolTable(table).erase(op);
    }
  }

private:
  /// Extracts a scalar constant integer tensor value from `value`, returning
  /// `std::nullopt` if `value` is not a constant scalar integer tensor.
  static std::optional<size_t> getConstantValue(Value value) {
    DenseIntElementsAttr stepAttr;
    if (!matchPattern(value, m_Constant(&stepAttr)) || stepAttr.size() != 1)
      return std::nullopt;
    return (*stepAttr.begin()).getZExtValue();
  }
};

} // end anonymous namespace
