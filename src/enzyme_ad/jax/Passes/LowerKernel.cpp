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
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "stablehlo/dialect/StablehloOps.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstddef>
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
/// within the same symbol-table path.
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
  rewriter.replaceOp(kernelCall, replacement);
}

/// Lowers `kcall` to a `jit_call` invoking a new GPU launch wrapper in
/// `parentSymTable`. Returns `failure()` after emitting a diagnostic if
/// lowering is unsupported.
static LogicalResult
CompileGPUKernel(RewriterBase &rewriter, SymbolTableCollection &symbolTable,
                 SymbolTable &parentSymTable, size_t &nextCallId,
                 mlir::Location loc, FunctionOpInterface op, size_t gridx,
                 size_t gridy, size_t gridz, size_t blockx, size_t blocky,
                 size_t blockz, size_t shmem, size_t clusterx, size_t clustery,
                 size_t clusterz, enzymexla::KernelCallOp kcall) {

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
  } else {
    gpumod = gpu::GPUModuleOp::create(builder, loc, gpumodname);
    builder.setInsertionPointToStart(&gpumod.getBodyRegion().front());

    gpufunc = gpu::GPUFuncOp::create(builder, loc, legalName, gpuTy);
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

  func::FuncOp func = createUniqueWrapperFunc(
      rewriter, parentSymTable, nextCallId, loc, op, "$call$", gpuTy,
      SymbolTable::Visibility::Private);

  auto &entryBlock = *func.addEntryBlock();
  builder.setInsertionPointToStart(&entryBlock);

  auto idx = builder.getIntegerType(64);
  auto i32 = builder.getIntegerType(32);
  gpu::KernelDim3 gridSize{
      arith::ConstantIntOp::create(builder, loc, idx, gridx),
      arith::ConstantIntOp::create(builder, loc, idx, gridy),
      arith::ConstantIntOp::create(builder, loc, idx, gridz),
  };

  gpu::KernelDim3 blockSize{
      arith::ConstantIntOp::create(builder, loc, idx, blockx),
      arith::ConstantIntOp::create(builder, loc, idx, blocky),
      arith::ConstantIntOp::create(builder, loc, idx, blockz),
  };

  auto dynshmem = arith::ConstantIntOp::create(builder, loc, i32, shmem);

  Value stream = enzymexla::GetStreamOp::create(
      builder, loc, gpu::AsyncTokenType::get(kcall.getContext()));

  if (clusterx != 1 || clustery != 1 || clusterz != 1) {
    gpu::KernelDim3 clusterSize{
        arith::ConstantIntOp::create(builder, loc, idx, clusterx),
        arith::ConstantIntOp::create(builder, loc, idx, clustery),
        arith::ConstantIntOp::create(builder, loc, idx, clusterz),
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

  replaceKernelCallWithJITCall(rewriter, kcall, func.getSymNameAttr());
  return success();
}

/// Lowers `kernelCall` to a `jit_call` invoking a new CPU wrapper function in
/// `parentSymTable`. Returns `failure()` after emitting a diagnostic if
/// lowering is unsupported.
static LogicalResult CompileCPUKernel(RewriterBase &rewriter,
                                      SymbolTable &parentSymTable,
                                      size_t &nextParId, mlir::Location loc,
                                      FunctionOpInterface op,
                                      const std::array<size_t, 6> &launchDims,
                                      const std::array<size_t, 3> &clusterDims,
                                      enzymexla::KernelCallOp kernelCall) {
  OpBuilder builder(op);

  if (clusterDims[0] != 1 || clusterDims[1] != 1 || clusterDims[2] != 1)
    return kernelCall.emitOpError(
        "CPU backend does not support cluster launches");

  FunctionType gpuTy0 = dyn_cast<FunctionType>(op.getFunctionType());
  if (gpuTy0) {
    if (gpuTy0.getNumResults() != 0)
      return op.emitOpError("expected kernel function with no results");
  } else if (auto lty =
                 dyn_cast<LLVM::LLVMFunctionType>(op.getFunctionType())) {
    gpuTy0 = builder.getFunctionType(lty.getParams(), {});
  } else {
    return op.emitOpError("expected FunctionType or LLVMFunctionType");
  }
  SmallVector<Type, 1> newParams;
  for (Type p : gpuTy0.getInputs()) {
    if (auto AT = dyn_cast<LLVM::LLVMArrayType>(p)) {
      p = AT.getElementType();
    }
    newParams.push_back(p);
  }

  func::FuncOp func =
      createUniqueWrapperFunc(rewriter, parentSymTable, nextParId, loc, op,
                              "$par", gpuTy0, SymbolTable::Visibility::Private);
  auto &entryBlock = *func.addEntryBlock();
  builder.setInsertionPointToStart(&entryBlock);

  SmallVector<mlir::Value> inits;
  SmallVector<mlir::Value> finals;
  SmallVector<mlir::Value> incs;
  for (size_t val : launchDims) {
    inits.push_back(arith::ConstantIndexOp::create(builder, loc, 0));
    incs.push_back(arith::ConstantIndexOp::create(builder, loc, 1));
    finals.push_back(arith::ConstantIndexOp::create(builder, loc, val));
  }

  IRMapping map;
  map.map(op.getArguments(), entryBlock.getArguments());

  auto context = loc.getContext();
  SmallVector<AffineMap> idMaps, zeroMaps;
  auto zeroMap = AffineMap::getConstantMap(0, context);
  zeroMaps.insert(zeroMaps.begin(), 6, zeroMap);
  for (unsigned i = 0; i < 6; i++) {
    auto idMap = AffineMap::get(0, 6, getAffineSymbolExpr(i, context));
    idMaps.push_back(idMap);
  }

  SmallVector<int64_t> steps(6, 1);
  auto par = affine::AffineParallelOp::create(
      builder, loc, TypeRange(), ArrayRef<arith::AtomicRMWKind>(), zeroMaps,
      ValueRange(), idMaps, finals, steps);

  mlir::func::ReturnOp::create(builder, loc);

  builder.setInsertionPointToStart(&par.getRegion().front());
  auto executeRegion =
      scf::ExecuteRegionOp::create(builder, loc, ArrayRef<mlir::Type>());

  op.getFunctionBody().cloneInto(&executeRegion.getRegion(), map);

  executeRegion->walk([](LLVM::ReturnOp op) {
    OpBuilder rewriter(op);
    scf::YieldOp::create(rewriter, op.getLoc());
    op.erase();
  });

  executeRegion->walk([](func::ReturnOp op) {
    OpBuilder rewriter(op);
    scf::YieldOp::create(rewriter, op.getLoc());
    op.erase();
  });

  executeRegion->walk([](LLVM::UnreachableOp op) {
    OpBuilder rewriter(op);
    scf::YieldOp::create(rewriter, op.getLoc());
    op.erase();
  });

  // block idx
  executeRegion->walk([&](NVVM::BlockIdXOp idxOp) {
    OpBuilder rewriter(idxOp);
    auto rep = arith::IndexCastUIOp::create(rewriter, op.getLoc(),
                                            idxOp.getType(), par.getIVs()[0]);
    idxOp.replaceAllUsesWith(rep.getResult());
    idxOp.erase();
  });
  executeRegion->walk([&](NVVM::BlockIdYOp idxOp) {
    OpBuilder rewriter(idxOp);
    auto rep = arith::IndexCastUIOp::create(rewriter, op.getLoc(),
                                            idxOp.getType(), par.getIVs()[1]);
    idxOp.replaceAllUsesWith(rep.getResult());
    idxOp.erase();
  });
  executeRegion->walk([&](NVVM::BlockIdZOp idxOp) {
    OpBuilder rewriter(idxOp);
    auto rep = arith::IndexCastUIOp::create(rewriter, op.getLoc(),
                                            idxOp.getType(), par.getIVs()[2]);
    idxOp.replaceAllUsesWith(rep.getResult());
    idxOp.erase();
  });
  executeRegion->walk([&](gpu::BlockIdOp idxOp) {
    Value val = nullptr;
    if (idxOp.getDimension() == gpu::Dimension::x)
      val = par.getIVs()[0];
    else if (idxOp.getDimension() == gpu::Dimension::y)
      val = par.getIVs()[1];
    else if (idxOp.getDimension() == gpu::Dimension::z)
      val = par.getIVs()[2];
    else
      llvm_unreachable("illegal dimension");
    idxOp.replaceAllUsesWith(val);
    idxOp.erase();
  });

  // thread idx
  executeRegion->walk([&](NVVM::ThreadIdXOp idxOp) {
    OpBuilder rewriter(idxOp);
    auto rep = arith::IndexCastUIOp::create(rewriter, op.getLoc(),
                                            idxOp.getType(), par.getIVs()[3]);
    idxOp.replaceAllUsesWith(rep.getResult());
    idxOp.erase();
  });
  executeRegion->walk([&](NVVM::ThreadIdYOp idxOp) {
    OpBuilder rewriter(idxOp);
    auto rep = arith::IndexCastUIOp::create(rewriter, op.getLoc(),
                                            idxOp.getType(), par.getIVs()[4]);
    idxOp.replaceAllUsesWith(rep.getResult());
    idxOp.erase();
  });
  executeRegion->walk([&](NVVM::ThreadIdZOp idxOp) {
    OpBuilder rewriter(idxOp);
    auto rep = arith::IndexCastUIOp::create(rewriter, op.getLoc(),
                                            idxOp.getType(), par.getIVs()[5]);
    idxOp.replaceAllUsesWith(rep.getResult());
    idxOp.erase();
  });
  executeRegion->walk([&](gpu::ThreadIdOp idxOp) {
    Value val = nullptr;
    if (idxOp.getDimension() == gpu::Dimension::x)
      val = par.getIVs()[3];
    else if (idxOp.getDimension() == gpu::Dimension::y)
      val = par.getIVs()[4];
    else if (idxOp.getDimension() == gpu::Dimension::z)
      val = par.getIVs()[5];
    else
      llvm_unreachable("illegal dimension");
    idxOp.replaceAllUsesWith(val);
    idxOp.erase();
  });

  replaceKernelCallWithJITCall(rewriter, kernelCall, func.getSymNameAttr());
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
                                    nextCallId, kernelCall.getLoc(), kernelOp,
                                    launchDims[0], launchDims[1], launchDims[2],
                                    launchDims[3], launchDims[4], launchDims[5],
                                    *shmem, clusterDims[0], clusterDims[1],
                                    clusterDims[2], kernelCall)))
          return signalPassFailure();
        lowered.insert(kernelOp);
      } else if (backend == "cpu") {
        if (failed(CompileCPUKernel(rewriter, **parentSymTable, nextParId,
                                    kernelCall.getLoc(), kernelOp, launchDims,
                                    clusterDims, kernelCall)))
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
