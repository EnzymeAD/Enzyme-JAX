//===- LLVMToControlFlow.cpp - ControlFlow to LLVM dialect conversion -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass to convert MLIR standard and builtin dialects
// into the LLVM IR dialect.
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "src/enzyme_ad/jax/Utils.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MD5.h"

#include "mlir/Analysis/DataLayoutAnalysis.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/GPUCommon/GPUCommonPass.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MathToLibm/MathToLibm.h"
#include "mlir/Conversion/MathToNVVM/MathToNVVM.h"
#include "mlir/Conversion/MathToROCDL/MathToROCDL.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/OpenMPToLLVM/ConvertOpenMPToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/AMDGPU/Utils/Chipset.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/Passes.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/NVGPU/IR/NVGPUDialect.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Threading.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Target/LLVMIR/Import.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include "mlir/Transforms/DialectConversion.h"

#include "Dialect/Ops.h"

#include "mlir/Dialect/Async/IR/Async.h"

#include "xla/mlir/utils/type_util.h"

#include "RuntimeWrapperUtils.h"

#include <fstream>
#include <limits>
#include <map>
#include <numeric>

#define DEBUG_TYPE "convert-enzymexla-to-llvm"
#define DBGS() ::llvm::dbgs() << "[" DEBUG_TYPE ":" << PATTERN << "] "

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_CONVERTPOLYGEISTTOLLVM
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace mlir::enzymexla;

mlir::LLVM::LLVMFuncOp GetOrCreateFreeFunction(ModuleOp module);

// True when `type`'s layout describes exactly the row-major-contiguous
// strides for its (static part of the) shape, regardless of offset. Bare
// pointer lowering never encodes the offset in the type -- it gets folded
// directly into the GEP that produces the pointer -- so a memref.subview
// result (e.g. `strided<[1], offset: ?>`) is exactly as convertible as an
// identity-layout memref of the same shape.
static bool isContiguousLayoutIgnoringOffset(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)))
    return false;

  int64_t running = 1;
  for (int64_t i = type.getRank() - 1; i >= 0; --i) {
    if (strides[i] != running)
      return false;
    int64_t size = type.getShape()[i];
    // Only the leading dimension may be dynamic (checked by the caller).
    if (ShapedType::isDynamic(size))
      continue;
    running *= size;
  }
  return true;
}

Type convertMemrefElementTypeForLLVMPointer(
    MemRefType type, const LLVMTypeConverter &converter) {
  Type converted = converter.convertType(type.getElementType());
  if (!converted)
    return Type();

  if (type.getRank() == 0) {
    return converted;
  }

  // Only the leading dimension can be dynamic.
  if (llvm::any_of(type.getShape().drop_front(), ShapedType::isDynamic))
    return Type();

  if (!type.getLayout().isIdentity() && !isContiguousLayoutIgnoringOffset(type))
    return Type();

  if (type.getRank() > 0) {
    for (int64_t size : llvm::reverse(type.getShape().drop_front()))
      converted = LLVM::LLVMArrayType::get(converted, size);
  }
  return converted;
}

// Runtime initialization must precede persistent temporary initialization.
// Each constructor registers its teardown with atexit, so the teardowns run in
// the reverse order.
static constexpr int32_t xlaRuntimePriority = 65534;
static constexpr int32_t xlaTempsPriority = 65535;

// Emits, at the insertion point of `builder`, the registration of `teardown`
// to run at exit. The XLA runtime teardown destroys compiled executables, which
// uses function-local statics of XLA and LLVM. Those are destroyed by atexit
// handlers, all of which run before the functions in llvm.global_dtors, so the
// teardown must be an atexit handler as well, registered after the statics it
// uses are constructed.
static LogicalResult emitAtExit(OpBuilder &builder, Location loc,
                                ModuleOp moduleOp, LLVM::LLVMFuncOp teardown) {
  auto *context = moduleOp.getContext();
  Type params[] = {LLVM::LLVMPointerType::get(context)};
  auto atExitFn = LLVM::lookupOrCreateFn(builder, moduleOp, "atexit", params,
                                         IntegerType::get(context, 32));
  if (failed(atExitFn))
    return moduleOp.emitError("atexit already exists with different types");
  Value callee = LLVM::AddressOfOp::create(builder, loc, teardown);
  LLVM::CallOp::create(builder, loc, atExitFn.value(), callee);
  return success();
}

static Value insertXLAInitDeinit(mlir::ModuleOp moduleOp, StringRef backend,
                                 RewriterBase &rewriter) {
  auto loc = moduleOp.getLoc();
  // TODO is it okay to be using OpBuilder's in op rewriter?
  // OpBuilder moduleBuilder(moduleOp.getBodyRegion());
  SmallString<128> ctorNameBuffer("__reactant_xla_init");
  LLVM::LLVMFuncOp ctor = dyn_cast_or_null<LLVM::LLVMFuncOp>(
      SymbolTable::lookupSymbolIn(moduleOp, ctorNameBuffer));
  SmallString<128> dtorNameBuffer("__reactant_xla_deinit");
  LLVM::LLVMFuncOp dtor = dyn_cast_or_null<LLVM::LLVMFuncOp>(
      SymbolTable::lookupSymbolIn(moduleOp, dtorNameBuffer));

  SmallString<128> dataNameBuffer("__reactant_xla_data");
  LLVM::GlobalOp data = dyn_cast_or_null<LLVM::GlobalOp>(
      SymbolTable::lookupSymbolIn(moduleOp, dataNameBuffer));

  auto ptrty = LLVM::LLVMPointerType::get(moduleOp->getContext());

  if (ctor) {
    assert(dtor && "xla module constructor does not exist but destructor does");
    assert(data && "xla module constructor does not exist but data does");
    return LLVM::AddressOfOp::create(rewriter, loc, ptrty,
                                     data.getSymNameAttr());
  }

  {
    PatternRewriter::InsertionGuard B(rewriter);
    rewriter.setInsertionPointToEnd(moduleOp.getBody());
    ctor = LLVM::LLVMFuncOp::create(
        rewriter, loc, ctorNameBuffer,
        LLVM::LLVMFunctionType::get(
            LLVM::LLVMVoidType::get(moduleOp.getContext()), {}),
        LLVM::Linkage::Linkonce);
    dtor = LLVM::LLVMFuncOp::create(
        rewriter, loc, dtorNameBuffer,
        LLVM::LLVMFunctionType::get(
            LLVM::LLVMVoidType::get(moduleOp.getContext()), {}),
        LLVM::Linkage::Linkonce);

    auto ctorSymbol = FlatSymbolRefAttr::get(ctor);
    LLVM::GlobalCtorsOp::create(
        rewriter, loc, rewriter.getArrayAttr({std::move(ctorSymbol)}),
        rewriter.getI32ArrayAttr({xlaRuntimePriority}),
        rewriter.getArrayAttr({LLVM::ZeroAttr::get(rewriter.getContext())}));

    if (!data || data.getLinkage() == LLVM::Linkage::External) {
      auto newdata =
          LLVM::GlobalOp::create(rewriter, loc, ptrty, /*constant*/ false,
                                 LLVM::Linkage::Linkonce, dataNameBuffer,
                                 /* initValue */ mlir::Attribute(),
                                 /* alignment */ 8, /* addrSpace */ 0);
      if (data) {
        rewriter.eraseOp(data);
      }
      data = newdata;
    }
  }

  // device id, ptr
  Type tys[] = {ptrty, ptrty};

  Type tys2[] = {ptrty};

  auto xlaInitFn =
      LLVM::lookupOrCreateFn(rewriter, moduleOp, "reactantXLAInit", tys,
                             LLVM::LLVMVoidType::get(moduleOp->getContext()));
  if (failed(xlaInitFn)) {
    llvm::errs() << " xlaExec already exists with different types\n";
    return nullptr;
  }

  auto xlaDeInitFn =
      LLVM::lookupOrCreateFn(rewriter, moduleOp, "reactantXLADeInit", tys2,
                             LLVM::LLVMVoidType::get(moduleOp->getContext()));
  if (failed(xlaInitFn)) {
    llvm::errs() << " xlaExec already exists with different types\n";
    return nullptr;
  }

  {
    PatternRewriter::InsertionGuard B(rewriter);
    rewriter.setInsertionPointToEnd(ctor.addEntryBlock(rewriter));

    std::string bstr;
    llvm::raw_string_ostream stream(bstr);
    stream << backend << '\0';
    auto stringval = mlir::LLVM::createGlobalString(
        loc, rewriter, "xlabackend", bstr, LLVM::Linkage::Internal);

    auto glob =
        LLVM::AddressOfOp::create(rewriter, loc, ptrty, data.getSymNameAttr());
    Value args[] = {glob, stringval};
    LLVM::CallOp::create(rewriter, loc, xlaInitFn.value(), args);
    // The runtime constructs the statics its teardown uses before returning.
    if (failed(emitAtExit(rewriter, loc, moduleOp, dtor)))
      return nullptr;
    LLVM::ReturnOp::create(rewriter, loc, ValueRange());
  }

  {
    PatternRewriter::InsertionGuard B(rewriter);
    rewriter.setInsertionPointToEnd(dtor.addEntryBlock(rewriter));

    auto glob =
        LLVM::AddressOfOp::create(rewriter, loc, ptrty, data.getSymNameAttr());
    Value args[] = {glob};
    LLVM::CallOp::create(rewriter, loc, xlaDeInitFn.value(), args);
    LLVM::ReturnOp::create(rewriter, loc, ValueRange());
  }

  return LLVM::AddressOfOp::create(rewriter, loc, ptrty, data.getSymNameAttr());
}

// Materialize module-owned allocations before dialect conversion so the
// ordinary gpu.alloc/dealloc patterns select the XLA runtime ABI. This is
// independent of the pass or frontend that created the declarations.
static LogicalResult lowerGlobalTemps(ModuleOp module, StringRef backend,
                                      bool useCStyleMemRef) {
  SmallVector<TempAllocOp> allocations(module.getOps<TempAllocOp>());
  if (allocations.empty())
    return success();
  if (!backend.starts_with("xla"))
    return module.emitError("persistent temporaries require an XLA backend");
  if (!useCStyleMemRef)
    return module.emitError(
        "persistent temporaries require C-style memref lowering");
  for (TempAllocOp allocation : allocations) {
    auto elementType = allocation.getType().getElementType();
    // Diagnose unsupported element types before the ordinary allocation
    // lowering tries to form an XLA shape for them.
    if (xla::ConvertMlirTypeToPrimitiveType(elementType) ==
        xla::PrimitiveType::PRIMITIVE_TYPE_INVALID)
      return allocation.emitError("unsupported XLA element type ")
             << elementType;
  }

  IRRewriter rewriter(module.getContext());
  SymbolTable symbols(module);
  auto loc = module.getLoc();
  auto devicePtrType = LLVM::LLVMPointerType::get(module.getContext(), 1);
  auto functionType = LLVM::LLVMFunctionType::get(
      LLVM::LLVMVoidType::get(module.getContext()), {});
  rewriter.setInsertionPointToEnd(module.getBody());
  // These functions and slots must not be linkonce: different translation
  // units own different temporaries even when their local names coincide.
  auto ctor = LLVM::LLVMFuncOp::create(rewriter, loc, "__reactant_temps_init",
                                       functionType, LLVM::Linkage::Internal);
  symbols.insert(ctor);
  auto dtor = LLVM::LLVMFuncOp::create(rewriter, loc, "__reactant_temps_deinit",
                                       functionType, LLVM::Linkage::Internal);
  symbols.insert(dtor);
  auto *ctorBlock = ctor.addEntryBlock(rewriter);
  auto *dtorBlock = dtor.addEntryBlock(rewriter);

  DenseMap<Operation *, LLVM::GlobalOp> slots;
  for (TempAllocOp allocation : allocations) {
    rewriter.setInsertionPoint(allocation);
    auto slot = LLVM::GlobalOp::create(
        rewriter, allocation.getLoc(), devicePtrType, /*constant=*/false,
        LLVM::Linkage::Internal,
        ("__reactant_temp_" + allocation.getSymName()).str(), Attribute());
    symbols.insert(slot);
    slots[allocation] = slot;
    auto *initializer = new Block();
    slot.getInitializerRegion().push_back(initializer);
    rewriter.setInsertionPointToEnd(initializer);
    auto null = LLVM::ZeroOp::create(rewriter, loc, devicePtrType);
    LLVM::ReturnOp::create(rewriter, loc, ValueRange{null});

    rewriter.setInsertionPointToEnd(ctorBlock);
    auto storage = gpu::AllocOp::create(
        rewriter, loc, allocation.getType(), /*asyncToken=*/Type(),
        /*asyncDependencies=*/ValueRange(), /*dynamicSizes=*/ValueRange(),
        /*symbolOperands=*/ValueRange());
    auto handle = Memref2PointerOp::create(rewriter, loc, devicePtrType,
                                           storage.getMemref());
    auto address = LLVM::AddressOfOp::create(rewriter, loc, slot);
    LLVM::StoreOp::create(rewriter, loc, handle, address);

    rewriter.setInsertionPointToStart(dtorBlock);
    address = LLVM::AddressOfOp::create(rewriter, loc, slot);
    auto loaded = LLVM::LoadOp::create(rewriter, loc, devicePtrType, address);
    auto memref =
        Pointer2MemrefOp::create(rewriter, loc, allocation.getType(), loaded);
    gpu::DeallocOp::create(rewriter, loc, /*asyncToken=*/Type(),
                           /*asyncDependencies=*/ValueRange(), memref);
    null = LLVM::ZeroOp::create(rewriter, loc, devicePtrType);
    LLVM::StoreOp::create(rewriter, loc, null, address);
  }

  rewriter.setInsertionPointToEnd(ctorBlock);
  // Registered after the runtime teardown, so it runs before: the temporaries
  // are released while the runtime that owns them still exists.
  if (failed(emitAtExit(rewriter, loc, module, dtor)))
    return failure();
  LLVM::ReturnOp::create(rewriter, loc, ValueRange());
  rewriter.setInsertionPointToEnd(dtorBlock);
  LLVM::ReturnOp::create(rewriter, loc, ValueRange());
  rewriter.setInsertionPointToEnd(module.getBody());
  LLVM::GlobalCtorsOp::create(
      rewriter, loc, rewriter.getArrayAttr({FlatSymbolRefAttr::get(ctor)}),
      rewriter.getI32ArrayAttr({xlaTempsPriority}),
      rewriter.getArrayAttr({LLVM::ZeroAttr::get(module.getContext())}));

  SmallVector<GetGlobalTempOp> accesses;
  module.walk([&](GetGlobalTempOp access) {
    if (access->getParentOfType<ModuleOp>() == module)
      accesses.push_back(access);
  });
  for (GetGlobalTempOp access : accesses) {
    auto allocation = symbols.lookup<TempAllocOp>(access.getName());
    auto slot = slots.lookup(allocation);
    rewriter.setInsertionPoint(access);
    auto address = LLVM::AddressOfOp::create(rewriter, loc, slot);
    auto handle = LLVM::LoadOp::create(rewriter, loc, devicePtrType, address);
    rewriter.replaceOpWithNewOp<Pointer2MemrefOp>(
        access, access.getResult().getType(), handle);
  }
  for (TempAllocOp allocation : allocations)
    rewriter.eraseOp(allocation);
  return success();
}

struct Stream2TokenOpLowering : public ConvertOpToLLVMPattern<StreamToTokenOp> {
  using ConvertOpToLLVMPattern<StreamToTokenOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(StreamToTokenOp op, OpAdaptor transformed,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, {transformed.getSource()});
    return success();
  }
};

struct Memref2PointerOpLowering
    : public ConvertOpToLLVMPattern<Memref2PointerOp> {
  using ConvertOpToLLVMPattern<Memref2PointerOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(Memref2PointerOp op, OpAdaptor transformed,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();

    auto LPT = cast<LLVM::LLVMPointerType>(op.getType());
    auto space0 = op.getSource().getType().getMemorySpaceAsInt();
    if (isa<LLVM::LLVMPointerType>(transformed.getSource().getType())) {
      mlir::Value ptr = transformed.getSource();
      if (space0 != LPT.getAddressSpace())
        ptr = LLVM::AddrSpaceCastOp::create(rewriter, loc, LPT, ptr);
      rewriter.replaceOp(op, {ptr});
      return success();
    }

    // MemRefDescriptor sourceMemRef(operands.front());
    MemRefDescriptor targetMemRef(
        transformed.getSource()); // MemRefDescriptor::undef(rewriter, loc,
                                  // targetDescTy);

    // Offset.
    Value baseOffset = targetMemRef.offset(rewriter, loc);
    Value ptr = targetMemRef.alignedPtr(rewriter, loc);
    Value idxs[] = {baseOffset};
    ptr = LLVM::GEPOp::create(rewriter, loc, ptr.getType(),
                              rewriter.getI8Type(), ptr, idxs);
    if (space0 != LPT.getAddressSpace())
      ptr = LLVM::AddrSpaceCastOp::create(rewriter, loc, LPT, ptr);

    rewriter.replaceOp(op, {ptr});
    return success();
  }
};

// Back to the intrinsic it was raised from. Not llvm.intr.fma: fmuladd only
// permits fusing, while fma requires the single rounding, which a target
// without FMA units honors with a libm call per multiply-add.
struct FMulAddOpLowering : public ConvertOpToLLVMPattern<enzymexla::FMulAddOp> {
  using ConvertOpToLLVMPattern<enzymexla::FMulAddOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(enzymexla::FMulAddOp op, OpAdaptor transformed,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::FMulAddOp>(
        op, transformed.getA(), transformed.getB(), transformed.getC());
    return success();
  }
};

// Back to the intrinsic it was raised from where that intrinsic exists: an f32
// or f64 in a CUDA GPU module. Elsewhere, a division between explicit flushes
// of the input and the result, since no fastmath flag carries the flushing.
struct RcpApproxFtzOpLowering
    : public ConvertOpToLLVMPattern<enzymexla::RcpApproxFtzOp> {
  RcpApproxFtzOpLowering(LLVMTypeConverter &converter, StringRef backend)
      : ConvertOpToLLVMPattern<enzymexla::RcpApproxFtzOp>(converter),
        backend(backend) {}

  LogicalResult
  matchAndRewrite(enzymexla::RcpApproxFtzOp op, OpAdaptor transformed,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = transformed.getInput();
    Type type = input.getType();
    if (backend == "cuda" && op->getParentOfType<gpu::GPUModuleOp>()) {
      if (type.isF32()) {
        rewriter.replaceOpWithNewOp<NVVM::RcpApproxFtzF32Op>(op, type, input);
        return success();
      }
      // The NVVM dialect has no op for the f64 form of the intrinsic.
      if (type.isF64()) {
        rewriter.replaceOpWithNewOp<LLVM::CallIntrinsicOp>(
            op, type, rewriter.getStringAttr("llvm.nvvm.rcp.approx.ftz.d"),
            ValueRange{input});
        return success();
      }
    }

    auto floatType = dyn_cast<FloatType>(type);
    if (!floatType)
      return rewriter.notifyMatchFailure(op, "expected a scalar float");

    Location loc = op.getLoc();
    Value zero = LLVM::ConstantOp::create(rewriter, loc, type,
                                          rewriter.getFloatAttr(type, 0.0));
    Value smallestNormal = LLVM::ConstantOp::create(
        rewriter, loc, type,
        rewriter.getFloatAttr(type, APFloat::getSmallestNormalized(
                                        floatType.getFloatSemantics())));
    // A subnormal becomes the zero of its sign; anything else, a zero
    // included, is kept.
    auto flush = [&](Value v) -> Value {
      Value isSubnormal = LLVM::FCmpOp::create(
          rewriter, loc, LLVM::FCmpPredicate::olt,
          LLVM::FAbsOp::create(rewriter, loc, v), smallestNormal);
      Value signedZero = LLVM::CopySignOp::create(rewriter, loc, zero, v);
      return LLVM::SelectOp::create(rewriter, loc, isSubnormal, signedZero, v);
    };

    Value one = LLVM::ConstantOp::create(rewriter, loc, type,
                                         rewriter.getFloatAttr(type, 1.0));
    Value rcp = LLVM::FDivOp::create(rewriter, loc, one, flush(input),
                                     LLVM::FastmathFlags::afn);
    rewriter.replaceOp(op, flush(rcp));
    return success();
  }

private:
  StringRef backend;
};

struct Pointer2MemrefOpLowering
    : public ConvertOpToLLVMPattern<Pointer2MemrefOp> {
  using ConvertOpToLLVMPattern<Pointer2MemrefOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(Pointer2MemrefOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();

    // MemRefDescriptor sourceMemRef(operands.front());
    auto convertedType = getTypeConverter()->convertType(op.getType());
    assert(convertedType && "unexpected failure in memref type conversion");
    auto space1 = op.getType().getMemorySpaceAsInt();
    if (auto PT = dyn_cast<LLVM::LLVMPointerType>(convertedType)) {
      mlir::Value ptr = adaptor.getSource();
      if (space1 != cast<LLVM::LLVMPointerType>(op.getOperand().getType())
                        .getAddressSpace())
        ptr = LLVM::AddrSpaceCastOp::create(rewriter, loc, PT, ptr);
      rewriter.replaceOp(op, {ptr});
      return success();
    }

    auto descr = MemRefDescriptor::poison(rewriter, loc, convertedType);
    Value ptr = adaptor.getSource();

    if (space1 != cast<LLVM::LLVMPointerType>(op.getOperand().getType())
                      .getAddressSpace())
      ptr = LLVM::AddrSpaceCastOp::create(rewriter, loc,
                                          descr.getElementPtrType(), ptr);

    // Extract all strides and offsets and verify they are static.
    int64_t offset;
    SmallVector<int64_t, 4> strides;
    auto result = op.getType().getStridesAndOffset(strides, offset);
    (void)result;
    assert(succeeded(result) && "unexpected failure in stride computation");
    assert(offset != ShapedType::kDynamic && "expected static offset");

    bool first = true;
    assert(!llvm::any_of(strides, [&](int64_t stride) {
      if (first) {
        first = false;
        return false;
      }
      return stride == ShapedType::kDynamic;
    }) && "expected static strides except first element");
    (void)first;

    descr.setAllocatedPtr(rewriter, loc, ptr);
    descr.setAlignedPtr(rewriter, loc, ptr);
    descr.setConstantOffset(rewriter, loc, offset);

    // Fill in sizes and strides
    for (unsigned i = 0, e = op.getType().getRank(); i != e; ++i) {
      descr.setConstantSize(rewriter, loc, i, op.getType().getDimSize(i));
      descr.setConstantStride(rewriter, loc, i, strides[i]);
    }

    rewriter.replaceOp(op, {descr});
    return success();
  }
};

void populatePolygeistToLLVMConversionPatterns(LLVMTypeConverter &converter,
                                               RewritePatternSet &patterns,
                                               StringRef backend) {
  // clang-format off
  //patterns.add<TypeSizeOpLowering>(converter);
  //patterns.add<TypeAlignOpLowering>(converter);
  //patterns.add<UndefLowering>(converter);
  //patterns.add<SubIndexOpLowering>(converter);
  patterns.add<Stream2TokenOpLowering>(converter);
  patterns.add<Memref2PointerOpLowering>(converter);
  patterns.add<Pointer2MemrefOpLowering>(converter);
  patterns.add<FMulAddOpLowering>(converter);
  patterns.add<RcpApproxFtzOpLowering>(converter, backend);
  // clang-format on
}

namespace {
struct LLVMOpLowering : public ConversionPattern {
  explicit LLVMOpLowering(LLVMTypeConverter &converter)
      : ConversionPattern(converter, Pattern::MatchAnyOpTypeTag(), 1,
                          &converter.getContext()) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter *converter = getTypeConverter();

    SmallVector<Type> convertedResultTypes;
    if (failed(converter->convertTypes(op->getResultTypes(),
                                       convertedResultTypes))) {
      return failure();
    }
    SmallVector<Type> convertedOperandTypes;
    if (failed(converter->convertTypes(op->getOperandTypes(),
                                       convertedOperandTypes))) {
      return failure();
    }

    bool typeAttrsConverted = true;
    for (auto &attr : op->getAttrs())
      if (auto tyAttr = dyn_cast<TypeAttr>(attr.getValue()))
        if (converter->convertType(tyAttr.getValue()) != tyAttr.getValue())
          typeAttrsConverted = false;

    if (convertedResultTypes == op->getResultTypes() &&
        convertedOperandTypes == op->getOperandTypes() && typeAttrsConverted) {
      return failure();
    }
    if (isa<UnrealizedConversionCastOp>(op))
      return failure();

    SmallVector<NamedAttribute> convertedAttrs;
    for (auto &attr : op->getAttrs()) {
      NamedAttribute convertedAttr = attr;
      if (auto tyAttr = dyn_cast<TypeAttr>(attr.getValue())) {
        Type convertedTy = converter->convertType(tyAttr.getValue());
        if (!convertedTy)
          return failure();
        convertedAttr.setValue(TypeAttr::get(convertedTy));
      }
      convertedAttrs.push_back(convertedAttr);
    }

    OperationState state(op->getLoc(), op->getName());
    state.addOperands(operands);
    state.addTypes(convertedResultTypes);
    state.addAttributes(convertedAttrs);
    state.addSuccessors(op->getSuccessors());
    for (unsigned i = 0, e = op->getNumRegions(); i < e; ++i)
      state.addRegion();

    Operation *rewritten = rewriter.create(state);

    for (unsigned i = 0, e = op->getNumRegions(); i < e; ++i)
      rewriter.inlineRegionBefore(op->getRegion(i), rewritten->getRegion(i),
                                  rewritten->getRegion(i).begin());

    rewriter.replaceOp(op, rewritten->getResults());

    return success();
  }
};

struct URLLVMOpLowering
    : public ConvertOpToLLVMPattern<UnrealizedConversionCastOp> {
  using ConvertOpToLLVMPattern<
      UnrealizedConversionCastOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(UnrealizedConversionCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.use_empty()) {
      rewriter.eraseOp(op);
      return success();
    }
    if (op->getResult(0).getType() != op->getOperand(0).getType())
      return failure();

    rewriter.replaceOp(op, op->getOperands());
    return success();
  }
};

struct GlobalOpTypeConversion : public OpConversionPattern<LLVM::GlobalOp> {
  explicit GlobalOpTypeConversion(LLVMTypeConverter &converter)
      : OpConversionPattern<LLVM::GlobalOp>(converter,
                                            &converter.getContext()) {}

  LogicalResult
  matchAndRewrite(LLVM::GlobalOp op, LLVM::GlobalOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter *converter = getTypeConverter();
    Type globalType = adaptor.getGlobalType();
    Type convertedType = converter->convertType(globalType);
    if (!convertedType)
      return failure();
    if (convertedType == globalType)
      return failure();

    rewriter.modifyOpInPlace(
        op, [&]() { op.setGlobalTypeAttr(TypeAttr::get(convertedType)); });
    return success();
  }
};

struct ReturnOpTypeConversion : public ConvertOpToLLVMPattern<LLVM::ReturnOp> {
  using ConvertOpToLLVMPattern<LLVM::ReturnOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(LLVM::ReturnOp op, LLVM::ReturnOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto replacement =
        rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(op, adaptor.getArg());
    replacement->setAttrs(adaptor.getAttributes());
    return success();
  }
};
} // namespace

//===-----------------------------------------------------------------------===/
// Patterns for C-compatible MemRef lowering.
//===-----------------------------------------------------------------------===/
// Additional patterns for converting MLIR ops from MemRef and Func dialects
// to the LLVM dialect using the C-compatible type conversion for memrefs.
// Specifically, a memref such as memref<A x B x C x type> is converted into
// a pointer to an array of arrays such as !llvm.ptr<array<B x array<C x type>>
// with additional conversion of the element type. This approach is only
// applicable to memrefs with static shapes in all dimensions but the outermost,
// which coincides with the nested array constructs allowed in C (except VLA).
// This also matches the type produced by Clang for such array constructs,
// removing the need for ABI compatibility layers.
//===-----------------------------------------------------------------------===/

namespace {
/// Pattern for allocation-like operations.
template <typename OpTy>
struct AllocLikeOpLowering : public ConvertOpToLLVMPattern<OpTy> {
public:
  using ConvertOpToLLVMPattern<OpTy>::ConvertOpToLLVMPattern;

protected:
  /// Returns the value containing the outermost dimension of the memref to be
  /// allocated, or 1 if the memref has rank zero.
  Value getOuterSize(OpTy original,
                     typename ConvertOpToLLVMPattern<OpTy>::OpAdaptor adaptor,
                     ConversionPatternRewriter &rewriter) const {
    if (!adaptor.getDynamicSizes().empty())
      return adaptor.getDynamicSizes().front();

    // The constant feeds LLVM ops, so it has to carry the converted index
    // type rather than IndexType.
    Type indexType = this->getIndexType();
    return this->createIndexAttrConstant(
        rewriter, original->getLoc(), indexType,
        original.getType().getRank() == 0 ? 1
                                          : original.getType().getDimSize(0));
  }
};

/// Pattern for lowering automatic stack allocations.
struct CAllocaOpLowering : public AllocLikeOpLowering<memref::AllocaOp> {
public:
  using AllocLikeOpLowering<memref::AllocaOp>::AllocLikeOpLowering;

  LogicalResult
  matchAndRewrite(memref::AllocaOp allocaOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = allocaOp.getLoc();
    MemRefType originalType = allocaOp.getType();
    auto convertedType = dyn_cast_or_null<LLVM::LLVMPointerType>(
        getTypeConverter()->convertType(originalType));
    auto elTy = convertMemrefElementTypeForLLVMPointer(
        originalType, *this->getTypeConverter());
    if (!convertedType || !elTy)
      return rewriter.notifyMatchFailure(loc, "unsupported memref type");

    assert(adaptor.getDynamicSizes().size() <= 1 &&
           "expected at most one dynamic size");

    Value outerSize = getOuterSize(allocaOp, adaptor, rewriter);
    rewriter.replaceOpWithNewOp<LLVM::AllocaOp>(
        allocaOp, convertedType, elTy, outerSize,
        adaptor.getAlignment().value_or(0));
    return success();
  }
};

static func::FuncOp lookupFunc(Operation *op, StringRef funcName) {
  if (auto gpuModule = op->getParentOfType<gpu::GPUModuleOp>()) {
    return gpuModule.lookupSymbol<func::FuncOp>(funcName);
  }
  auto moduleOp = op->getParentOfType<ModuleOp>();
  return moduleOp.lookupSymbol<func::FuncOp>(funcName);
}

/// Pattern for lowering heap allocations via malloc.
struct CAllocOpLowering : public AllocLikeOpLowering<memref::AllocOp> {
public:
  using AllocLikeOpLowering<memref::AllocOp>::AllocLikeOpLowering;

  LogicalResult
  matchAndRewrite(memref::AllocOp allocOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Operation *module = allocOp->getParentWithTrait<OpTrait::SymbolTable>();
    Location loc = allocOp.getLoc();
    MemRefType originalType = allocOp.getType();
    auto convertedType = dyn_cast_or_null<LLVM::LLVMPointerType>(
        getTypeConverter()->convertType(originalType));

    if (!convertedType)
      return rewriter.notifyMatchFailure(loc, "unsupported memref type");
    // malloc already aligns for any fundamental type, which covers what an
    // alignment usually asks for here: the cache differentiation makes of an
    // aligned stack array carries the array's alignment. Anything stricter
    // needs aligned_alloc.
    uint64_t alignment =
        adaptor.getAlignment() ? adaptor.getAlignment().value() : 0;
    uint64_t mallocAlignment =
        2 * cast<IntegerType>(getIndexType()).getWidth() / 8;
    bool overAligned = alignment > mallocAlignment;
    if (overAligned && !llvm::isPowerOf2_64(alignment))
      return rewriter.notifyMatchFailure(loc, "unsupported alignment");

    Value outerSize = getOuterSize(allocOp, adaptor, rewriter);
    Value totalSize = outerSize;
    if (originalType.getRank() > 1) {
      int64_t innerSizes = 1;
      for (int64_t size : originalType.getShape().drop_front())
        innerSizes *= size;
      totalSize = rewriter.createOrFold<LLVM::MulOp>(
          loc, outerSize,
          createIndexAttrConstant(rewriter, loc, getIndexType(), innerSizes));
    }
    // Get shape of the memref as values: static sizes are constant
    // values and dynamic sizes are passed to 'alloc' as operands.
    SmallVector<Value, 4> shape;
    SmallVector<Value, 4> strides;
    Value sizeBytes;
    getMemRefDescriptorSizes(loc, originalType, adaptor.getDynamicSizes(),
                             rewriter, shape, strides, sizeBytes);

    if (overAligned) {
      FailureOr<LLVM::LLVMFuncOp> alignedAllocFunc =
          LLVM::lookupOrCreateAlignedAllocFn(rewriter, module, getIndexType());
      if (failed(alignedAllocFunc))
        return failure();
      // aligned_alloc wants a size that is a multiple of the alignment.
      Value align =
          createIndexAttrConstant(rewriter, loc, getIndexType(), alignment);
      Value mask =
          createIndexAttrConstant(rewriter, loc, getIndexType(), alignment - 1);
      // Bind each op to a local so the emission order does not depend on the
      // compiler's argument evaluation order.
      Value padded = LLVM::AddOp::create(rewriter, loc, sizeBytes, mask);
      Value allOnes =
          createIndexAttrConstant(rewriter, loc, getIndexType(), -1);
      Value notMask = LLVM::XOrOp::create(rewriter, loc, mask, allOnes);
      Value rounded = LLVM::AndOp::create(rewriter, loc, padded, notMask);
      Value allocated =
          LLVM::CallOp::create(rewriter, loc, alignedAllocFunc.value(),
                               ValueRange{align, rounded})
              .getResult();
      rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(allocOp, convertedType,
                                                   allocated);
    } else if (auto F = lookupFunc(allocOp, "malloc")) {
      Value allocated =
          func::CallOp::create(rewriter, loc, F, sizeBytes).getResult(0);
      rewriter.replaceOpWithNewOp<enzymexla::Memref2PointerOp>(
          allocOp, convertedType, allocated);
    } else {
      // The allocation functions take a size_t, which is as wide as a pointer
      // even where the index type is narrower, e.g. in a GPU module with a
      // 32-bit index.
      auto sizeType =
          rewriter.getIntegerType(getTypeConverter()->getPointerBitwidth(0));
      unsigned indexWidth = getTypeConverter()->getIndexTypeBitwidth();
      if (indexWidth < sizeType.getWidth())
        sizeBytes = LLVM::ZExtOp::create(rewriter, loc, sizeType, sizeBytes);
      else if (indexWidth > sizeType.getWidth())
        sizeBytes = LLVM::TruncOp::create(rewriter, loc, sizeType, sizeBytes);
      FailureOr<LLVM::LLVMFuncOp> mallocFunc =
          getTypeConverter()->getOptions().useGenericFunctions
              ? LLVM::lookupOrCreateGenericAllocFn(rewriter, module, sizeType)
              : LLVM::lookupOrCreateMallocFn(rewriter, module, sizeType);
      if (failed(mallocFunc))
        return failure();
      Value allocated =
          LLVM::CallOp::create(rewriter, loc, mallocFunc.value(), sizeBytes)
              .getResult();
      rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(allocOp, convertedType,
                                                   allocated);
    }
    return success();
  }
};

/// Pattern for lowering heap deallocations via free.
struct CDeallocOpLowering : public ConvertOpToLLVMPattern<memref::DeallocOp> {
public:
  using ConvertOpToLLVMPattern<memref::DeallocOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::DeallocOp deallocOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Operation *module = deallocOp->getParentWithTrait<OpTrait::SymbolTable>();
    if (auto F = lookupFunc(deallocOp, "free")) {
      Value casted = enzymexla::Pointer2MemrefOp::create(
          rewriter, deallocOp->getLoc(),
          MemRefType::get({-1}, rewriter.getI8Type()), adaptor.getMemref());
      rewriter.replaceOpWithNewOp<func::CallOp>(deallocOp, F, casted);
    } else {
      FailureOr<LLVM::LLVMFuncOp> freeFunc =
          getTypeConverter()->getOptions().useGenericFunctions
              ? LLVM::lookupOrCreateGenericFreeFn(rewriter, module)
              : LLVM::lookupOrCreateFreeFn(rewriter, module);
      if (failed(freeFunc))
        return failure();
      rewriter.replaceOpWithNewOp<LLVM::CallOp>(deallocOp, freeFunc.value(),
                                                adaptor.getMemref());
    }
    return success();
  }
};

/// Converts the given memref type into the LLVM type that can be used for a
/// global. The memref type must have all dimensions statically known. The
/// provided type converter is used to convert the elemental type.
static Type convertGlobalMemRefTypeToLLVM(MemRefType type,
                                          const TypeConverter &typeConverter) {
  if (!type.hasStaticShape() || !type.getLayout().isIdentity())
    return nullptr;

  Type convertedType = typeConverter.convertType(type.getElementType());
  if (!convertedType)
    return nullptr;

  for (int64_t size : llvm::reverse(type.getShape()))
    convertedType = LLVM::LLVMArrayType::get(convertedType, size);
  return convertedType;
}

/// Pattern for lowering global memref declarations.
struct GlobalOpLowering : public ConvertOpToLLVMPattern<memref::GlobalOp> {
public:
  using ConvertOpToLLVMPattern<memref::GlobalOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::GlobalOp globalOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemRefType originalType = globalOp.getType();
    if (!originalType.hasStaticShape() ||
        !originalType.getLayout().isIdentity()) {
      return rewriter.notifyMatchFailure(globalOp->getLoc(),
                                         "unsupported type");
    }

    Type convertedType =
        convertGlobalMemRefTypeToLLVM(originalType, *typeConverter);
    LLVM::Linkage linkage =
        globalOp.isPublic() ? LLVM::Linkage::External : LLVM::Linkage::Private;
    if (!convertedType) {
      return rewriter.notifyMatchFailure(globalOp->getLoc(),
                                         "failed to convert memref type");
    }

    Attribute initialValue = nullptr;
    if (!globalOp.isExternal() && !globalOp.isUninitialized()) {
      auto elementsAttr = cast<ElementsAttr>(*globalOp.getInitialValue());
      initialValue = elementsAttr;

      // For scalar memrefs, the global variable created is of the element type,
      // so unpack the elements attribute to extract the value.
      if (originalType.getRank() == 0)
        initialValue = elementsAttr.getSplatValue<Attribute>();
    }

    unsigned alignment = globalOp.getAlignment() ? *globalOp.getAlignment() : 0;
    bool dso_local = globalOp->getAttr("enzymexla.cuda_device") ||
                     globalOp->getAttr("enzymexla.cuda_constant");
    auto thread_local_ = LLVM::ThreadLocalMode::NotThreadLocal;
    unsigned addr = originalType.getMemorySpaceAsInt();
    auto newGlobal = rewriter.replaceOpWithNewOp<LLVM::GlobalOp>(
        globalOp, convertedType, globalOp.getConstant(), linkage,
        globalOp.getSymName(), initialValue, alignment, addr, dso_local,
        thread_local_);
    if (!globalOp.isExternal() && globalOp.isUninitialized()) {
      Block *block =
          rewriter.createBlock(&newGlobal.getInitializerRegion(),
                               newGlobal.getInitializerRegion().begin());
      rewriter.setInsertionPointToStart(block);
      Value undef =
          LLVM::UndefOp::create(rewriter, globalOp->getLoc(), convertedType);
      LLVM::ReturnOp::create(rewriter, globalOp->getLoc(), undef);
    }
    return success();
  }
};

/// Pattern for lowering operations taking the address of a global memref.
struct GetGlobalOpLowering
    : public ConvertOpToLLVMPattern<memref::GetGlobalOp> {
public:
  using ConvertOpToLLVMPattern<memref::GetGlobalOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::GetGlobalOp getGlobalOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemRefType originalType = getGlobalOp.getType();
    Type convertedType = getTypeConverter()->convertType(originalType);
    Value wholeAddress = LLVM::AddressOfOp::create(
        rewriter, getGlobalOp->getLoc(), convertedType, getGlobalOp.getName());

    rewriter.replaceOp(getGlobalOp, wholeAddress);
    return success();
  }
};

struct FillZeroOpLowering : public ConvertOpToLLVMPattern<enzyme::FillZeroOp> {
public:
  using ConvertOpToLLVMPattern<enzyme::FillZeroOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(enzyme::FillZeroOp fillZeroOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto memRefType = fillZeroOp.getMemref().getType();
    if (!memRefType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          fillZeroOp, "fill_zero for dynamic shapes not yet implemented");

    ImplicitLocOpBuilder builder(fillZeroOp.getLoc(), rewriter);
    auto zero = arith::ConstantOp::create(builder, builder.getI8IntegerAttr(0));
    Value ptr = enzymexla::Memref2PointerOp::create(
        builder, LLVM::LLVMPointerType::get(builder.getContext()),
        fillZeroOp.getMemref());
    int64_t byteSize =
        memRefType.getNumElements() * memRefType.getElementTypeBitWidth() / 8;
    auto size =
        arith::ConstantOp::create(builder, builder.getI64IntegerAttr(byteSize));
    rewriter.replaceOpWithNewOp<LLVM::MemsetOp>(fillZeroOp, ptr, zero, size,
                                                /*isVolatile=*/false);
    return success();
  }
};

/// Emits the address of the element at `indices` in the memref of type `type`
/// held as the bare pointer `base`. A memref with a static shape is addressed
/// through an offset linearized in the index type, and any other memref
/// through one GEP index per dimension. Returns null if `type` is not
/// supported.
static Value getElementAddress(ConversionPatternRewriter &rewriter,
                               const LLVMTypeConverter &converter, Location loc,
                               MemRefType type, Value base,
                               ArrayRef<OpFoldResult> indices) {
  auto elTy = convertMemrefElementTypeForLLVMPointer(type, converter);
  if (!elTy)
    return nullptr;

  auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext(),
                                          type.getMemorySpaceAsInt());

  if (!type.hasStaticShape() || type.getRank() == 0) {
    SmallVector<LLVM::GEPArg> args;
    for (OpFoldResult index : indices) {
      if (auto attr = dyn_cast<Attribute>(index))
        args.push_back(cast<IntegerAttr>(attr).getInt());
      else
        args.push_back(cast<Value>(index));
    }
    return LLVM::GEPOp::create(rewriter, loc, ptrTy, elTy, base, args);
  }

  Value offset;
  int64_t constantOffset = 0;
  int64_t stride = 1;
  for (int64_t dim = indices.size() - 1; dim >= 0; --dim) {
    OpFoldResult index = indices[dim];
    if (auto attr = dyn_cast<Attribute>(index)) {
      constantOffset += cast<IntegerAttr>(attr).getInt() * stride;
    } else {
      auto value = cast<Value>(index);
      if (stride != 1) {
        Value strideVal =
            LLVM::ConstantOp::create(rewriter, loc, value.getType(),
                                     enzyme::makeAttr(value.getType(), stride));
        value = LLVM::MulOp::create(rewriter, loc, value, strideVal,
                                    LLVM::IntegerOverflowFlags::nsw);
      }
      offset = !offset ? value
                       : LLVM::AddOp::create(rewriter, loc, value, offset,
                                             LLVM::IntegerOverflowFlags::nsw);
    }
    stride *= type.getDimSize(dim);
  }

  Type scalarTy = converter.convertType(type.getElementType());
  if (!scalarTy)
    return nullptr;

  if (!offset && llvm::isInt<32>(constantOffset))
    return LLVM::GEPOp::create(rewriter, loc, ptrTy, scalarTy, base,
                               LLVM::GEPArg(constantOffset));
  if (!offset || constantOffset != 0) {
    Type offsetTy = offset ? offset.getType() : converter.getIndexType();
    Value constantVal = LLVM::ConstantOp::create(
        rewriter, loc, offsetTy, enzyme::makeAttr(offsetTy, constantOffset));
    offset = !offset ? constantVal
                     : LLVM::AddOp::create(rewriter, loc, offset, constantVal,
                                           LLVM::IntegerOverflowFlags::nsw);
  }
  return LLVM::GEPOp::create(rewriter, loc, ptrTy, scalarTy, base,
                             LLVM::GEPArg(offset));
}

/// Base class for patterns lowering memory access operations.
template <typename OpTy>
struct CLoadStoreOpLowering : public ConvertOpToLLVMPattern<OpTy> {
protected:
  using ConvertOpToLLVMPattern<OpTy>::ConvertOpToLLVMPattern;

  /// Emits the IR that computes the address of the memory being accessed.
  Value getAddress(OpTy op,
                   typename ConvertOpToLLVMPattern<OpTy>::OpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const {
    MemRefType originalType = op.getMemRefType();
    if (!isa_and_nonnull<LLVM::LLVMPointerType>(
            this->getTypeConverter()->convertType(originalType))) {
      (void)rewriter.notifyMatchFailure(op, "unsupported memref type");
      return nullptr;
    }

    Value address = getElementAddress(
        rewriter, *this->getTypeConverter(), op.getLoc(), originalType,
        adaptor.getMemref(), SmallVector<OpFoldResult>(adaptor.getIndices()));
    if (!address)
      (void)rewriter.notifyMatchFailure(op, "unsupported memref type");
    return address;
  }
};

/// Pattern for lowering a memref.subview to a GEP that offsets the base
/// bare pointer by the subview's offsets. Sizes and strides need no codegen
/// here: they only constrain what later ops may legally do with the result,
/// which -- being itself just a bare pointer -- carries no shape of its own.
struct CSubViewOpLowering : public ConvertOpToLLVMPattern<memref::SubViewOp> {
  using ConvertOpToLLVMPattern<memref::SubViewOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::SubViewOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa_and_nonnull<LLVM::LLVMPointerType>(
            getTypeConverter()->convertType(op.getType())))
      return rewriter.notifyMatchFailure(op, "unsupported result memref type");

    Value address = getElementAddress(
        rewriter, *getTypeConverter(), op.getLoc(), op.getSourceType(),
        adaptor.getSource(),
        getMixedValues(op.getStaticOffsets(), adaptor.getOffsets(), rewriter));
    if (!address)
      return rewriter.notifyMatchFailure(op, "unsupported source memref type");
    rewriter.replaceOp(op, address);
    return success();
  }
};

/// Pattern for lowering a memory load.
struct CLoadOpLowering : public CLoadStoreOpLowering<memref::LoadOp> {
public:
  using CLoadStoreOpLowering<memref::LoadOp>::CLoadStoreOpLowering;

  LogicalResult
  matchAndRewrite(memref::LoadOp loadOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value address = getAddress(loadOp, adaptor, rewriter);
    if (!address)
      return failure();

    // The access carries the alignment the original llvm access promised;
    // without it the load is emitted at the element type's ABI alignment,
    // which may promise more than the pointer holds.
    unsigned alignment = loadOp.getAlignment().value_or(0);
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
        loadOp,
        typeConverter->convertType(loadOp.getMemRefType().getElementType()),
        address, alignment);
    return success();
  }
};

/// Try to match the kind of a memref.atomic_rmw to determine whether to use a
/// lowering to llvm.atomicrmw or fallback to llvm.cmpxchg.
static std::optional<LLVM::AtomicBinOp>
matchSimpleAtomicOp(arith::AtomicRMWKind atomicKind) {
  switch (atomicKind) {
  case arith::AtomicRMWKind::addf:
    return LLVM::AtomicBinOp::fadd;
  case arith::AtomicRMWKind::addi:
    return LLVM::AtomicBinOp::add;
  case arith::AtomicRMWKind::assign:
    return LLVM::AtomicBinOp::xchg;
  case arith::AtomicRMWKind::maximumf:
    return LLVM::AtomicBinOp::fmax;
  case arith::AtomicRMWKind::maxs:
    return LLVM::AtomicBinOp::max;
  case arith::AtomicRMWKind::maxu:
    return LLVM::AtomicBinOp::umax;
  case arith::AtomicRMWKind::minimumf:
    return LLVM::AtomicBinOp::fmin;
  case arith::AtomicRMWKind::mins:
    return LLVM::AtomicBinOp::min;
  case arith::AtomicRMWKind::minu:
    return LLVM::AtomicBinOp::umin;
  case arith::AtomicRMWKind::ori:
    return LLVM::AtomicBinOp::_or;
  case arith::AtomicRMWKind::andi:
    return LLVM::AtomicBinOp::_and;
  default:
    return std::nullopt;
  }
  llvm_unreachable("Invalid AtomicRMWKind");
}

LLVM::AtomicOrdering convertAtomicOrdering(enzyme::Ordering ordering) {
  switch (ordering) {
  case mlir::enzyme::Ordering::not_atomic:
    return LLVM::AtomicOrdering::not_atomic;
  case mlir::enzyme::Ordering::unordered:
    return LLVM::AtomicOrdering::unordered;
  case mlir::enzyme::Ordering::monotonic:
    return LLVM::AtomicOrdering::monotonic;
  case mlir::enzyme::Ordering::acquire:
    return LLVM::AtomicOrdering::acquire;
  case mlir::enzyme::Ordering::release:
    return LLVM::AtomicOrdering::release;
  case mlir::enzyme::Ordering::acq_rel:
    return LLVM::AtomicOrdering::acq_rel;
  case mlir::enzyme::Ordering::seq_cst:
    return LLVM::AtomicOrdering::seq_cst;
  }
  llvm_unreachable("Invalid Ordering");
}

struct CAtomicRMWOpLowering : public CLoadStoreOpLowering<memref::AtomicRMWOp> {
  using CLoadStoreOpLowering<memref::AtomicRMWOp>::CLoadStoreOpLowering;

  LogicalResult
  matchAndRewrite(memref::AtomicRMWOp atomicOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto maybeKind = matchSimpleAtomicOp(atomicOp.getKind());
    if (!maybeKind)
      return failure();
    auto dataPtr = getAddress(atomicOp, adaptor, rewriter);
    if (!dataPtr)
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::AtomicRMWOp>(
        atomicOp, *maybeKind, dataPtr, adaptor.getValue(),
        LLVM::AtomicOrdering::acq_rel);
    return success();
  }
};

struct CEnzymeAtomicRMWOpLowering
    : public CLoadStoreOpLowering<enzyme::AtomicRMWOp> {
  using CLoadStoreOpLowering<enzyme::AtomicRMWOp>::CLoadStoreOpLowering;

  LogicalResult
  matchAndRewrite(enzyme::AtomicRMWOp atomicOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto maybeKind = matchSimpleAtomicOp(atomicOp.getKind());
    if (!maybeKind)
      return failure();
    auto dataPtr = getAddress(atomicOp, adaptor, rewriter);
    if (!dataPtr)
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::AtomicRMWOp>(
        atomicOp, *maybeKind, dataPtr, adaptor.getValue(),
        convertAtomicOrdering(atomicOp.getOrdering()),
        /*syncscope=*/StringRef(), atomicOp.getAlignment().value_or(0),
        /*isVolatile=*/false, atomicOp.getIgnoreDenormalMode());
    return success();
  }
};

/// Pattern for lowering a memory store.
struct CStoreOpLowering : public CLoadStoreOpLowering<memref::StoreOp> {
public:
  using CLoadStoreOpLowering<memref::StoreOp>::CLoadStoreOpLowering;

  LogicalResult
  matchAndRewrite(memref::StoreOp storeOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value address = getAddress(storeOp, adaptor, rewriter);
    if (!address)
      return failure();

    // See CLoadOpLowering: keep the alignment the original access promised.
    unsigned alignment = storeOp.getAlignment().value_or(0);
    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(storeOp, adaptor.getValue(),
                                               address, alignment);
    return success();
  }
};

struct CMemcpyOpLowering : public CLoadStoreOpLowering<enzymexla::MemcpyOp> {
public:
  StringRef backend;

  CMemcpyOpLowering(LLVMTypeConverter &typeConverter, StringRef backend)
      : CLoadStoreOpLowering<enzymexla::MemcpyOp>(typeConverter),
        backend(backend) {}

  LogicalResult
  matchAndRewrite(enzymexla::MemcpyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    MemRefType dstType = op.getTarget().getType();
    auto convertedDstType = dyn_cast_or_null<LLVM::LLVMPointerType>(
        this->getTypeConverter()->convertType(dstType));
    if (!convertedDstType) {
      (void)rewriter.notifyMatchFailure(loc, "unsupported memref type");
      return failure();
    }

    MemRefType srcType = op.getSource().getType();
    auto convertedSrcType = dyn_cast_or_null<LLVM::LLVMPointerType>(
        this->getTypeConverter()->convertType(srcType));
    if (!convertedSrcType) {
      (void)rewriter.notifyMatchFailure(loc, "unsupported memref type");
      return failure();
    }
    auto elTyDst = convertMemrefElementTypeForLLVMPointer(
        dstType, *this->getTypeConverter());
    auto elTySrc = convertMemrefElementTypeForLLVMPointer(
        srcType, *this->getTypeConverter());
    if (!elTyDst) {
      (void)rewriter.notifyMatchFailure(loc, "unsupported memref type");
      return failure();
    }
    if (!elTySrc) {
      (void)rewriter.notifyMatchFailure(loc, "unsupported memref type");
      return failure();
    }

    Value dst = adaptor.getTarget();
    Value src = adaptor.getSource();

    Value size = adaptor.getSize();

    if (dstType.getMemorySpaceAsInt() == 0 &&
        srcType.getMemorySpaceAsInt() == 0) {
      LLVM::MemcpyOp::create(rewriter, op.getLoc(), dst, src, size, false);
      rewriter.eraseOp(op);
      return success();
    }
    if (backend == "cpu") {
      dst = LLVM::AddrSpaceCastOp::create(
          rewriter, op.getLoc(), LLVM::LLVMPointerType::get(op.getContext()),
          dst);
      src = LLVM::AddrSpaceCastOp::create(
          rewriter, op.getLoc(), LLVM::LLVMPointerType::get(op.getContext()),
          src);
      LLVM::MemcpyOp::create(rewriter, op.getLoc(), dst, src, size, false);
      rewriter.eraseOp(op);
      return success();
    }

    int direction = 0;
    if (dstType.getMemorySpaceAsInt() == 0 &&
        srcType.getMemorySpaceAsInt() == 0) {
      direction = 0;
    } else if (dstType.getMemorySpaceAsInt() == 1 &&
               srcType.getMemorySpaceAsInt() == 0) {
      direction = 1;
    } else if (dstType.getMemorySpaceAsInt() == 0 &&
               srcType.getMemorySpaceAsInt() == 1) {
      direction = 2;
    } else if (dstType.getMemorySpaceAsInt() == 1 &&
               srcType.getMemorySpaceAsInt() == 1) {
      direction = 3;
    } else {
      return failure();
    }

    auto moduleOp = op->getParentOfType<ModuleOp>();

    auto ptrty = LLVM::LLVMPointerType::get(op.getContext());

    auto i32 = rewriter.getIntegerType(32);

    std::string memcpyFuncName;

    bool xla = backend.starts_with("xla");

    if (xla) {
      memcpyFuncName = "reactantXLAMemcpy";
    } else if (backend == "cuda") {
      memcpyFuncName = "cudaMemcpy";
    } else if (backend == "rocm") {
      memcpyFuncName = "hipMemcpy";
    }

    SmallVector<Type> tys = {ptrty, ptrty, size.getType(),
                             rewriter.getIntegerType(32)};
    if (backend.starts_with("xla")) {
      tys.insert(tys.begin(), ptrty);
    }

    auto memcpyFn = LLVM::lookupOrCreateFn(
        rewriter, moduleOp, memcpyFuncName, tys,
        xla ? (mlir::Type)LLVM::LLVMVoidType::get(rewriter.getContext())
            : (mlir::Type)i32);
    if (failed(memcpyFn)) {
      return failure();
    }

    SmallVector<Value> args = {dst, src, size,
                               LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                                        tys[3 + xla],
                                                        direction)};
    for (int i = 0; i < 2; i++)
      if (args[i].getType() != tys[i])
        args[i] = LLVM::AddrSpaceCastOp::create(rewriter, op.getLoc(),
                                                tys[i + xla], args[i]);

    if (backend.starts_with("xla")) {
      auto xdata = insertXLAInitDeinit(moduleOp, backend, rewriter);
      args.insert(args.begin(), xdata);
    }

    LLVM::CallOp::create(rewriter, op.getLoc(), memcpyFn.value(), args);
    rewriter.eraseOp(op);
    return success();
  }
};

struct CMemsetOpLowering : public CLoadStoreOpLowering<enzymexla::MemsetOp> {
public:
  StringRef backend;

  CMemsetOpLowering(LLVMTypeConverter &typeConverter, StringRef backend)
      : CLoadStoreOpLowering<enzymexla::MemsetOp>(typeConverter),
        backend(backend) {}

  LogicalResult
  matchAndRewrite(enzymexla::MemsetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    MemRefType dstType = op.getTarget().getType();
    auto convertedDstType = dyn_cast_or_null<LLVM::LLVMPointerType>(
        this->getTypeConverter()->convertType(dstType));
    if (!convertedDstType) {
      (void)rewriter.notifyMatchFailure(loc, "unsupported memref type");
      return failure();
    }

    Value dst = adaptor.getTarget();
    Value value = adaptor.getValue();
    Value count = adaptor.getCount();

    auto i8 = rewriter.getIntegerType(8);
    Value truncatedValue = value;
    if (value.getType() != i8) {
      truncatedValue = LLVM::TruncOp::create(rewriter, loc, i8, value);
    }

    if (dstType.getMemorySpaceAsInt() == 0) {
      // CPU / Host memory
      LLVM::MemsetOp::create(rewriter, loc, dst, truncatedValue, count, false);
      rewriter.eraseOp(op);
      return success();
    }

    if (backend == "cpu") {
      dst = LLVM::AddrSpaceCastOp::create(
          rewriter, loc, LLVM::LLVMPointerType::get(op.getContext()), dst);
      LLVM::MemsetOp::create(rewriter, loc, dst, truncatedValue, count, false);
      rewriter.eraseOp(op);
      return success();
    }

    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto ptrty = LLVM::LLVMPointerType::get(op.getContext());
    auto i32 = rewriter.getIntegerType(32);

    std::string memsetFuncName;
    bool xla = backend.starts_with("xla");

    if (xla) {
      auto i64 = rewriter.getIntegerType(64);

      // 1. Malloc host buffer of size 'count'
      Value countI64 = count;
      if (count.getType() != i64) {
        countI64 = LLVM::ZExtOp::create(rewriter, loc, i64, count);
      }

      auto mallocFunc = LLVM::lookupOrCreateMallocFn(rewriter, moduleOp, i64);
      if (failed(mallocFunc))
        return failure();

      Value hostPtr =
          LLVM::CallOp::create(rewriter, loc, mallocFunc.value(), countI64)
              ->getResult(0);

      // 2. Memset host buffer
      LLVM::MemsetOp::create(rewriter, loc, hostPtr, truncatedValue, countI64,
                             false);

      // 3. reactantXLAMemcpy from host to device
      SmallVector<Type> memcpyTys = {ptrty, ptrty, countI64.getType(), i32};
      memcpyTys.insert(memcpyTys.begin(), ptrty); // for xdata

      auto memcpyFn = LLVM::lookupOrCreateFn(
          rewriter, moduleOp, "reactantXLAMemcpy", memcpyTys,
          LLVM::LLVMVoidType::get(rewriter.getContext()));
      if (failed(memcpyFn)) {
        return failure();
      }

      auto xdata = insertXLAInitDeinit(moduleOp, backend, rewriter);

      Value directionConst =
          LLVM::ConstantOp::create(rewriter, loc, i32, 1); // HostToDevice

      Value flatDst = dst;
      if (dst.getType() != ptrty)
        flatDst = LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrty, dst);

      SmallVector<Value> memcpyArgs = {xdata, flatDst, hostPtr, countI64,
                                       directionConst};
      LLVM::CallOp::create(rewriter, loc, memcpyFn.value(), memcpyArgs);

      // 4. Free host buffer
      auto freeFunc = LLVM::lookupOrCreateFreeFn(rewriter, moduleOp);
      if (failed(freeFunc))
        return failure();

      LLVM::CallOp::create(rewriter, loc, freeFunc.value(), hostPtr);

      rewriter.eraseOp(op);
      return success();
    }

    if (backend == "cuda") {
      memsetFuncName = "cudaMemset";
    } else if (backend == "rocm") {
      memsetFuncName = "hipMemset";
    } else {
      return failure(); // Unknown backend
    }

    SmallVector<Type> tys = {ptrty, value.getType(), count.getType()};

    auto memsetFn = LLVM::lookupOrCreateFn(rewriter, moduleOp, memsetFuncName,
                                           tys, (mlir::Type)i32);
    if (failed(memsetFn)) {
      return failure();
    }

    SmallVector<Value> args = {dst, value, count};
    if (args[0].getType() != tys[0])
      args[0] = LLVM::AddrSpaceCastOp::create(rewriter, loc, tys[0], args[0]);

    LLVM::CallOp::create(rewriter, loc, memsetFn.value(), args);
    rewriter.eraseOp(op);
    return success();
  }
};

struct CMemcpy2DOpLowering
    : public CLoadStoreOpLowering<enzymexla::Memcpy2DOp> {
public:
  StringRef backend;

  CMemcpy2DOpLowering(LLVMTypeConverter &typeConverter, StringRef backend)
      : CLoadStoreOpLowering<enzymexla::Memcpy2DOp>(typeConverter),
        backend(backend) {}

  LogicalResult
  matchAndRewrite(enzymexla::Memcpy2DOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    MemRefType dstType = op.getTarget().getType();
    auto convertedDstType = dyn_cast_or_null<LLVM::LLVMPointerType>(
        this->getTypeConverter()->convertType(dstType));
    if (!convertedDstType) {
      (void)rewriter.notifyMatchFailure(loc, "unsupported memref type");
      return failure();
    }

    MemRefType srcType = op.getSource().getType();
    auto convertedSrcType = dyn_cast_or_null<LLVM::LLVMPointerType>(
        this->getTypeConverter()->convertType(srcType));
    if (!convertedSrcType) {
      (void)rewriter.notifyMatchFailure(loc, "unsupported memref type");
      return failure();
    }

    Value dst = adaptor.getTarget();
    Value dpitch = adaptor.getDpitch();
    Value src = adaptor.getSource();
    Value spitch = adaptor.getSpitch();
    Value width = adaptor.getWidth();
    Value height = adaptor.getHeight();

    int direction = 0;
    if (dstType.getMemorySpaceAsInt() == 0 &&
        srcType.getMemorySpaceAsInt() == 0) {
      direction = 0;
    } else if (dstType.getMemorySpaceAsInt() == 1 &&
               srcType.getMemorySpaceAsInt() == 0) {
      direction = 1;
    } else if (dstType.getMemorySpaceAsInt() == 0 &&
               srcType.getMemorySpaceAsInt() == 1) {
      direction = 2;
    } else if (dstType.getMemorySpaceAsInt() == 1 &&
               srcType.getMemorySpaceAsInt() == 1) {
      direction = 3;
    } else {
      return failure();
    }

    if (backend == "cpu") {
      auto *currentBlock = rewriter.getInsertionBlock();
      auto *remainingOpsBlock =
          rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());

      Type ivTy = height.getType();
      Block *loopHeader =
          rewriter.createBlock(remainingOpsBlock, {ivTy}, {loc});
      Block *loopBody = rewriter.createBlock(remainingOpsBlock);
      Block *loopLatch = rewriter.createBlock(remainingOpsBlock);

      rewriter.setInsertionPointToEnd(currentBlock);
      Value zero = LLVM::ConstantOp::create(rewriter, loc, ivTy,
                                            rewriter.getIntegerAttr(ivTy, 0));
      LLVM::BrOp::create(rewriter, loc, ValueRange{zero}, loopHeader);

      Value iv = loopHeader->getArgument(0);
      rewriter.setInsertionPointToEnd(loopHeader);
      Value cmp = LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::slt,
                                       iv, height);
      LLVM::CondBrOp::create(rewriter, loc, cmp, loopBody, remainingOpsBlock);

      rewriter.setInsertionPointToEnd(loopBody);

      auto ptrty = LLVM::LLVMPointerType::get(op.getContext());
      auto i8 = rewriter.getIntegerType(8);

      Value flatDst = LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrty, dst);
      Value flatSrc = LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrty, src);

      Value dstOff = LLVM::MulOp::create(rewriter, loc, iv, dpitch);
      Value srcOff = LLVM::MulOp::create(rewriter, loc, iv, spitch);

      Value dstPtr = LLVM::GEPOp::create(rewriter, loc, ptrty, i8, flatDst,
                                         ValueRange{dstOff});
      Value srcPtr = LLVM::GEPOp::create(rewriter, loc, ptrty, i8, flatSrc,
                                         ValueRange{srcOff});

      LLVM::MemcpyOp::create(rewriter, loc, dstPtr, srcPtr, width, false);

      LLVM::BrOp::create(rewriter, loc, ValueRange(), loopLatch);

      rewriter.setInsertionPointToEnd(loopLatch);
      Value one = LLVM::ConstantOp::create(rewriter, loc, ivTy,
                                           rewriter.getIntegerAttr(ivTy, 1));
      Value nextIv = LLVM::AddOp::create(rewriter, loc, iv, one);
      LLVM::BrOp::create(rewriter, loc, ValueRange{nextIv}, loopHeader);

      rewriter.setInsertionPointToStart(remainingOpsBlock);
      rewriter.eraseOp(op);
      return success();
    }

    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto ptrty = LLVM::LLVMPointerType::get(op.getContext());
    auto i32 = rewriter.getIntegerType(32);

    std::string memcpy2DFuncName;
    bool xla = backend.starts_with("xla");

    if (xla) {
      SmallVector<Type> tys = {ptrty, ptrty, width.getType(), i32};
      tys.insert(tys.begin(), ptrty); // for xdata

      auto memcpyFn = LLVM::lookupOrCreateFn(
          rewriter, moduleOp, "reactantXLAMemcpy", tys,
          LLVM::LLVMVoidType::get(rewriter.getContext()));
      if (failed(memcpyFn)) {
        return failure();
      }

      auto *currentBlock = rewriter.getInsertionBlock();
      auto *remainingOpsBlock =
          rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());

      Type ivTy = height.getType();
      Block *loopHeader =
          rewriter.createBlock(remainingOpsBlock, {ivTy}, {loc});
      Block *loopBody = rewriter.createBlock(remainingOpsBlock);
      Block *loopLatch = rewriter.createBlock(remainingOpsBlock);

      rewriter.setInsertionPointToEnd(currentBlock);
      Value zero = LLVM::ConstantOp::create(rewriter, loc, ivTy,
                                            rewriter.getIntegerAttr(ivTy, 0));

      auto xdata = insertXLAInitDeinit(moduleOp, backend, rewriter);

      LLVM::BrOp::create(rewriter, loc, ValueRange{zero}, loopHeader);

      Value iv = loopHeader->getArgument(0);
      rewriter.setInsertionPointToEnd(loopHeader);
      Value cmp = LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::slt,
                                       iv, height);
      LLVM::CondBrOp::create(rewriter, loc, cmp, loopBody, remainingOpsBlock);

      rewriter.setInsertionPointToEnd(loopBody);

      auto i8 = rewriter.getIntegerType(8);

      Value flatDst = LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrty, dst);
      Value flatSrc = LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrty, src);

      Value dstOff = LLVM::MulOp::create(rewriter, loc, iv, dpitch);
      Value srcOff = LLVM::MulOp::create(rewriter, loc, iv, spitch);

      Value dstPtr = LLVM::GEPOp::create(rewriter, loc, ptrty, i8, flatDst,
                                         ValueRange{dstOff});
      Value srcPtr = LLVM::GEPOp::create(rewriter, loc, ptrty, i8, flatSrc,
                                         ValueRange{srcOff});

      Value directionConst =
          LLVM::ConstantOp::create(rewriter, loc, i32, direction);

      SmallVector<Value> args = {xdata, dstPtr, srcPtr, width, directionConst};
      LLVM::CallOp::create(rewriter, loc, memcpyFn.value(), args);

      LLVM::BrOp::create(rewriter, loc, ValueRange(), loopLatch);

      rewriter.setInsertionPointToEnd(loopLatch);
      Value one = LLVM::ConstantOp::create(rewriter, loc, ivTy,
                                           rewriter.getIntegerAttr(ivTy, 1));
      Value nextIv = LLVM::AddOp::create(rewriter, loc, iv, one);
      LLVM::BrOp::create(rewriter, loc, ValueRange{nextIv}, loopHeader);

      rewriter.setInsertionPointToStart(remainingOpsBlock);
      rewriter.eraseOp(op);
      return success();
    }

    if (backend == "cuda") {
      memcpy2DFuncName = "cudaMemcpy2D";
    } else if (backend == "rocm") {
      memcpy2DFuncName = "hipMemcpy2D";
    }

    SmallVector<Type> tys = {
        ptrty,           dpitch.getType(), ptrty, spitch.getType(),
        width.getType(), height.getType(), i32};

    auto memcpy2DFn =
        LLVM::lookupOrCreateFn(rewriter, moduleOp, memcpy2DFuncName, tys, i32);
    if (failed(memcpy2DFn)) {
      return failure();
    }

    SmallVector<Value> args = {
        dst,
        dpitch,
        src,
        spitch,
        width,
        height,
        LLVM::ConstantOp::create(rewriter, loc, i32, direction)};

    for (int i : {0, 2})
      if (args[i].getType() != tys[i])
        args[i] = LLVM::AddrSpaceCastOp::create(rewriter, loc, tys[i], args[i]);

    LLVM::CallOp::create(rewriter, loc, memcpy2DFn.value(), args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

/// Only retain those attributes that are not constructed by
/// `LLVMFuncOp::build`. If `filterArgAttrs` is set, also filter out argument
/// attributes.
static void filterFuncAttributes(func::FuncOp func, bool filterArgAndResAttrs,
                                 SmallVectorImpl<NamedAttribute> &result) {
  for (const NamedAttribute &attr : func->getAttrs()) {
    if (attr.getName() == SymbolTable::getSymbolAttrName() ||
        attr.getName() == func.getFunctionTypeAttrName() ||
        attr.getName() == "func.varargs" ||
        (filterArgAndResAttrs &&
         (attr.getName() == func.getArgAttrsAttrName() ||
          attr.getName() == func.getResAttrsAttrName())))
      continue;
    result.push_back(attr);
  }
}

static constexpr llvm::StringLiteral kLLVMLinkageAttrName = "llvm.linkage";
static constexpr llvm::StringLiteral kLLVMCConvAttrName = "llvm.cconv";

/// Convert function argument, operation and result attributes to the LLVM
/// dialect. This identifies attributes known to contain types and converts
/// those types using the converter provided. This also accounts for the calling
/// convention of packing multiple values returned from a function into an
/// anonymous struct. Adapted from upstream MLIR.
static SmallVector<NamedAttribute> convertFuncAttributes(
    func::FuncOp funcOp, const TypeConverter &typeConverter,
    const TypeConverter::SignatureConversion &signatureConversion,
    OpBuilder &rewriter) {
  // Propagate argument/result attributes to all converted arguments/result
  // obtained after converting a given original argument/result.
  SmallVector<NamedAttribute> attributes;
  filterFuncAttributes(funcOp, /*filterArgAndResAttrs=*/true, attributes);
  if (ArrayAttr resAttrDicts = funcOp.getAllResultAttrs()) {
    assert(!resAttrDicts.empty() && "expected array to be non-empty");
    auto newResAttrDicts =
        (funcOp.getNumResults() == 1)
            ? resAttrDicts
            : rewriter.getArrayAttr(rewriter.getDictionaryAttr({}));
    attributes.push_back(
        rewriter.getNamedAttr(funcOp.getResAttrsAttrName(), newResAttrDicts));
  }
  if (ArrayAttr argAttrDicts = funcOp.getAllArgAttrs()) {
    SmallVector<Attribute> newArgAttrs(funcOp.getNumArguments());
    for (unsigned i = 0, e = funcOp.getNumArguments(); i < e; ++i) {
      // Some LLVM IR attribute have a type attached to them. During FuncOp ->
      // LLVMFuncOp conversion these types may have changed. Account for that
      // change by converting attributes' types as well.
      SmallVector<NamedAttribute, 4> convertedAttrs;
      auto attrsDict = cast<DictionaryAttr>(argAttrDicts[i]);
      convertedAttrs.reserve(attrsDict.size());
      for (const NamedAttribute &attr : attrsDict) {
        const auto convert = [&](const NamedAttribute &attr) {
          return TypeAttr::get(typeConverter.convertType(
              cast<TypeAttr>(attr.getValue()).getValue()));
        };
        if (attr.getName().getValue() ==
            LLVM::LLVMDialect::getByValAttrName()) {
          convertedAttrs.push_back(rewriter.getNamedAttr(
              LLVM::LLVMDialect::getByValAttrName(), convert(attr)));
        } else if (attr.getName().getValue() ==
                   LLVM::LLVMDialect::getByRefAttrName()) {
          convertedAttrs.push_back(rewriter.getNamedAttr(
              LLVM::LLVMDialect::getByRefAttrName(), convert(attr)));
        } else if (attr.getName().getValue() ==
                   LLVM::LLVMDialect::getStructRetAttrName()) {
          convertedAttrs.push_back(rewriter.getNamedAttr(
              LLVM::LLVMDialect::getStructRetAttrName(), convert(attr)));
        } else if (attr.getName().getValue() ==
                   LLVM::LLVMDialect::getInAllocaAttrName()) {
          convertedAttrs.push_back(rewriter.getNamedAttr(
              LLVM::LLVMDialect::getInAllocaAttrName(), convert(attr)));
        } else {
          convertedAttrs.push_back(attr);
        }
      }
      auto mapping = signatureConversion.getInputMapping(i);
      assert(mapping && "unexpected deletion of function argument");
      for (size_t j = 0; j < mapping->size; ++j)
        newArgAttrs[mapping->inputNo + j] =
            DictionaryAttr::get(rewriter.getContext(), convertedAttrs);
    }
    attributes.push_back(rewriter.getNamedAttr(
        funcOp.getArgAttrsAttrName(), rewriter.getArrayAttr(newArgAttrs)));
  }
  for (const auto &pair : llvm::enumerate(attributes)) {
    if (pair.value().getName() == "linkage") {
      attributes.erase(attributes.begin() + pair.index());
      break;
    }
  }
  for (const auto &pair : llvm::enumerate(attributes)) {
    if (pair.value().getName() == "CConv") {
      attributes.erase(attributes.begin() + pair.index());
      break;
    }
  }

  return attributes;
}

/// Returns the LLVM dialect type suitable for constructing the LLVM function
/// type that has the same results as the given type. If multiple results are to
/// be returned, packs them into an anonymous LLVM dialect structure type.
static Type
convertAndPackFunctionResultType(FunctionType type,
                                 const TypeConverter &typeConverter) {
  SmallVector<Type> convertedResultTypes;
  if (failed(
          typeConverter.convertTypes(type.getResults(), convertedResultTypes)))
    return nullptr;

  if (convertedResultTypes.empty())
    return LLVM::LLVMVoidType::get(type.getContext());
  if (convertedResultTypes.size() == 1)
    return convertedResultTypes[0];
  return LLVM::LLVMStructType::getLiteral(type.getContext(),
                                          convertedResultTypes);
}

/// Attempts to convert the function type representing the signature of the
/// given function to the LLVM dialect equivalent type. On success, returns the
/// converted type and the signature conversion object that can be used to
/// update the arguments of the function's entry block.
template <typename FuncOpType>
static std::optional<
    std::pair<LLVM::LLVMFunctionType, TypeConverter::SignatureConversion>>
convertFunctionType(FuncOpType funcOp, const TypeConverter &typeConverter) {
  TypeConverter::SignatureConversion signatureConversion(
      funcOp.getNumArguments());
  for (const auto &[index, type] : llvm::enumerate(funcOp.getArgumentTypes())) {
    Type converted = typeConverter.convertType(type);
    if (!converted)
      return std::nullopt;

    signatureConversion.addInputs(index, converted);
  }

  Type resultType =
      convertAndPackFunctionResultType(funcOp.getFunctionType(), typeConverter);
  if (!resultType)
    return std::nullopt;

  auto varargsAttr = funcOp->template getAttrOfType<BoolAttr>("func.varargs");
  auto convertedType = LLVM::LLVMFunctionType::get(
      resultType, signatureConversion.getConvertedTypes(),
      varargsAttr && varargsAttr.getValue());

  return std::make_pair(convertedType, signatureConversion);
}

static constexpr const char *kGpuBinaryStorageSuffix = "_gpubin_cst";
static constexpr const char *kGpuModuleCtorSuffix = "_gpubin_ctor";
static constexpr const char *kGpuModuleDtorSuffix = "_gpubin_dtor";

// Generates an LLVM IR dialect global that contains the name of the given
// kernel function as a C string, and returns a pointer to its beginning.
// The code is essentially:
//
// llvm.global constant @kernel_name("function_name\00")
// func(...) {
//   %0 = llvm.addressof @kernel_name
//   %1 = llvm.constant (0 : index)
//   %2 = llvm.getelementptr %0[%1, %1] : !llvm<"i8*">
// }
static Value generateKernelNameConstant(StringRef moduleName, StringRef name,
                                        Location loc, OpBuilder &builder) {
  // Make sure the trailing zero is included in the constant.
  std::vector<char> kernelName(name.begin(), name.end());
  kernelName.push_back('\0');

  std::string globalName =
      std::string(llvm::formatv("{0}_{1}_kernel_name", moduleName, name));
  return LLVM::createGlobalString(
      loc, builder, globalName, StringRef(kernelName.data(), kernelName.size()),
      LLVM::Linkage::Internal);
}

static std::string getFuncStubName(StringRef moduleName, StringRef name) {
  return std::string(
      llvm::formatv("__polygeist_{0}_{1}_device_stub", moduleName, name));
};

static std::string getFuncGlobalName(StringRef moduleName, StringRef name) {
  return std::string(
      llvm::formatv("__polygeist_{0}_{1}_fun_ptr", moduleName, name));
}

// The host-side pointer a kernel is registered under, and which every symbolic
// reference to that kernel must lower to. Clang emits a device stub for each
// __global__ function and that stub is the address user code can take, so bind
// it when it exists; kernels outlined from parallel regions have no stub of
// their own and fall back to a synthetic one.
static std::string getHostStubName(Operation *symbolTableOp,
                                   StringRef moduleName, gpu::GPUFuncOp f) {
  if (auto hs = f->getAttrOfType<StringAttr>("polygeist.host_symbol")) {
    Operation *sym = SymbolTable::lookupSymbolIn(symbolTableOp, hs);
    if (isa_and_nonnull<FunctionOpInterface>(sym))
      return hs.getValue().str();
  }
  return getFuncStubName(moduleName, f.getName());
}

// Conversion moves kernels out of their modules as it runs, so the stub each
// kernel registers under is decided once, before conversion starts, and every
// consumer reads the same answer regardless of pattern order.
using HostStubNames = std::shared_ptr<llvm::StringMap<std::string>>;

static std::string hostStubKey(StringRef moduleName, StringRef kernelName) {
  return (moduleName + "::" + kernelName).str();
}

static std::string lookupHostStubName(const HostStubNames &names,
                                      StringRef moduleName,
                                      StringRef kernelName) {
  if (names) {
    auto it = names->find(hostStubKey(moduleName, kernelName));
    if (it != names->end())
      return it->second;
  }
  return getFuncStubName(moduleName, kernelName);
}

static HostStubNames computeHostStubNames(ModuleOp moduleOp) {
  auto names = std::make_shared<llvm::StringMap<std::string>>();
  // A host symbol names one runtime handle, and several kernels can stand
  // for it when the same source kernel was outlined at several call sites:
  // only the first claimant binds it, the rest keep synthetic stubs.
  llvm::StringSet<> claimed;
  moduleOp->walk([&](gpu::GPUModuleOp gm) {
    for (Operation &op : gm->getRegion(0).front())
      if (auto f = dyn_cast<gpu::GPUFuncOp>(op))
        if (f.isKernel()) {
          std::string stub = getHostStubName(moduleOp, gm.getName(), f);
          if (stub != getFuncStubName(gm.getName(), f.getName()) &&
              !claimed.insert(stub).second)
            stub = getFuncStubName(gm.getName(), f.getName());
          (*names)[hostStubKey(gm.getName(), f.getName())] = stub;
        }
  });
  return names;
}

class ConvertLaunchFuncOpToGpuRuntimeCallPattern
    : public ConvertOpToGpuRuntimeCallPattern<gpu::LaunchFuncOp> {
public:
  ConvertLaunchFuncOpToGpuRuntimeCallPattern(LLVMTypeConverter &typeConverter,
                                             StringRef gpuBinaryAnnotation,
                                             std::string gpuTarget,
                                             HostStubNames hostStubNames,
                                             bool cudaGetKernel = false)
      : ConvertOpToGpuRuntimeCallPattern<gpu::LaunchFuncOp>(typeConverter),
        gpuBinaryAnnotation(gpuBinaryAnnotation), gpuTarget(gpuTarget),
        hostStubNames(std::move(hostStubNames)), cudaGetKernel(cudaGetKernel) {}

private:
  Value generateParamsArray(gpu::LaunchFuncOp launchOp, OpAdaptor adaptor,
                            gpu::GPUModuleOp kernelModule, OpBuilder &builder,
                            Block *allocaBlock) const;

  LogicalResult
  matchAndRewrite(gpu::LaunchFuncOp launchOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

  llvm::SmallString<32> gpuBinaryAnnotation;
  std::string gpuTarget;
  HostStubNames hostStubNames;
  bool cudaGetKernel;
};

class ConvertGPUModuleOp
    : public ConvertOpToGpuRuntimeCallPattern<gpu::GPUModuleOp> {
public:
  ConvertGPUModuleOp(LLVMTypeConverter &typeConverter,
                     StringRef gpuBinaryAnnotation, std::string gpuTarget,
                     HostStubNames hostStubNames, bool cudaGetKernel = false)
      : ConvertOpToGpuRuntimeCallPattern<gpu::GPUModuleOp>(typeConverter),
        gpuBinaryAnnotation(gpuBinaryAnnotation), gpuTarget(gpuTarget),
        hostStubNames(std::move(hostStubNames)), cudaGetKernel(cudaGetKernel) {}

private:
  LogicalResult
  matchAndRewrite(gpu::GPUModuleOp launchOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

  llvm::SmallString<32> gpuBinaryAnnotation;
  std::string gpuTarget;
  HostStubNames hostStubNames;
  bool cudaGetKernel;
};

// tuple helpers
template <typename Tuple> constexpr auto pop_front(Tuple tuple) {
  static_assert(std::tuple_size<Tuple>::value > 0,
                "Cannot pop from an empty tuple");
  return std::apply([](auto, auto... rest) { return std::make_tuple(rest...); },
                    tuple);
}
template <typename Stream, class Tuple, std::size_t N> struct TuplePrinter {
  static void print(Stream &stream, const Tuple &t) {
    TuplePrinter<Stream, Tuple, N - 1>::print(stream, t);
    stream << ", " << std::get<N - 1>(t);
  }
};
template <typename Stream, class Tuple> struct TuplePrinter<Stream, Tuple, 1> {
  static void print(Stream &stream, const Tuple &t) {
    stream << std::get<0>(t);
  }
};
template <typename Stream, typename... Args,
          std::enable_if_t<sizeof...(Args) != 0, int> = 0>
void print(Stream &stream, const std::tuple<Args...> &t) {
  TuplePrinter<Stream, decltype(t), sizeof...(Args)>::print(stream, t);
}

#if 0
struct LowerGPUAlternativesOp
    : public OpRewritePattern<polygeist::AlternativesOp>,
      public GpuRuntimeCallBuilders {
  using OpRewritePattern<polygeist::AlternativesOp>::OpRewritePattern;
  const char *PATTERN = "lower-gpu-alternatives";

  LogicalResult matchAndRewrite(polygeist::AlternativesOp gao,
                                PatternRewriter &rewriter) const override {

    if (gao->getAttrOfType<StringAttr>("alternatives.type").getValue() !=
        "gpu_kernel")
      return failure();

    Location loc = gao->getLoc();
    std::string locStr =
        gao->getAttrOfType<StringAttr>("polygeist.altop.id").data();

    auto descs = gao->getAttrOfType<ArrayAttr>("alternatives.descs");

    // TODO each region in the alternatives op should containt only a single
    // block - write a verifier for that

    typedef std::tuple<Region *, int, int, int, int, int, int, int, int, int,
                       int, int, int>
        kernelInfoTy;
    std::vector<kernelInfoTy> infos;

    auto printInfos = [&](auto &strm, std::vector<kernelInfoTy> infos) {
      int i = 0;
      for (auto tup : infos) {
        strm << "polygeistKernelInfo: " << locStr << "," << i << "," << descs[i]
             << ",";
        auto _tup = pop_front(tup);
        print(strm, _tup);
        strm << "\n";
        i++;
      }
    };

    auto gatherInfos = [&]() {
      typedef std::tuple<int, int, int, int, int, int> kernelLLVMInfoTy;
      auto gatherLLVMInfos = [&](Operation *gpuFunc) -> kernelLLVMInfoTy {
        int ops = 0, floatOps = 0, intOps = 0, loads = 0, stores = 0,
            branches = 0;

        // TODO This should use the GPU data layout and not the Host one
        DataLayout DLI(gao->getParentOfType<ModuleOp>());
        gpuFunc->walk([&](Operation *op) {
          ops++;
          if (isa<LLVM::BrOp>(op)) {
            branches++;
          } else if (isa<LLVM::FAddOp>(op) || isa<LLVM::FMulOp>(op) ||
                     isa<LLVM::FDivOp>(op) || isa<LLVM::FSubOp>(op) ||
                     isa<LLVM::FRemOp>(op)) {
            int width =
                dyn_cast<FloatType>(op->getOperand(0).getType()).getWidth();
            // TODO these are pretty random atm
            if (width == 16) {
              floatOps++;
            } else if (width == 32) {
              floatOps += 2;
            } else if (width == 64) {
              floatOps += 4;
            }
          } else if (isa<LLVM::AddOp>(op) || isa<LLVM::SubOp>(op) ||
                     isa<LLVM::MulOp>(op) || isa<LLVM::UDivOp>(op) ||
                     isa<LLVM::SDivOp>(op)) {
            intOps++;
          } else if (auto load = dyn_cast<LLVM::LoadOp>(op)) {
            int bytes = DLI.getTypeSize(load.getRes().getType());
            loads += bytes;
          } else if (auto store = dyn_cast<LLVM::StoreOp>(op)) {
            int bytes = DLI.getTypeSize(store->getOperand(0).getType());
            stores += bytes;
          }
        });
        return {
            ops, floatOps, intOps, loads, stores, branches,
        };
      };

#if POLYGEIST_ENABLE_CUDA
      if (gpuTarget == "cuda") {
        char cuErrorBuffer[4096] = {0};

        // TODO implement a version that does this at runtime for when we dont
        // have block sizes or shared mem

        RETURN_ON_CUDA_ERROR(cuInit(0));
        // For whatever reason we need a device context
        CUdevice device;
        RETURN_ON_CUDA_ERROR(cuDeviceGet(&device, 0));
        CUcontext context;
        RETURN_ON_CUDA_ERROR(cuCtxCreate(&context, 0, device));

        for (auto &region : gao->getRegions()) {
          gpu::LaunchFuncOp launchOp = nullptr;
          region.walk([&](gpu::LaunchFuncOp l) {
            launchOp = l;
            return WalkResult::interrupt();
          });
          assert(launchOp);

          auto gpuFunc = launchOp->getParentOfType<ModuleOp>().lookupSymbol(
              launchOp.getKernel());
          assert(gpuFunc);
          auto gpuModule = gpuFunc->getParentOfType<gpu::GPUModuleOp>();
          assert(gpuModule);
          const char *blob =
              gpuModule->getAttrOfType<StringAttr>(gpuBinaryAnnotation).data();

          CUmodule cuModule;
          CUfunction cuFunction;
          RETURN_ON_CUDA_ERROR(cuModuleLoadData(&cuModule, blob));
          RETURN_ON_CUDA_ERROR(cuModuleGetFunction(
              &cuFunction, cuModule, launchOp.getKernelName().data()));

          int maxThreadsPerBlock, sharedMemSize, constMemSize,
              /* stack frame size */ localMemSize, numRegs;
          // TODO we dont seem to be able to get spilled stores/loads count from
          // here but ptxas outputs it? should we parse the ptxas output and add
          // an attribute for those values
          RETURN_ON_CUDA_ERROR(cuFuncGetAttribute(
              &maxThreadsPerBlock, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
              cuFunction));
          RETURN_ON_CUDA_ERROR(cuFuncGetAttribute(
              &sharedMemSize, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, cuFunction));
          RETURN_ON_CUDA_ERROR(cuFuncGetAttribute(
              &constMemSize, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, cuFunction));
          RETURN_ON_CUDA_ERROR(cuFuncGetAttribute(
              &localMemSize, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, cuFunction));
          RETURN_ON_CUDA_ERROR(cuFuncGetAttribute(
              &numRegs, CU_FUNC_ATTRIBUTE_NUM_REGS, cuFunction));

          int blockSize = 1;
          gpu::KernelDim3 blockDims = launchOp.getBlockSizeOperandValues();
          for (auto dim : {blockDims.x, blockDims.y, blockDims.z}) {
            if (auto cstint = dyn_cast_or_null<arith::ConstantIntOp>(
                    dim.getDefiningOp())) {
              blockSize *= cstint.value();
            } else if (auto cstindex = dyn_cast_or_null<arith::ConstantIndexOp>(
                           dim.getDefiningOp())) {
              blockSize *= cstindex.value();
            } else {
              blockSize = 0;
              break;
            }
          }

          // in the current state, only kernels with no shared memory should use
          // the alternatives op, thus assume 0 TODO check it
          size_t dynamicSharedMemSize = 0;

          int occupancyNumBlocks;
          if (blockSize > 0) {
            RETURN_ON_CUDA_ERROR(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &occupancyNumBlocks, cuFunction, blockSize,
                dynamicSharedMemSize));
          } else {
            occupancyNumBlocks = 0;
          }

          RETURN_ON_CUDA_ERROR(cuModuleUnload(cuModule));

          auto kernelLLVMInfo = gatherLLVMInfos(gpuFunc);

          assert(maxThreadsPerBlock >= blockSize);
          // int activeThreads = occupancyNumBlocks * blockSize;
          infos.push_back(std::tuple_cat(
              std::make_tuple(&region),
              std::make_tuple(localMemSize, occupancyNumBlocks, numRegs,
                              blockSize, sharedMemSize, constMemSize),
              kernelLLVMInfo));
        }
      }
#endif
#if POLYGEIST_ENABLE_ROCM
      if (gpuTarget == "rocm") {
        char hipErrorBuffer[4096] = {0};

        // TODO implement a version that does this at runtime for when we dont
        // have block sizes or shared mem

        RETURN_ON_HIP_ERROR(hipInit(0));
        // For whatever reason we need a device context
        hipDevice_t device;
        RETURN_ON_HIP_ERROR(hipDeviceGet(&device, 0));

        for (auto &region : gao->getRegions()) {
          gpu::LaunchFuncOp launchOp = nullptr;
          region.walk([&](gpu::LaunchFuncOp l) {
            launchOp = l;
            return WalkResult::interrupt();
          });
          assert(launchOp);

          auto gpuFunc = launchOp->getParentOfType<ModuleOp>().lookupSymbol(
              launchOp.getKernel());
          assert(gpuFunc);
          auto gpuModule = gpuFunc->getParentOfType<gpu::GPUModuleOp>();
          assert(gpuModule);
          const char *blob =
              gpuModule->getAttrOfType<StringAttr>(gpuBinaryAnnotation).data();

          hipModule_t hipModule;
          hipFunction_t hipFunction;
          RETURN_ON_HIP_ERROR(hipModuleLoadData(&hipModule, blob));
          RETURN_ON_HIP_ERROR(hipModuleGetFunction(
              &hipFunction, hipModule, launchOp.getKernelName().data()));

          int maxThreadsPerBlock, sharedMemSize, constMemSize,
              /* stack frame size */ localMemSize, numRegs;
          // TODO we dont seem to be able to get spilled stores/loads count from
          // here but ptxas outputs it? should we parse the ptxas output and add
          // an attribute for those values
          RETURN_ON_HIP_ERROR(hipFuncGetAttribute(
              &maxThreadsPerBlock, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
              hipFunction));
          RETURN_ON_HIP_ERROR(hipFuncGetAttribute(
              &sharedMemSize, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
              hipFunction));
          RETURN_ON_HIP_ERROR(hipFuncGetAttribute(
              &constMemSize, HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, hipFunction));
          RETURN_ON_HIP_ERROR(hipFuncGetAttribute(
              &localMemSize, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, hipFunction));
          RETURN_ON_HIP_ERROR(hipFuncGetAttribute(
              &numRegs, HIP_FUNC_ATTRIBUTE_NUM_REGS, hipFunction));

          int blockSize = 1;
          gpu::KernelDim3 blockDims = launchOp.getBlockSizeOperandValues();
          for (auto dim : {blockDims.x, blockDims.y, blockDims.z}) {
            if (auto cstint = dyn_cast_or_null<arith::ConstantIntOp>(
                    dim.getDefiningOp())) {
              blockSize *= cstint.value();
            } else if (auto cstindex = dyn_cast_or_null<arith::ConstantIndexOp>(
                           dim.getDefiningOp())) {
              blockSize *= cstindex.value();
            } else {
              blockSize = 0;
              break;
            }
          }

          // in the current state, only kernels with no shared memory should use
          // the alternatives op, thus assume 0 TODO check it
          size_t dynamicSharedMemSize = 0;

          int occupancyNumBlocks;
          if (blockSize > 0) {
            auto succeeded =
                [&]() {
                  RETURN_ON_HIP_ERROR(
                      hipOccupancyMaxActiveBlocksPerMultiprocessor(
                          &occupancyNumBlocks, hipFunction, blockSize,
                          dynamicSharedMemSize));
                  return success();
                }()
                    .succeeded();

            if (!succeeded) {
              llvm::errs() << "Why does this fail with block size " << blockSize
                           << " and dynamic shared mem size "
                           << dynamicSharedMemSize << " \n";
              occupancyNumBlocks = 0;
            }
          } else {
            occupancyNumBlocks = 0;
          }

          RETURN_ON_HIP_ERROR(hipModuleUnload(hipModule));

          auto kernelLLVMInfo = gatherLLVMInfos(gpuFunc);

          assert(maxThreadsPerBlock >= blockSize);
          // int activeThreads = occupancyNumBlocks * blockSize;
          infos.push_back(std::tuple_cat(
              std::make_tuple(&region),
              std::make_tuple(localMemSize, occupancyNumBlocks, numRegs,
                              blockSize, sharedMemSize, constMemSize),
              kernelLLVMInfo));
        }
      }
#endif
      return success();
    };

    auto sortInfos = [&]() {
      auto getCost = [](auto a) -> double {
        std::vector<float> coefficients = {4, -2, -0.1, -0.01};
        return coefficients[0] * std::get<0>(a) +
               coefficients[1] * std::get<1>(a) +
               coefficients[2] * std::get<2>(a) +
               coefficients[3] * std::get<3>(a) + 0 * std::get<4>(a) +
               0 * std::get<5>(a);
      };
      std::stable_sort(infos.begin(), infos.end(), [&](auto a, auto b) {
        auto _a = pop_front(a);
        auto _b = pop_front(b);
        return getCost(_a) < getCost(_b);
      });
    };

    bool shouldPrintInfo = getenv("POLYGEIST_GPU_ALTERNATIVES_PRINT_INFO");
    if (shouldPrintInfo || PolygeistAlternativesMode == PAM_Static) {
      if (gatherInfos().failed())
        return failure();
      LLVM_DEBUG(DBGS() << "GPU Alternatives theoretical infos unsorted:\n");
      LLVM_DEBUG(printInfos(DBGS(), infos));
    }
    if (shouldPrintInfo)
      printInfos(llvm::errs(), infos);

    if (PolygeistAlternativesMode == PAM_Static) {
      Block *block = nullptr;
      sortInfos();
      LLVM_DEBUG(DBGS() << "GPU Alternatives theoretical infos sorted:\n");
      LLVM_DEBUG(printInfos(DBGS(), infos));
      LLVM_DEBUG(DBGS() << "Choosing top option\n");

      block = &*gao->getRegions()[0].begin();
      if (!infos.empty())
        block = &*std::get<0>(infos[0])->begin();

      rewriter.eraseOp(block->getTerminator());
      rewriter.inlineBlockBefore(block, gao);
      rewriter.eraseOp(gao);

      return success();

    } else if (PolygeistAlternativesMode == PAM_PGO_Profile) {
      rewriter.setInsertionPoint(gao);
      static int num = 0;
      // Append `\0` to follow C style string given that
      // LLVM::createGlobalString() won't handle this directly for us.
      SmallString<16> nullTermLocStr(locStr.begin(), locStr.end());
      nullTermLocStr.push_back('\0');
      auto kernelId = LLVM::createGlobalString(
          loc, rewriter, std::string("kernelId.") + std::to_string(num++),
          nullTermLocStr, LLVM::Linkage::Internal, /*opaquePointers*/ true);
      auto totalAlternatives = LLVM::ConstantOp::create(rewriter,
          loc, llvmInt32Type, gao->getNumRegions());
      auto alternative =
          rtPGOGetAlternativeCallBuilder
              .create(loc, rewriter, {kernelId, totalAlternatives})
              ->getResult(0);

      int i = 0;
      for (auto &region : gao->getRegions()) {
        auto cmpOp = arith::CmpIOp::create(rewriter,
            loc, arith::CmpIPredicate::eq, alternative,
            arith::ConstantIntOp::create(rewriter, loc, i, 32));
        auto ifOp = scf::IfOp::create(rewriter, loc, cmpOp, /* hasElse */ true);
        auto block = &region.front();
        rewriter.eraseOp(block->getTerminator());
        rewriter.inlineBlockBefore(
            block, ifOp.getThenRegion().front().getTerminator());

        // Timing
        rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
        rtPGOStartCallBuilder.create(loc, rewriter,
                                     {kernelId, totalAlternatives});
        rewriter.setInsertionPoint(
            ifOp.getThenRegion().front().getTerminator());
        rtPGOEndCallBuilder.create(loc, rewriter,
                                   {kernelId, totalAlternatives});

        rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
        i++;
      }

      rewriter.eraseOp(gao);
      return success();
    } else if (PolygeistAlternativesMode == PAM_PGO_Opt) {
      std::string dirname = []() {
        if (char *d = getenv(POLYGEIST_PGO_DATA_DIR_ENV_VAR)) {
          return std::string(d);
        } else {
          return std::string(POLYGEIST_PGO_DEFAULT_DATA_DIR);
        }
      }();
      // TODO error handling
      std::ifstream ifile;
      int numAlternatives = gao->getNumRegions();
      std::vector<std::vector<double>> timings;
      for (int i = 0; i < numAlternatives; i++) {
        timings.push_back({});
      }
      ifile.open(std::string(dirname) + "/" + locStr, std::ios::in);
      while (ifile) {
        int alt;
        double time;
        ifile >> alt >> time;
        if (alt >= 0 && alt < numAlternatives) {
          timings[alt].push_back(time);
        } else {
          llvm::errs() << "Invalid alternative data";
          assert(0);
        }
      }
      std::vector<double> avgs;
      for (int i = 0; i < numAlternatives; i++) {
        if (timings[i].size() == 0) {
          llvm::errs() << "No data for alternative " << i << "," << descs[i]
                       << " of " << locStr << "\n";
          assert(0);
          avgs.push_back(std::numeric_limits<double>::infinity());
        } else {
          // TODO might get some round off errors here, maybe use a better alg
          // or median
          avgs.push_back(
              std::accumulate(timings[i].begin(), timings[i].end(), 0.0f) /
              timings[i].size());
          llvm::errs() << "Alternative " << i << "," << descs[i] << " is "
                       << avgs[i] << "\n";
        }
      }

      int bestAlt = std::distance(avgs.begin(),
                                  std::min_element(avgs.begin(), avgs.end()));
      llvm::errs() << "Picking " << bestAlt << "," << descs[bestAlt] << "\n";

      auto block = &*gao->getRegions()[bestAlt].begin();

      rewriter.eraseOp(block->getTerminator());
      rewriter.inlineBlockBefore(block, gao);
      rewriter.eraseOp(gao);

      return success();
    } else {
      llvm_unreachable("Invalid enum");
    }
  }

  LowerGPUAlternativesOp(MLIRContext *context, LLVMTypeConverter &typeConverter,
                         StringRef gpuBinaryAnnotation, StringRef gpuTarget)
      : OpRewritePattern<polygeist::AlternativesOp>(context),
        GpuRuntimeCallBuilders(context, typeConverter),
        gpuBinaryAnnotation(gpuBinaryAnnotation), gpuTarget(gpuTarget) {}

  llvm::SmallString<32> gpuBinaryAnnotation;
  llvm::SmallString<4> gpuTarget;
};
#endif

// Creates a struct containing all kernel parameters on the stack and returns
// an array of type-erased pointers to the fields of the struct. The array can
// then be passed to the CUDA / ROCm (HIP) kernel launch calls.
// The generated code is essentially as follows:
//
// %struct = alloca(sizeof(struct { Parameters... }))
// %array = alloca(NumParameters * sizeof(void *))
// for (i : [0, NumParameters))
//   %fieldPtr = llvm.getelementptr %struct[0, i]
//   llvm.store parameters[i], %fieldPtr
//   %elementPtr = llvm.getelementptr %array[i]
//   llvm.store %fieldPtr, %elementPtr
// return %array
Value ConvertLaunchFuncOpToGpuRuntimeCallPattern::generateParamsArray(
    gpu::LaunchFuncOp launchOp, OpAdaptor adaptor,
    gpu::GPUModuleOp kernelModule, OpBuilder &builder,
    Block *allocaBlock) const {
  auto loc = launchOp.getLoc();
  // The kernel operands are not the trailing operands: an async launch carries
  // its stream after them, so taking from the back picks the stream up as an
  // argument and drops the first real one, shifting every argument by one.
  SmallVector<Value, 4> arguments(adaptor.getKernelOperands().begin(),
                                  adaptor.getKernelOperands().end());
  auto numArguments = arguments.size();

  // The kernel module is lowered with its own data layout, so its index type
  // can be narrower than the host's. Pack each index argument with the width
  // the lowered kernel reads.
  if (auto kernel = kernelModule.lookupSymbol<LLVM::LLVMFuncOp>(
          launchOp.getKernelName())) {
    ArrayRef<Type> paramTypes = kernel.getFunctionType().getParams();
    OperandRange operands = launchOp.getKernelOperands();
    for (unsigned i = 0, e = std::min(numArguments, paramTypes.size()); i < e;
         ++i) {
      Value &argument = arguments[i];
      if (!isa<IndexType>(operands[i].getType()))
        continue;
      auto hostType = dyn_cast<IntegerType>(argument.getType());
      auto deviceType = dyn_cast<IntegerType>(paramTypes[i]);
      if (!hostType || !deviceType || hostType == deviceType)
        continue;
      if (deviceType.getWidth() < hostType.getWidth())
        argument = LLVM::TruncOp::create(builder, loc, deviceType, argument);
      else
        argument = LLVM::SExtOp::create(builder, loc, deviceType, argument);
    }
  }

  SmallVector<Type, 4> argumentTypes;
  argumentTypes.reserve(numArguments);
  for (auto argument : arguments)
    argumentTypes.push_back(argument.getType());
  auto structType = LLVM::LLVMStructType::getNewIdentified(context, StringRef(),
                                                           argumentTypes);
  Value structPtr, arrayPtr, one;
  {
    PatternRewriter::InsertionGuard B(builder);
    builder.setInsertionPointToStart(allocaBlock);
    one = LLVM::ConstantOp::create(builder, loc, llvmInt32Type, 1);
    structPtr = LLVM::AllocaOp::create(
        builder, loc, LLVM::LLVMPointerType::get(builder.getContext()),
        structType, one,
        /*alignment=*/0);
    auto arraySize =
        LLVM::ConstantOp::create(builder, loc, llvmInt32Type, numArguments);
    arrayPtr = LLVM::AllocaOp::create(builder, loc, llvmPointerPointerType,
                                      llvmPointerType, arraySize,
                                      /*alignment=*/0);
  }
  auto argAttrss =
      dyn_cast_or_null<ArrayAttr>(launchOp->getAttr("reactant.arg_attrs"));
  for (const auto &en : llvm::enumerate(arguments)) {
    bool isByVal =
        argAttrss && cast<DictionaryAttr>(argAttrss[en.index()])
                         .getNamed(LLVM::LLVMDialect::getByValAttrName());
    Value fieldPtr;
    if (isByVal) {
      fieldPtr = en.value();
    } else {
      {
        PatternRewriter::InsertionGuard B(builder);
        builder.setInsertionPointToStart(allocaBlock);
        fieldPtr = LLVM::AllocaOp::create(builder, loc, llvmPointerPointerType,
                                          en.value().getType(), one,
                                          /*alignment=*/0);
      }
      LLVM::StoreOp::create(builder, loc, en.value(), fieldPtr);
    }
    auto elementPtr = LLVM::GEPOp::create(
        builder, loc, llvmPointerType, llvmPointerPointerType, arrayPtr,
        ArrayRef<LLVM::GEPArg>{(int32_t)en.index()});
    auto casted =
        LLVM::BitcastOp::create(builder, loc, llvmPointerType, fieldPtr);
    LLVM::StoreOp::create(builder, loc, casted, elementPtr);
  }
  return arrayPtr;
}

// Returns whether all operands are of LLVM type.
static LogicalResult areAllLLVMTypes(Operation *op, ValueRange operands,
                                     ConversionPatternRewriter &rewriter) {
  if (!llvm::all_of(operands, [](Value value) {
        return LLVM::isCompatibleType(value.getType());
      }))
    return rewriter.notifyMatchFailure(
        op, "Cannot convert if operands aren't of LLVM type.");
  return success();
}

LogicalResult
ConvertGPUModuleOp::matchAndRewrite(gpu::GPUModuleOp kernelModule,
                                    OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {

  if (kernelModule->hasAttr("polygeist_stubs"))
    return failure();

  ModuleOp moduleOp = kernelModule->getParentOfType<ModuleOp>();

  auto loc = kernelModule.getLoc();
  auto ctorloc = rewriter.getUnknownLoc();

  std::string registerFatBinaryFuncName;
  std::string registerFunctionFuncName;
  std::string registerVarFuncName;
  std::string unregisterFatBinaryFuncName;

  if (gpuTarget == "cuda") {
    registerFatBinaryFuncName = "__cudaRegisterFatBinary";
    registerFunctionFuncName = "__cudaRegisterFunction";
    registerVarFuncName = "__cudaRegisterVar";
    unregisterFatBinaryFuncName = "__cudaUnregisterFatBinary";
  } else {
    registerFatBinaryFuncName = "__hipRegisterFatBinary";
    registerFunctionFuncName = "__hipRegisterFunction";
    registerVarFuncName = "__hipRegisterVar";
    unregisterFatBinaryFuncName = "__hipUnregisterFatBinary";
  }

  rewriter.modifyOpInPlace(kernelModule, [&]() {
    kernelModule->setAttr("polygeist_stubs", rewriter.getUnitAttr());
  });
  // TODO is it okay to be using OpBuilder's in op rewriter?
  // OpBuilder moduleBuilder(moduleOp.getBodyRegion());
  SmallString<128> ctorNameBuffer(kernelModule.getName());
  ctorNameBuffer.append(kGpuModuleCtorSuffix);
  SmallString<128> dtorNameBuffer(kernelModule.getName());
  dtorNameBuffer.append(kGpuModuleDtorSuffix);
  LLVM::LLVMFuncOp ctor;
  LLVM::LLVMFuncOp dtor;
  {
    {
      PatternRewriter::InsertionGuard B(rewriter);
      rewriter.setInsertionPointToEnd(moduleOp.getBody());
      ctor = LLVM::LLVMFuncOp::create(
          rewriter, ctorloc, ctorNameBuffer,
          LLVM::LLVMFunctionType::get(
              LLVM::LLVMVoidType::get(moduleOp.getContext()), {}),
          LLVM::Linkage::Private);
      dtor = LLVM::LLVMFuncOp::create(
          rewriter, ctorloc, dtorNameBuffer,
          LLVM::LLVMFunctionType::get(
              LLVM::LLVMVoidType::get(moduleOp.getContext()), {}),
          LLVM::Linkage::Private);
    }

    auto moduleName = kernelModule.getName();
    LLVM::GlobalOp moduleGlobal = nullptr;

    {
      PatternRewriter::InsertionGuard B(rewriter);
      OpBuilder &ctorBuilder = rewriter;
      ctorBuilder.setInsertionPointToEnd(ctor.addEntryBlock(ctorBuilder));

      SmallString<128> nameBuffer(kernelModule.getName());
      nameBuffer.append(kGpuBinaryStorageSuffix);

      const char *fatbinConstantName;
      const char *fatbinSectionName;
      const char *moduleIDSectionName;
      StringRef moduleIDPrefix;
      unsigned fatMagic;
      constexpr unsigned CudaFatMagic = 0x466243b1;
      constexpr unsigned HIPFatMagic = 0x48495046; // "HIPF"
      if (gpuTarget == "cuda") {
        fatbinConstantName = // CGM.getTriple().isMacOSX() ?
                             // "__NV_CUDA,__nv_fatbin" :
            ".nv_fatbin";
        // NVIDIA's cuobjdump looks for fatbins in this section.
        fatbinSectionName = // CGM.getTriple().isMacOSX() ?
                            // "__NV_CUDA,__fatbin"
                            // :
            ".nvFatBinSegment";
        moduleIDSectionName = // CGM.getTriple().isMacOSX() ?
                              // "__NV_CUDA,__nv_module_id" :
            "__nv_module_id";
        moduleIDPrefix = "__nv_";
        fatMagic = CudaFatMagic;
      } else {
        fatbinConstantName = ".hip_fatbin";
        fatbinSectionName = ".hipFatBinSegment";
        moduleIDSectionName = "__hip_module_id";
        moduleIDPrefix = "__hip_";
        fatMagic = HIPFatMagic;
      }

      (void)moduleIDSectionName;

      // Register modules and functions like clang
      // (clang/CodeGen/CGCUDANV.cpp)

      // Create and initialize the fatbin wrapper struct
      auto fatBinWrapperType = mlir::LLVM::LLVMStructType::getLiteral(
          moduleOp->getContext(),
          {llvmInt32Type, llvmInt32Type, llvmPointerType, llvmPointerType});
      LLVM::GlobalOp fatBinWrapper;

      {
        PatternRewriter::InsertionGuard B(rewriter);
        rewriter.setInsertionPointToEnd(moduleOp.getBody());
        fatBinWrapper = LLVM::GlobalOp::create(
            rewriter, loc, fatBinWrapperType, /*constant*/ true,
            LLVM::Linkage::Internal,
            std::string(
                llvm::formatv("__polygeist_{0}_fatbin_wrapper", moduleName)),
            /* initValue */ mlir::Attribute(),
            /* alignment */ 8, /* addrSpace */ 0);
        fatBinWrapper.setSectionAttr(rewriter.getStringAttr(fatbinSectionName));
      }

      OpBuilder globalBuilder(moduleOp->getContext());
      fatBinWrapper.getRegion().push_back(new Block);
      globalBuilder.setInsertionPointToStart(fatBinWrapper.getBody());
      auto fatbinMagicVal =
          LLVM::ConstantOp::create(globalBuilder, loc, llvmInt32Type, fatMagic);
      auto fatbinVersionVal =
          LLVM::ConstantOp::create(globalBuilder, loc, llvmInt32Type, 1);
      auto nullPtr = LLVM::ZeroOp::create(globalBuilder, loc, llvmPointerType);
      Value constructedStruct =
          LLVM::UndefOp::create(globalBuilder, loc, fatBinWrapperType);
      {
        int i = 0;
        constructedStruct = LLVM::InsertValueOp::create(
            globalBuilder, loc, fatBinWrapperType, constructedStruct,
            fatbinMagicVal, globalBuilder.getDenseI64ArrayAttr(i++));
        constructedStruct = LLVM::InsertValueOp::create(
            globalBuilder, loc, fatBinWrapperType, constructedStruct,
            fatbinVersionVal, globalBuilder.getDenseI64ArrayAttr(i++));
        Value data = LLVM::createGlobalString(
            loc, globalBuilder, nameBuffer.str(), "binaryAttr",
            // loc, globalBuilder, nameBuffer.str(), binaryAttr.getValue(),
            LLVM::Linkage::Internal);
        // cuobjdump scans this section as a linear run of back-to-back
        // fatbins, so the payloads must live in it and stay adjacent -- the
        // alignment may not exceed the fatbin size padding.
        auto dataGlobal =
            moduleOp.lookupSymbol<LLVM::GlobalOp>(nameBuffer.str());
        assert(dataGlobal);
        dataGlobal.setSectionAttr(rewriter.getStringAttr(fatbinConstantName));
        dataGlobal.setAlignment(8);
        constructedStruct = LLVM::InsertValueOp::create(
            globalBuilder, loc, fatBinWrapperType, constructedStruct, data,
            globalBuilder.getDenseI64ArrayAttr(i++));
        constructedStruct = LLVM::InsertValueOp::create(
            globalBuilder, loc, fatBinWrapperType, constructedStruct, nullPtr,
            globalBuilder.getDenseI64ArrayAttr(i++));
      }
      LLVM::ReturnOp::create(globalBuilder, loc, constructedStruct);

      auto addressOfWrapper =
          LLVM::AddressOfOp::create(ctorBuilder, ctorloc, fatBinWrapper);
      auto bitcastOfWrapper = LLVM::AddrSpaceCastOp::create(
          ctorBuilder, ctorloc, llvmPointerType, addressOfWrapper);

      auto cudaRegisterFatbinFn =
          LLVM::lookupOrCreateFn(rewriter, moduleOp, registerFatBinaryFuncName,
                                 llvmPointerType, llvmPointerType);

      if (failed(cudaRegisterFatbinFn)) {
        llvm::errs() << "cudamalloc already exists with different types\n";
        return failure();
      }

      auto module =
          LLVM::CallOp::create(rewriter, ctorloc, cudaRegisterFatbinFn.value(),
                               ValueRange(bitcastOfWrapper));

      auto moduleGlobalName =
          std::string(llvm::formatv("polygeist_{0}_module_ptr", moduleName));
      {
        PatternRewriter::InsertionGuard B(rewriter);
        rewriter.setInsertionPointToEnd(moduleOp.getBody());
        moduleGlobal = LLVM::GlobalOp::create(
            rewriter, ctorloc, llvmPointerPointerType, /* isConstant */ false,
            LLVM::Linkage::Internal, moduleGlobalName,
            /* initValue */ mlir::Attribute(),
            /* alignment */ 8, /* addrSpace */ 0);
      }
      auto aoo = LLVM::AddressOfOp::create(ctorBuilder, ctorloc, moduleGlobal);
      LLVM::StoreOp::create(ctorBuilder, loc, module->getResult(0),
                            aoo->getResult(0));
      SmallVector<std::pair<StringRef, Value>> registeredKernels;
      for (Operation &op : kernelModule->getRegion(0).front()) {
        if (auto f = dyn_cast<gpu::GPUFuncOp>(op)) {
          if (!f.isKernel())
            continue;
          auto kernelName = generateKernelNameConstant(
              kernelModule.getName(), f.getName(), ctorloc, ctorBuilder);

          auto nullPtr =
              LLVM::ZeroOp::create(ctorBuilder, ctorloc, llvmPointerType);
          std::string synthStubName = getFuncStubName(moduleName, f.getName());
          std::string hostStubName =
              lookupHostStubName(hostStubNames, moduleName, f.getName());
          if (hostStubName == synthStubName) {
            LLVM::LLVMFuncOp stub;
            {
              PatternRewriter::InsertionGuard B(rewriter);
              rewriter.setInsertionPointToEnd(moduleOp.getBody());
              stub = LLVM::LLVMFuncOp::create(
                  rewriter, ctorloc, synthStubName,
                  LLVM::LLVMFunctionType::get(llvmVoidType, {}),
                  LLVM::Linkage::Internal);
            }
            {
              OpBuilder::InsertionGuard guard(rewriter);
              rewriter.setInsertionPointToEnd(stub.addEntryBlock(rewriter));
              LLVM::ReturnOp::create(rewriter, ctorloc, ValueRange());
            }
          }
          Type tys[] = {llvmPointerType, llvmPointerType, llvmPointerType,
                        llvmPointerType, llvmInt32Type,   llvmPointerType,
                        llvmPointerType, llvmPointerType, llvmPointerType,
                        llvmPointerType};

          auto cudaRegisterFn = LLVM::lookupOrCreateFn(
              rewriter, moduleOp, registerFunctionFuncName, tys, llvmInt32Type);

          if (failed(cudaRegisterFn)) {
            llvm::errs() << " cudamalloc already exists with different types\n";
            return failure();
          }

          auto aoo = LLVM::AddressOfOp::create(ctorBuilder, ctorloc,
                                               llvmPointerType, hostStubName);
          auto bitcast = LLVM::AddrSpaceCastOp::create(ctorBuilder, ctorloc,
                                                       llvmPointerType, aoo);

          Value args[] = {
              module.getResult(),
              bitcast,
              kernelName,
              kernelName,
              LLVM::ConstantOp::create(ctorBuilder, ctorloc, llvmInt32Type, -1),
              nullPtr,
              nullPtr,
              nullPtr,
              nullPtr,
              nullPtr};

          LLVM::CallOp::create(rewriter, ctorloc, cudaRegisterFn.value(), args);
          if (cudaGetKernel && gpuTarget == "cuda")
            registeredKernels.emplace_back(f.getName(), bitcast);
        } else if (LLVM::GlobalOp g = dyn_cast<LLVM::GlobalOp>(op)) {
          int addrSpace = g.getAddrSpace();
          if (addrSpace != 1 /* device */ && addrSpace != 4 /* constant */)
            continue;
          auto symbolName = [&]() {
            auto name = g.getName();
            std::vector<char> sname(name.begin(), name.end());
            sname.push_back('\0');

            std::string globalName = std::string(llvm::formatv(
                "__polygeist_{0}_{1}_global_name", moduleName, name));

            return LLVM::createGlobalString(
                ctorloc, ctorBuilder, globalName,
                StringRef(sname.data(), sname.size()), LLVM::Linkage::Internal);
          }();
          // TODO could this be a memref global op?
          auto stub = moduleOp.lookupSymbol<LLVM::GlobalOp>(g.getName());
          assert(stub);
          auto aoo = LLVM::AddressOfOp::create(ctorBuilder, ctorloc, stub);
          auto bitcast = LLVM::AddrSpaceCastOp::create(ctorBuilder, ctorloc,
                                                       llvmPointerType, aoo);
          auto globalTy = stub.getGlobalType();
          // TODO This should actually be the GPUModuleOp's data layout I
          // believe, there were problems with assigning the data layout to
          // the gpumodule because MLIR didnt like the nested data layout, and
          // that's why it doesnt have its own, try to fix that or find a way
          // to pass the GPU DL in here
          DataLayout DLI(moduleOp);
          auto size = DLI.getTypeSize(globalTy);
          Type varTys[] = {llvmPointerType, llvmPointerType, llvmPointerType,
                           llvmPointerType, llvmInt32Type,   llvmIntPtrType,
                           llvmInt32Type,   llvmInt32Type};

          auto cudaRegisterVarFn = LLVM::lookupOrCreateFn(
              rewriter, moduleOp, registerVarFuncName, varTys, llvmVoidType);

          if (failed(cudaRegisterVarFn)) {
            llvm::errs() << " " << registerVarFuncName
                         << " already exists with different types\n";
            return failure();
          }

          auto isExtern = LLVM::ConstantOp::create(ctorBuilder, ctorloc,
                                                   llvmInt32Type, /* TODO */ 0);
          auto varSize = LLVM::ConstantOp::create(ctorBuilder, ctorloc,
                                                  llvmIntPtrType, size);
          auto isConstant = LLVM::ConstantOp::create(
              ctorBuilder, ctorloc, llvmInt32Type, /* TODO */ 0);
          auto isGlobal =
              LLVM::ConstantOp::create(ctorBuilder, ctorloc, llvmInt32Type, 0);

          Value varArgs[] = {module.getResult(), bitcast,  symbolName,
                             symbolName,         isExtern, varSize,
                             isConstant,         isGlobal};

          LLVM::CallOp::create(rewriter, ctorloc, cudaRegisterVarFn.value(),
                               varArgs);
        }
      }
      // TODO this has to happen only for some CUDA versions, hip does not need
      // finialize cuda 11.X
      if (gpuTarget == "cuda") {
        auto cudaRegisterFatbinFn = LLVM::lookupOrCreateFn(
            rewriter, moduleOp, "__cudaRegisterFatBinaryEnd", llvmPointerType,
            llvmVoidType);
        if (failed(cudaRegisterFatbinFn)) {
          llvm::errs() << " cudamalloc already exists with different types\n";
          return failure();
        }

        LLVM::CallOp::create(rewriter, ctorloc, cudaRegisterFatbinFn.value(),
                             ValueRange(module->getResult(0)));

        if (cudaGetKernel && !registeredKernels.empty()) {
          Type getKernelTys[] = {llvmPointerType, llvmPointerType};
          auto cudaGetKernelFn = LLVM::lookupOrCreateFn(
              rewriter, moduleOp, "cudaGetKernel", getKernelTys, llvmInt32Type);
          if (failed(cudaGetKernelFn)) {
            llvm::errs()
                << " cudaGetKernel already exists with different types\n";
            return failure();
          }
          for (auto &[kernelName, stubPtr] : registeredKernels) {
            auto funcGlobalName = getFuncGlobalName(moduleName, kernelName);
            LLVM::GlobalOp kernelGlobal;
            {
              PatternRewriter::InsertionGuard B(rewriter);
              rewriter.setInsertionPointToEnd(moduleOp.getBody());
              kernelGlobal = LLVM::GlobalOp::create(
                  rewriter, ctorloc, llvmPointerType, /* isConstant */ false,
                  LLVM::Linkage::Internal, funcGlobalName,
                  /* initValue */ mlir::Attribute(),
                  /* alignment */ 8, /* addrSpace */ 0);
            }
            auto kernelGlobalAddr =
                LLVM::AddressOfOp::create(ctorBuilder, ctorloc, kernelGlobal);
            Value getKernelArgs[] = {kernelGlobalAddr, stubPtr};
            LLVM::CallOp::create(rewriter, ctorloc, cudaGetKernelFn.value(),
                                 getKernelArgs);
          }
        }
      }
      LLVM::ReturnOp::create(ctorBuilder, ctorloc, ValueRange());
    }
    auto ctorSymbol = FlatSymbolRefAttr::get(ctor);
    {
      PatternRewriter::InsertionGuard B(rewriter);
      rewriter.setInsertionPointToEnd(moduleOp.getBody());
      LLVM::GlobalCtorsOp::create(
          rewriter, ctorloc, rewriter.getArrayAttr({std::move(ctorSymbol)}),
          rewriter.getI32ArrayAttr({65535}),
          rewriter.getArrayAttr({LLVM::ZeroAttr::get(rewriter.getContext())}));
    }
    {
      PatternRewriter::InsertionGuard B(rewriter);
      OpBuilder &dtorBuilder = rewriter;
      dtorBuilder.setInsertionPointToEnd(dtor.addEntryBlock(dtorBuilder));
      auto aoo = LLVM::AddressOfOp::create(dtorBuilder, ctorloc, moduleGlobal);
      auto module = LLVM::LoadOp::create(
          dtorBuilder, ctorloc, llvmPointerPointerType, aoo->getResult(0));

      auto cudaUnRegisterFatbinFn = LLVM::lookupOrCreateFn(
          rewriter, moduleOp, unregisterFatBinaryFuncName, llvmPointerType,
          llvmVoidType);
      if (failed(cudaUnRegisterFatbinFn)) {
        llvm::errs() << " cudamalloc already exists with different types\n";
        return failure();
      }
      LLVM::CallOp::create(rewriter, ctorloc, cudaUnRegisterFatbinFn.value(),
                           ValueRange(module));

      LLVM::ReturnOp::create(dtorBuilder, ctorloc, ValueRange());
      auto dtorSymbol = FlatSymbolRefAttr::get(dtor);
      {
        PatternRewriter::InsertionGuard B(rewriter);
        rewriter.setInsertionPointToEnd(moduleOp.getBody());
        Attribute attrs[] = {LLVM::ZeroAttr::get(rewriter.getContext())};
        LLVM::GlobalDtorsOp::create(
            rewriter, ctorloc, rewriter.getArrayAttr({std::move(dtorSymbol)}),
            rewriter.getI32ArrayAttr({65535}), rewriter.getArrayAttr(attrs));
      }
    }
  }
  return success();
}

// Emits LLVM IR to launch a kernel function. Expects the module that contains
// the compiled kernel function as a cubin in the 'nvvm.cubin' attribute, or a
// hsaco in the 'rocdl.hsaco' attribute of the kernel function in the IR.
//
// %0 = call %binarygetter
// %1 = call %moduleLoad(%0)
// %2 = <see generateKernelNameConstant>
// %3 = call %moduleGetFunction(%1, %2)
// %4 = call %streamCreate()
// %5 = <see generateParamsArray>
// call %launchKernel(%3, <launchOp operands 0..5>, 0, %4, %5, nullptr)
// call %streamSynchronize(%4)
// call %streamDestroy(%4)
// call %moduleUnload(%1)
//
// If the op is async, the stream corresponds to the (single) async dependency
// as well as the async token the op produces.
LogicalResult ConvertLaunchFuncOpToGpuRuntimeCallPattern::matchAndRewrite(
    gpu::LaunchFuncOp launchOp, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  if (failed(areAllLLVMTypes(launchOp, adaptor.getOperands(), rewriter)))
    return failure();

  if (launchOp.getAsyncDependencies().size() > 1)
    return rewriter.notifyMatchFailure(
        launchOp, "Cannot convert with more than one async dependency.");

  Block *allocaBlock = enzyme::getAllocaBlock(launchOp);

  Location loc = launchOp.getLoc();

  GPUErrorOp errOp = launchOp->getParentOfType<GPUErrorOp>();

  // Create an LLVM global with CUBIN extracted from the kernel annotation and
  // obtain a pointer to the first byte in it.
  auto kernelModule = SymbolTable::lookupNearestSymbolFrom<gpu::GPUModuleOp>(
      launchOp, launchOp.getKernelModuleName());
  if (!kernelModule)
    return rewriter.notifyMatchFailure(launchOp, "Expected a kernel module");

  Value bitcast;
  if (cudaGetKernel && gpuTarget == "cuda") {
    auto funcGlobalName =
        getFuncGlobalName(launchOp.getKernelModuleName().getValue(),
                          launchOp.getKernelName().getValue());
    auto aoo = LLVM::AddressOfOp::create(rewriter, loc, llvmPointerType,
                                         funcGlobalName);
    bitcast = LLVM::LoadOp::create(rewriter, loc, llvmPointerType, aoo);
  } else {
    std::string funcStubName = lookupHostStubName(
        hostStubNames, launchOp.getKernelModuleName().getValue(),
        launchOp.getKernelName().getValue());

    bitcast =
        LLVM::AddressOfOp::create(rewriter, loc, llvmPointerType, funcStubName);
  }

  Value zero = LLVM::ConstantOp::create(rewriter, loc, llvmInt32Type, 0);
  auto nullpointer = LLVM::ZeroOp::create(rewriter, loc, llvmPointerType);
  Value stream = adaptor.getAsyncObject() ? adaptor.getAsyncObject()
                 : adaptor.getAsyncDependencies().empty()
                     ? (Value)nullpointer
                     : adaptor.getAsyncDependencies().front();

  // Create array of pointers to kernel arguments.
  auto kernelParams = generateParamsArray(launchOp, adaptor, kernelModule,
                                          rewriter, allocaBlock);
  Value dynamicSharedMemorySize = launchOp.getDynamicSharedMemorySize()
                                      ? launchOp.getDynamicSharedMemorySize()
                                      : zero;

  SmallVector<Value> args;
  args.push_back(bitcast);
  auto i32 = rewriter.getIntegerType(32);
  auto i64 = rewriter.getIntegerType(64);
  auto dim3 = [&](Value x, Value y, Value z) {
    x = LLVM::TruncOp::create(rewriter, x.getLoc(), i32, x);
    y = LLVM::TruncOp::create(rewriter, y.getLoc(), i32, y);
    z = LLVM::TruncOp::create(rewriter, z.getLoc(), i32, z);

    x = LLVM::ZExtOp::create(rewriter, x.getLoc(), i64, x);
    y = LLVM::ZExtOp::create(rewriter, y.getLoc(), i64, y);

    y = LLVM::ShlOp::create(
        rewriter, y.getLoc(), y,
        LLVM::ConstantOp::create(rewriter, y.getLoc(), i64, 32));
    args.push_back(LLVM::OrOp::create(rewriter, x.getLoc(), x, y));
    args.push_back(z);
  };
  dim3(adaptor.getGridSizeX(), adaptor.getGridSizeY(), adaptor.getGridSizeZ());
  dim3(adaptor.getBlockSizeX(), adaptor.getBlockSizeY(),
       adaptor.getBlockSizeZ());

  args.push_back(kernelParams);
  args.push_back(
      LLVM::ZExtOp::create(rewriter, loc, i64, dynamicSharedMemorySize));
  args.push_back(stream);

  // Create LLVM call to launch kernel
  std::string launchFuncName =
      (gpuTarget == "rocm") ? "hipLaunchKernel" : "cudaLaunchKernel";

  auto launchCall =
      LLVM::CallOp::create(rewriter, loc, TypeRange(i32), launchFuncName, args);

  if (launchOp.getAsyncToken()) {
    // Async launch: make dependent ops use the same stream.
    rewriter.replaceOp(launchOp, {stream});
  } else {
    rewriter.eraseOp(launchOp);
  }

  if (errOp) {
    rewriter.setInsertionPoint(errOp);
    auto reg = scf::ExecuteRegionOp::create(rewriter, errOp.getLoc(),
                                            launchCall->getResultTypes()[0]);
    rewriter.inlineRegionBefore(errOp.getRegion(), reg.getRegion(),
                                reg.getRegion().begin());
    rewriter.createBlock(&errOp.getRegion());

    rewriter.setInsertionPointToStart(allocaBlock);

    auto ptrty = LLVM::LLVMPointerType::get(rewriter.getContext());

    auto one = LLVM::ConstantOp::create(rewriter, loc, i64,
                                        rewriter.getI64IntegerAttr(1));

    auto alloca = LLVM::AllocaOp::create(rewriter, launchOp.getLoc(), ptrty,
                                         launchCall->getResultTypes()[0], one);
    auto zero = arith::ConstantIntOp::create(
        rewriter, loc, launchCall->getResultTypes()[0], 0);

    rewriter.setInsertionPoint(errOp);
    LLVM::StoreOp::create(rewriter, launchOp.getLoc(), zero, alloca);

    rewriter.setInsertionPointAfter(launchCall);
    LLVM::StoreOp::create(rewriter, launchOp.getLoc(), launchCall->getResult(0),
                          alloca);

    for (auto &block : reg.getRegion()) {
      if (auto terminator =
              dyn_cast<enzymexla::PolygeistYieldOp>(block.getTerminator())) {
        rewriter.setInsertionPointToEnd(&block);
        auto load =
            LLVM::LoadOp::create(rewriter, launchOp.getLoc(),
                                 launchCall->getResultTypes()[0], alloca);
        rewriter.replaceOpWithNewOp<scf::YieldOp>(terminator,
                                                  load->getResults());
      }
    }

    rewriter.setInsertionPointAfter(errOp);
    auto cast = arith::IndexCastOp::create(
        rewriter, loc, rewriter.getIndexType(), reg->getResult(0));
    rewriter.replaceOp(errOp, cast->getResults());
  }

  return success();
}

/// A rewrite patter to legalize gpu.launch_func with LLVM types.
class LegalizeLaunchFuncOpPattern
    : public ConvertOpToGpuRuntimeCallPattern<gpu::LaunchFuncOp> {
public:
  LegalizeLaunchFuncOpPattern(LLVMTypeConverter &typeConverter,
                              bool kernelIntersperseSizeCallConv)
      : ConvertOpToGpuRuntimeCallPattern<gpu::LaunchFuncOp>(typeConverter),
        kernelIntersperseSizeCallConv(kernelIntersperseSizeCallConv) {}

private:
  LogicalResult
  matchAndRewrite(gpu::LaunchFuncOp launchOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

  bool kernelIntersperseSizeCallConv;
};

// Legalize the op's operands.
LogicalResult LegalizeLaunchFuncOpPattern::matchAndRewrite(
    gpu::LaunchFuncOp launchOp, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  if (failed(areAllLLVMTypes(launchOp, adaptor.getOperands(), rewriter)))
    return failure();

  if (launchOp.getAsyncDependencies().size() > 1)
    return rewriter.notifyMatchFailure(
        launchOp, "Cannot convert with more than one async dependency.");

  // Fail when the synchronous version of the op has async dependencies. The
  // lowering destroys the stream, and we do not want to check that there is no
  // use of the stream after this op.
  if (!launchOp.getAsyncToken() && !launchOp.getAsyncDependencies().empty())
    return rewriter.notifyMatchFailure(
        launchOp, "Cannot convert non-async op with async dependencies.");

  Location loc = launchOp.getLoc();

  Value stream = Value();
  if (adaptor.getAsyncObject())
    stream = adaptor.getAsyncObject();
  else if (!adaptor.getAsyncDependencies().empty())
    stream = adaptor.getAsyncDependencies().front();
  // If the async keyword is present and there are no dependencies, then a
  // stream must be created to pass to subsequent operations.
  else if (launchOp.getAsyncToken())
    stream = streamCreateCallBuilder.create(loc, rewriter, {}).getResult();

  // Lower the kernel operands to match kernel parameters.
  // Note: If `useBarePtrCallConv` is set in the type converter's options,
  // the value of `kernelBarePtrCallConv` will be ignored.
  OperandRange origArguments = launchOp.getKernelOperands();
  SmallVector<Value, 8> llvmArguments =
      llvm::to_vector(adaptor.getKernelOperands());
  for (auto arg : llvmArguments) {
    llvm::errs() << " arg: " << arg << "\n";
  }
  // getTypeConverter()->promoteOperands(
  //     loc, origArguments, adaptor.getKernelOperands(), rewriter,
  //    /*useBarePtrCallConv=*/kernelBarePtrCallConv);
  SmallVector<Value, 8> llvmArgumentsWithSizes;

  // Intersperse size information if requested.
  if (kernelIntersperseSizeCallConv) {
    if (origArguments.size() != llvmArguments.size()) {
      // This shouldn't happen if the bare-pointer calling convention is used.
      return rewriter.notifyMatchFailure(
          launchOp,
          "Cannot add sizes to arguments with one-to-many LLVM IR expansion.");
    }

    llvmArgumentsWithSizes.reserve(llvmArguments.size() * 2);
    for (auto [llvmArg, origArg] : zip_equal(llvmArguments, origArguments)) {
      auto memrefTy = dyn_cast<MemRefType>(origArg.getType());
      if (!memrefTy) {
        return rewriter.notifyMatchFailure(
            launchOp, "Operand to launch op is not a memref.");
      }

      if (!memrefTy.hasStaticShape() ||
          !memrefTy.getElementType().isIntOrFloat()) {
        return rewriter.notifyMatchFailure(
            launchOp, "Operand to launch op is not a memref with a static "
                      "shape and an integer or float element type.");
      }

      unsigned bitwidth = memrefTy.getElementTypeBitWidth();
      if (bitwidth % 8 != 0) {
        return rewriter.notifyMatchFailure(
            launchOp, "Operand to launch op is not a memref with a "
                      "byte-aligned element type.");
      }

      uint64_t staticSize = static_cast<uint64_t>(bitwidth / 8) *
                            static_cast<uint64_t>(memrefTy.getNumElements());

      // llvm.mlir.constant wants the attribute's type to match the result's,
      // and the index type here is the converter's integer, not IndexType.
      Type sizeTy = getIndexType();
      Value sizeArg = LLVM::ConstantOp::create(
          rewriter, loc, sizeTy, rewriter.getIntegerAttr(sizeTy, staticSize));
      llvmArgumentsWithSizes.push_back(llvmArg); // Presumably a bare pointer.
      llvmArgumentsWithSizes.push_back(sizeArg);
    }
  }

  std::optional<gpu::KernelDim3> clusterSize = std::nullopt;
  if (launchOp.hasClusterSize()) {
    clusterSize =
        gpu::KernelDim3{adaptor.getClusterSizeX(), adaptor.getClusterSizeY(),
                        adaptor.getClusterSizeZ()};
  }
  gpu::LaunchFuncOp::create(
      rewriter, launchOp.getLoc(), launchOp.getKernelAttr(),
      gpu::KernelDim3{adaptor.getGridSizeX(), adaptor.getGridSizeY(),
                      adaptor.getGridSizeZ()},
      gpu::KernelDim3{adaptor.getBlockSizeX(), adaptor.getBlockSizeY(),
                      adaptor.getBlockSizeZ()},
      adaptor.getDynamicSharedMemorySize(),
      llvmArgumentsWithSizes.empty() ? llvmArguments : llvmArgumentsWithSizes,
      /*asyncTokenType=*/nullptr, /*asyncDependencies=*/{},
      /*asyncObject=*/stream, clusterSize);
  if (launchOp.getAsyncToken())
    rewriter.replaceOp(launchOp, {stream});
  else
    rewriter.eraseOp(launchOp);
  return success();
}

static LogicalResult
isAsyncWithOneDependency(ConversionPatternRewriter &rewriter,
                         gpu::AsyncOpInterface op) {
  if (op.getAsyncDependencies().size() != 1)
    return rewriter.notifyMatchFailure(
        op, "Can only convert with exactly one async dependency.");

  if (!op.getAsyncToken())
    return rewriter.notifyMatchFailure(op, "Can convert only async version.");

  return success();
}

static LogicalResult
isAsyncWithNoDependency(ConversionPatternRewriter &rewriter,
                        gpu::AsyncOpInterface op) {
  if (op.getAsyncDependencies().size() != 0)
    return rewriter.notifyMatchFailure(
        op, "Can only convert with exactly one async dependency.");

  if (op.getAsyncToken())
    return rewriter.notifyMatchFailure(op, "Can convert only async version.");

  return success();
}

int64_t xla_type_id(mlir::Type T) {
  return xla::ConvertMlirTypeToPrimitiveType(T);
}
/// A rewrite pattern to convert gpu.alloc operations into a GPU runtime
/// call. Currently it supports CUDA, CPU, and XLA.
template <bool cStyle>
class ConvertAllocOpToGpuRuntimeCallPattern
    : public ConvertOpToGpuRuntimeCallPattern<gpu::AllocOp> {
public:
  /// The attribute name to use instead of `gpu.kernel`.
  StringRef backend;

  ConvertAllocOpToGpuRuntimeCallPattern(LLVMTypeConverter &typeConverter,
                                        StringRef backend)
      : ConvertOpToGpuRuntimeCallPattern<gpu::AllocOp>(typeConverter),
        backend(backend) {}

private:
  LogicalResult
  matchAndRewrite(gpu::AllocOp allocOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    MemRefType memRefType = allocOp.getType();

    if (failed(areAllLLVMTypes(allocOp, adaptor.getOperands(), rewriter)) ||
        !isConvertibleAndHasIdentityMaps(memRefType))
      return failure();

    auto loc = allocOp.getLoc();

    bool isShared = allocOp.getHostShared();

    if (isShared && allocOp.getAsyncToken())
      return rewriter.notifyMatchFailure(
          allocOp, "Host Shared allocation cannot be done async");
    if (!isShared && failed(isAsyncWithNoDependency(rewriter, allocOp)))
      return failure();

    // Get shape of the memref as values: static sizes are constant
    // values and dynamic sizes are passed to 'alloc' as operands.
    SmallVector<Value, 4> shape;
    SmallVector<Value, 4> strides;
    Value sizeBytes;
    getMemRefDescriptorSizes(loc, memRefType, adaptor.getDynamicSizes(),
                             rewriter, shape, strides, sizeBytes);

    // Allocate the underlying buffer and store a pointer to it in the MemRef
    // descriptor.
    auto nullPtr = mlir::LLVM::ZeroOp::create(rewriter, loc, llvmPointerType);
    Value stream = adaptor.getAsyncDependencies().empty()
                       ? nullPtr
                       : adaptor.getAsyncDependencies().front();

    Value allocatedPtr;
    if (allocOp.getAsyncDependencies().size() == 0 &&
        !allocOp.getAsyncToken()) {
      auto i64 = rewriter.getIntegerType(64);
      auto i32 = rewriter.getIntegerType(32);
      auto moduleOp = allocOp->getParentOfType<ModuleOp>();

      auto ptrty = LLVM::LLVMPointerType::get(rewriter.getContext());
      auto ptr1ty = LLVM::LLVMPointerType::get(rewriter.getContext(), 1);

      if (backend == "cuda") {
        Value ptr;
        {
          Block *allocaBlock = enzyme::getAllocaBlock(allocOp);
          assert(allocaBlock &&
                 "AllocOp must be inside a function or allocation scope");
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(allocaBlock);
          auto one_entry = LLVM::ConstantOp::create(
              rewriter, loc, i64, rewriter.getIntegerAttr(i64, 1));
          ptr = LLVM::AllocaOp::create(rewriter, loc, ptrty, ptr1ty, one_entry);
        }
        Type tys[] = {ptrty, i64};
        auto cudaMallocFn =
            LLVM::lookupOrCreateFn(rewriter, moduleOp, "cudaMalloc", tys, i32);
        if (failed(cudaMallocFn)) {
          llvm::errs() << " cudamalloc already exists with different types\n";
          return failure();
        }

        Value args[] = {
            ptr,
            sizeBytes,
        };

        LLVM::CallOp::create(rewriter, loc, cudaMallocFn.value(), args);
        allocatedPtr = LLVM::LoadOp::create(rewriter, loc, ptr1ty, ptr);
      } else if (backend == "rocm") {
        Value ptr;
        {
          Block *allocaBlock = enzyme::getAllocaBlock(allocOp);
          assert(allocaBlock &&
                 "AllocOp must be inside a function or allocation scope");
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(allocaBlock);
          auto one_entry = LLVM::ConstantOp::create(
              rewriter, loc, i64, rewriter.getIntegerAttr(i64, 1));
          ptr = LLVM::AllocaOp::create(rewriter, loc, ptrty, ptr1ty, one_entry);
        }
        Type tys[] = {ptrty, i64};
        auto hipMallocFn =
            LLVM::lookupOrCreateFn(rewriter, moduleOp, "hipMalloc", tys, i32);

        if (failed(hipMallocFn)) {
          llvm::errs() << " hipMalloc already exists with different types\n";
          return failure();
        }

        Value args[] = {
            ptr,
            sizeBytes,
        };

        LLVM::CallOp::create(rewriter, loc, hipMallocFn.value(), args);
        allocatedPtr = LLVM::LoadOp::create(rewriter, loc, ptr1ty, ptr);
      } else if (backend.starts_with("cpu")) {
        Type convertedIndex =
            typeConverter->convertType(rewriter.getIndexType());

        FailureOr<LLVM::LLVMFuncOp> mallocFunc =
            LLVM::lookupOrCreateMallocFn(rewriter, moduleOp, convertedIndex);

        if (failed(mallocFunc)) {
          llvm::errs() << " cudamalloc already exists with different types\n";
          return failure();
        }

        Value args[] = {
            sizeBytes,
        };
        allocatedPtr =
            LLVM::CallOp::create(rewriter, loc, mallocFunc.value(), args)
                ->getResult(0);

        allocatedPtr =
            LLVM::AddrSpaceCastOp::create(rewriter, loc, ptr1ty, allocatedPtr);
      } else if (backend.starts_with("xla")) {

        auto zero = LLVM::ConstantOp::create(rewriter, loc, i64,
                                             rewriter.getI64IntegerAttr(0));

        auto tyid =
            LLVM::ConstantOp::create(rewriter, loc, i64,
                                     rewriter.getI64IntegerAttr(xla_type_id(
                                         memRefType.getElementType())));

        auto shapeDim = LLVM::ConstantOp::create(
            rewriter, loc, i64,
            rewriter.getI64IntegerAttr(memRefType.getShape().size()));

        auto AT = LLVM::LLVMArrayType::get(i64, memRefType.getShape().size());

        Value shapePtr;
        {
          Block *allocaBlock = enzyme::getAllocaBlock(allocOp);
          assert(allocaBlock &&
                 "AllocOp must be inside a function or allocation scope");
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(allocaBlock);
          auto one_entry = LLVM::ConstantOp::create(
              rewriter, loc, i64, rewriter.getIntegerAttr(i64, 1));
          shapePtr =
              LLVM::AllocaOp::create(rewriter, loc, ptrty, AT, one_entry);
        }

        int dynIdx = 0;
        for (int i = 0; i < memRefType.getShape().size(); i++) {
          auto idx = LLVM::ConstantOp::create(rewriter, loc, i64,
                                              rewriter.getI64IntegerAttr(i));
          Value idxs[] = {zero, idx};

          auto gep =
              LLVM::GEPOp::create(rewriter, loc, ptrty, AT, shapePtr, idxs);

          Value val;

          if (memRefType.getShape()[i] == ShapedType::kDynamic) {
            val = adaptor.getDynamicSizes()[dynIdx];
            dynIdx++;
          } else {
            val = LLVM::ConstantOp::create(
                rewriter, loc, i64,
                rewriter.getI64IntegerAttr(memRefType.getShape()[i]));
          }

          LLVM::StoreOp::create(rewriter, loc, val, gep);
        }

        // handle, type id, shape len, shape ptr
        Type tys[] = {ptrty, i64, i64, ptrty};

        auto xlaMallocFn = LLVM::lookupOrCreateFn(
            rewriter, moduleOp, "reactantXLAMalloc", tys, ptrty);
        if (failed(xlaMallocFn)) {
          llvm::errs() << " xlaMalloc already exists with different types\n";
          return failure();
        }

        auto xdata = insertXLAInitDeinit(moduleOp, backend, rewriter);
        Value args[] = {xdata, tyid, shapeDim, shapePtr};
        allocatedPtr =
            LLVM::CallOp::create(rewriter, loc, xlaMallocFn.value(), args)
                ->getResult(0);

        allocatedPtr =
            LLVM::AddrSpaceCastOp::create(rewriter, loc, ptr1ty, allocatedPtr);

      } else {
        llvm_unreachable("unknown backend");
      }
    } else {

      auto isHostShared = mlir::LLVM::ConstantOp::create(
          rewriter, loc, llvmInt8Type, rewriter.getI8IntegerAttr(isShared));
      allocatedPtr =
          allocCallBuilder
              .create(loc, rewriter, {sizeBytes, stream, isHostShared})
              .getResult();
    }

    // No alignment.
    Value alignedPtr = allocatedPtr;

    // Create the MemRef descriptor.
    Value memRefDescriptor = alignedPtr;
    if constexpr (!cStyle)
      this->createMemRefDescriptor(loc, memRefType, allocatedPtr, alignedPtr,
                                   shape, strides, rewriter);

    if (allocOp.getAsyncToken()) {
      // Async alloc: make dependent ops use the same stream.
      rewriter.replaceOp(allocOp, {memRefDescriptor, stream});
    } else {
      rewriter.replaceOp(allocOp, {memRefDescriptor});
    }

    return success();
  }
};

class ConvertOccupancyOp
    : public ConvertOpToGpuRuntimeCallPattern<enzymexla::GPUOccupancyOp> {
public:
  /// The attribute name to use instead of `gpu.kernel`.
  StringRef backend;
  HostStubNames hostStubNames;
  bool cudaGetKernel;

  ConvertOccupancyOp(LLVMTypeConverter &typeConverter, StringRef backend,
                     HostStubNames hostStubNames, bool cudaGetKernel = false)
      : ConvertOpToGpuRuntimeCallPattern<enzymexla::GPUOccupancyOp>(
            typeConverter),
        backend(backend), hostStubNames(std::move(hostStubNames)),
        cudaGetKernel(cudaGetKernel) {}

private:
  LogicalResult
  matchAndRewrite(enzymexla::GPUOccupancyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    if (failed(areAllLLVMTypes(op, adaptor.getOperands(), rewriter)))
      return failure();

    if (backend != "cuda" && backend != "rocm")
      return rewriter.notifyMatchFailure(
          op, "Occupancy op lowering only supported for CUDA and ROCM");

    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto i64 = rewriter.getIntegerType(64);
    auto i32 = rewriter.getIntegerType(32);

    auto intty = adaptor.getBlockSize().getType();
    auto loc = op.getLoc();

    auto ptrty = LLVM::LLVMPointerType::get(rewriter.getContext());
    Type tys[] = {ptrty, ptrty, intty, adaptor.getDynamicSMemSize().getType(),
                  adaptor.getFlags().getType()};

    std::string occupancyFuncName;
    if (backend == "cuda") {
      occupancyFuncName =
          "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags";
    } else if (backend == "rocm") {
      occupancyFuncName =
          "hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags";
    }

    auto occupancyFn =
        LLVM::lookupOrCreateFn(rewriter, moduleOp, occupancyFuncName, tys, i32);

    if (failed(occupancyFn)) {
      llvm::errs() << " occupancyMaxActiveBlocksPerMultiprocessorWithFlags "
                      "already exists with different types\n";
      return failure();
    }

    Value ptr;
    {
      Block *allocaBlock = enzyme::getAllocaBlock(op);
      assert(allocaBlock &&
             "OccupancyOp must be inside a function or allocation scope");
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(allocaBlock);
      auto one_entry = LLVM::ConstantOp::create(
          rewriter, loc, i64, rewriter.getIntegerAttr(i64, 1));
      ptr = LLVM::AllocaOp::create(rewriter, loc, ptrty, intty, one_entry);
    }

    Value addr;
    if (cudaGetKernel && backend == "cuda") {
      auto funcGlobalName =
          getFuncGlobalName(op.getFn().getRootReference().getValue(),
                            op.getFn().getLeafReference().getValue());
      auto aoo =
          LLVM::AddressOfOp::create(rewriter, loc, ptrty, funcGlobalName);
      addr = LLVM::LoadOp::create(rewriter, loc, ptrty, aoo);
    } else {
      std::string funcStubName = lookupHostStubName(
          hostStubNames, op.getFn().getRootReference().getValue(),
          op.getFn().getLeafReference().getValue());
      addr = LLVM::AddressOfOp::create(rewriter, loc, ptrty, funcStubName);
    }
    Value args[] = {ptr, addr, adaptor.getBlockSize(),
                    adaptor.getDynamicSMemSize(), adaptor.getFlags()};
    LLVM::CallOp::create(rewriter, loc, occupancyFn.value(), args);
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, intty, ptr);

    return success();
  }
};

class ConvertGPUKernelAddressOp
    : public ConvertOpToGpuRuntimeCallPattern<enzymexla::GPUKernelAddressOp> {
public:
  /// The attribute name to use instead of `gpu.kernel`.
  StringRef backend;
  HostStubNames hostStubNames;
  bool cudaGetKernel;

  ConvertGPUKernelAddressOp(LLVMTypeConverter &typeConverter, StringRef backend,
                            HostStubNames hostStubNames,
                            bool cudaGetKernel = false)
      : ConvertOpToGpuRuntimeCallPattern<enzymexla::GPUKernelAddressOp>(
            typeConverter),
        backend(backend), hostStubNames(std::move(hostStubNames)),
        cudaGetKernel(cudaGetKernel) {}

private:
  LogicalResult
  matchAndRewrite(enzymexla::GPUKernelAddressOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    if (backend != "cuda" && backend != "rocm")
      return rewriter.notifyMatchFailure(
          op, "KernelAddress lowering only supported for CUDA and ROCM");

    if (cudaGetKernel && backend == "cuda") {
      auto funcGlobalName =
          getFuncGlobalName(op.getFn().getRootReference().getValue(),
                            op.getFn().getLeafReference().getValue());
      auto aoo = LLVM::AddressOfOp::create(rewriter, op.getLoc(), op.getType(),
                                           funcGlobalName);
      rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, op.getType(), aoo);
      return success();
    }

    std::string funcStubName = lookupHostStubName(
        hostStubNames, op.getFn().getRootReference().getValue(),
        op.getFn().getLeafReference().getValue());

    rewriter.replaceOpWithNewOp<LLVM::AddressOfOp>(op, op.getType(),
                                                   funcStubName);

    return success();
  }
};

/// Lower stream, graph and allocation ops to CUDA or HIP calls and SCF.
/// Both runtimes use 1 for non-blocking streams, dependency replacement and
/// active capture, and 2 for relaxed capture. A pending error stays and skips
/// stream creation, allocation, capture and submission. Failed attempts
/// clear their own errors.
class StreamGraphExpansion {
public:
  StreamGraphExpansion(ModuleOp module, StringRef backend)
      : module(module), backend(backend), ctx(module.getContext()),
        ptr(LLVM::LLVMPointerType::get(ctx)) {}

  LogicalResult run() {
    SmallVector<enzymexla::GPUGraphCaptureOp> captures;
    bool any = false;
    module->walk([&](Operation *op) {
      if (isa<enzymexla::GPUStreamCreateOp, enzymexla::GPUStreamSynchronizeOp,
              enzymexla::GPUStreamDestroyOp, enzymexla::GPUDeviceSynchronizeOp,
              enzymexla::GPUGraphCaptureOp, enzymexla::GPUGraphLaunchOp,
              enzymexla::GPUGraphDestroyOp, enzymexla::GPUTryAllocOp>(op))
        any = true;
      if (auto c = dyn_cast<enzymexla::GPUGraphCaptureOp>(op))
        captures.push_back(c);
    });
    if (!any)
      return success();
    if (backend != "cuda" && backend != "rocm") {
      module.emitError("stream, graph and device memory ops lower only for "
                       "CUDA and ROCm");
      return failure();
    }
    for (auto c : captures)
      if (c->getParentOfType<enzymexla::GPUGraphCaptureOp>()) {
        c.emitError("nested graph captures are not supported");
        return failure();
      }
    // Captures also expand their dependency and record ops.
    for (auto c : captures)
      expandCapture(c);
    SmallVector<Operation *> rest;
    module->walk([&](Operation *op) {
      if (isa<enzymexla::GPUStreamCreateOp, enzymexla::GPUStreamSynchronizeOp,
              enzymexla::GPUStreamDestroyOp, enzymexla::GPUDeviceSynchronizeOp,
              enzymexla::GPUGraphLaunchOp, enzymexla::GPUGraphDestroyOp,
              enzymexla::GPUTryAllocOp>(op))
        rest.push_back(op);
    });
    for (Operation *op : rest) {
      if (auto c = dyn_cast<enzymexla::GPUStreamCreateOp>(op))
        expandStreamCreate(c);
      else if (auto a = dyn_cast<enzymexla::GPUTryAllocOp>(op))
        expandTryAlloc(a);
      else if (isa<enzymexla::GPUStreamSynchronizeOp>(op))
        expandCall(op, "StreamSynchronize");
      else if (isa<enzymexla::GPUStreamDestroyOp>(op))
        expandCall(op, "StreamDestroy");
      else if (auto s = dyn_cast<enzymexla::GPUDeviceSynchronizeOp>(op))
        expandDeviceSynchronize(s);
      else if (auto l = dyn_cast<enzymexla::GPUGraphLaunchOp>(op))
        expandGraphLaunch(l);
      else
        expandCall(op, "GraphExecDestroy");
    }
    return success(!broken);
  }

private:
  ModuleOp module;
  StringRef backend;
  MLIRContext *ctx;
  Type ptr;
  bool broken = false;

  Type i1() const { return IntegerType::get(ctx, 1); }
  Type i32() const { return IntegerType::get(ctx, 32); }
  Type i64() const { return IntegerType::get(ctx, 64); }

  Value cst(OpBuilder &b, Location loc, Type type, int64_t v) const {
    return LLVM::ConstantOp::create(b, loc, type, b.getIntegerAttr(type, v));
  }
  Value null(OpBuilder &b, Location loc, Type type) const {
    return LLVM::ZeroOp::create(b, loc, type);
  }
  Value isZero(OpBuilder &b, Location loc, Value v) const {
    return LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, v,
                                cst(b, loc, v.getType(), 0));
  }
  Value notNull(OpBuilder &b, Location loc, Value p) const {
    return LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ne, p,
                                null(b, loc, p.getType()));
  }
  Value both(OpBuilder &b, Location loc, Value x, Value y) const {
    return LLVM::AndOp::create(b, loc, x, y);
  }

  /// Emit a CUDA or HIP runtime call returning an i32 status.
  /// hipGraphInstantiateWithFlags takes cudaGraphInstantiate's arguments.
  Value call(OpBuilder &b, Location loc, StringRef suffix, ValueRange args) {
    std::string fn = ((backend == "rocm" ? "hip" : "cuda") + suffix).str();
    if (suffix == "GraphInstantiate" && backend == "rocm")
      fn = "hipGraphInstantiateWithFlags";
    SmallVector<Type> types(args.getTypes());
    FailureOr<LLVM::LLVMFuncOp> f =
        LLVM::lookupOrCreateFn(b, module, fn, types, i32());
    if (::mlir::failed(f)) {
      module.emitError() << fn << " is declared with other types";
      broken = true;
      return cst(b, loc, i32(), -1);
    }
    return LLVM::CallOp::create(b, loc, *f, args).getResult();
  }

  /// Allocate `count` values of `type` in the nearest isolated op or
  /// allocation scope other than scf.for, so that loop iterations reuse the
  /// slot. Each expansion writes its slots before reading them.
  Value slot(Operation *at, Type type, int64_t count = 1) {
    Operation *inScope = at;
    while (Operation *parent = inScope->getParentOp()) {
      if (parent->mightHaveTrait<OpTrait::IsIsolatedFromAbove>() ||
          (parent->mightHaveTrait<OpTrait::AutomaticAllocationScope>() &&
           !isa<scf::ForOp>(parent)))
        break;
      inScope = parent;
    }
    assert(inScope->getParentOp() &&
           "stream and graph ops must be inside a function");
    OpBuilder b = OpBuilder::atBlockBegin(&inScope->getParentRegion()->front());
    Location loc = at->getLoc();
    return LLVM::AllocaOp::create(b, loc, ptr, type, cst(b, loc, i64(), count));
  }

  Value choose(OpBuilder &b, Location loc, Value cond, Type type,
               function_ref<Value(OpBuilder &)> then,
               function_ref<Value(OpBuilder &)> otherwise) {
    auto ifOp = scf::IfOp::create(b, loc, TypeRange{type}, cond,
                                  /*withElseRegion=*/true);
    OpBuilder t = OpBuilder::atBlockEnd(ifOp.thenBlock());
    scf::YieldOp::create(t, loc, then(t));
    OpBuilder e = OpBuilder::atBlockEnd(ifOp.elseBlock());
    scf::YieldOp::create(e, loc, otherwise(e));
    return ifOp.getResult(0);
  }

  void when(OpBuilder &b, Location loc, Value cond,
            function_ref<void(OpBuilder &)> then) {
    auto ifOp = scf::IfOp::create(b, loc, cond, /*withElseRegion=*/false);
    OpBuilder t(ifOp.thenBlock()->getTerminator());
    then(t);
  }

  /// Run `obtain` only with a clear last-error state. Otherwise return zero.
  Value unlessPending(OpBuilder &b, Location loc, Type type,
                      function_ref<Value(OpBuilder &)> obtain) {
    Value last = call(b, loc, "PeekAtLastError", {});
    Value pending = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ne, last,
                                         cst(b, loc, i32(), 0));
    return choose(
        b, loc, pending, type, [&](OpBuilder &x) { return null(x, loc, type); },
        obtain);
  }

  Value checked(OpBuilder &b, Location loc, Value status, Value slotted,
                Type type) {
    return choose(
        b, loc, isZero(b, loc, status), type,
        [&](OpBuilder &x) -> Value {
          return LLVM::LoadOp::create(x, loc, type, slotted);
        },
        [&](OpBuilder &x) {
          call(x, loc, "GetLastError", {});
          return null(x, loc, type);
        });
  }

  void expandStreamCreate(enzymexla::GPUStreamCreateOp op) {
    Location loc = op.getLoc();
    Value out = slot(op, ptr);
    OpBuilder b(op);
    Value stream = unlessPending(b, loc, ptr, [&](OpBuilder &x) {
      LLVM::StoreOp::create(x, loc, null(x, loc, ptr), out);
      Value status =
          call(x, loc, "StreamCreateWithFlags", {out, cst(x, loc, i32(), 1)});
      return checked(x, loc, status, out, ptr);
    });
    op.getStream().replaceAllUsesWith(stream);
    op.erase();
  }

  void expandTryAlloc(enzymexla::GPUTryAllocOp op) {
    Location loc = op.getLoc();
    Type type = op.getPtr().getType();
    Value out = slot(op, ptr);
    OpBuilder b(op);
    Value p = unlessPending(b, loc, type, [&](OpBuilder &x) {
      LLVM::StoreOp::create(x, loc, null(x, loc, ptr), out);
      Value bytes = arith::IndexCastOp::create(x, loc, i64(), op.getBytes());
      Value status = call(x, loc, "Malloc", {out, bytes});
      return checked(x, loc, status, out, type);
    });
    op.getPtr().replaceAllUsesWith(p);
    op.erase();
  }

  /// Set the next launch's dependencies to the nodes with nonnegative IDs.
  /// A missing node or a failed update clears `ok`.
  void expandDependencies(enzymexla::GPUCaptureDependenciesOp op, Value ok) {
    Location loc = op.getLoc();
    size_t n = op.getIds().size();
    Value array = slot(op, ptr, std::max<size_t>(n, 1));
    OpBuilder b(op);
    Value end = cst(b, loc, i64(), 0);
    Value present = cst(b, loc, i1(), 1);
    for (Value id : op.getIds()) {
      Value i = arith::IndexCastOp::create(b, loc, i64(), id);
      Value valid = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::sge, i,
                                         cst(b, loc, i64(), 0));
      Value safe =
          LLVM::SelectOp::create(b, loc, valid, i, cst(b, loc, i64(), 0));
      Value from = LLVM::GEPOp::create(b, loc, ptr, ptr, op.getNodes(),
                                       ValueRange{safe});
      Value node = LLVM::LoadOp::create(b, loc, ptr, from);
      Value known = notNull(b, loc, node);
      Value to = LLVM::GEPOp::create(b, loc, ptr, ptr, array, ValueRange{end});
      LLVM::StoreOp::create(b, loc, node, to);
      Value take = both(b, loc, valid, known);
      end = LLVM::AddOp::create(b, loc, end,
                                LLVM::ZExtOp::create(b, loc, i64(), take));
      Value invalid = LLVM::XOrOp::create(b, loc, valid, cst(b, loc, i1(), 1));
      present =
          both(b, loc, present, LLVM::OrOp::create(b, loc, invalid, known));
    }
    Value status = call(b, loc, "StreamUpdateCaptureDependencies",
                        {op.getStream(), array, end, cst(b, loc, i32(), 1)});
    Value good = both(b, loc, isZero(b, loc, status), present);
    Value prev = LLVM::LoadOp::create(b, loc, i1(), ok);
    LLVM::StoreOp::create(b, loc, both(b, loc, prev, good), ok);
    op.erase();
  }

  /// Store at `id` the capture's single dependency, which after a launch is
  /// its node, or null with `ok` cleared if the query does not give one.
  void expandRecord(enzymexla::GPUCaptureRecordOp op, Value ok) {
    Location loc = op.getLoc();
    Value statusOut = slot(op, i32());
    Value depsOut = slot(op, ptr);
    Value countOut = slot(op, i64());
    Value nullCell = slot(op, ptr);
    OpBuilder b(op);
    LLVM::StoreOp::create(b, loc, cst(b, loc, i32(), 0), statusOut);
    LLVM::StoreOp::create(b, loc, null(b, loc, ptr), depsOut);
    LLVM::StoreOp::create(b, loc, cst(b, loc, i64(), 0), countOut);
    LLVM::StoreOp::create(b, loc, null(b, loc, ptr), nullCell);
    Value none = null(b, loc, ptr);
    Value status =
        call(b, loc, "StreamGetCaptureInfo_v2",
             {op.getStream(), statusOut, none, none, depsOut, countOut});
    Value captureStatus = LLVM::LoadOp::create(b, loc, i32(), statusOut);
    Value active = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq,
                                        captureStatus, cst(b, loc, i32(), 1));
    Value list = LLVM::LoadOp::create(b, loc, ptr, depsOut);
    Value count = LLVM::LoadOp::create(b, loc, i64(), countOut);
    Value one = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, count,
                                     cst(b, loc, i64(), 1));
    Value capturing = both(b, loc, isZero(b, loc, status), active);
    Value good =
        both(b, loc, capturing, both(b, loc, one, notNull(b, loc, list)));
    Value from = LLVM::SelectOp::create(b, loc, good, list, nullCell);
    Value node = LLVM::LoadOp::create(b, loc, ptr, from);
    Value id = arith::IndexCastOp::create(b, loc, i64(), op.getId());
    Value to =
        LLVM::GEPOp::create(b, loc, ptr, ptr, op.getNodes(), ValueRange{id});
    LLVM::StoreOp::create(b, loc, node, to);
    Value prev = LLVM::LoadOp::create(b, loc, i1(), ok);
    LLVM::StoreOp::create(b, loc, both(b, loc, prev, good), ok);
    op.erase();
  }

  /// Run the region under relaxed capture. Return an executable graph only
  /// if capture, instantiation and all dependency and record ops succeed.
  void expandCapture(enzymexla::GPUGraphCaptureOp op) {
    Location loc = op.getLoc();
    Value ok = slot(op, i1());
    SmallVector<Operation *> inner;
    op.getRegion().walk([&](Operation *x) {
      if (isa<enzymexla::GPUCaptureDependenciesOp,
              enzymexla::GPUCaptureRecordOp>(x))
        inner.push_back(x);
    });
    for (Operation *x : inner) {
      if (auto d = dyn_cast<enzymexla::GPUCaptureDependenciesOp>(x))
        expandDependencies(d, ok);
      else
        expandRecord(cast<enzymexla::GPUCaptureRecordOp>(x), ok);
    }
    Value graphOut = slot(op, ptr);
    Value execOut = slot(op, ptr);
    Value stream = op.getStream();
    OpBuilder b(op);
    Value exec = unlessPending(b, loc, ptr, [&](OpBuilder &x) {
      Value began = isZero(
          x, loc,
          call(x, loc, "StreamBeginCapture", {stream, cst(x, loc, i32(), 2)}));
      Value captured = choose(
          x, loc, began, ptr,
          [&](OpBuilder &y) {
            LLVM::StoreOp::create(y, loc, cst(y, loc, i1(), 1), ok);
            Block &body = op.getRegion().front();
            Block *into = y.getInsertionBlock();
            into->getOperations().splice(into->end(), body.getOperations(),
                                         body.begin(), std::prev(body.end()));
            LLVM::StoreOp::create(y, loc, null(y, loc, ptr), graphOut);
            Value ended = isZero(
                y, loc, call(y, loc, "StreamEndCapture", {stream, graphOut}));
            Value graph = LLVM::LoadOp::create(y, loc, ptr, graphOut);
            Value haveGraph = notNull(y, loc, graph);
            Value made = choose(
                y, loc, both(y, loc, ended, haveGraph), ptr,
                [&](OpBuilder &z) {
                  LLVM::StoreOp::create(z, loc, null(z, loc, ptr), execOut);
                  Value inst =
                      isZero(z, loc,
                             call(z, loc, "GraphInstantiate",
                                  {execOut, graph, cst(z, loc, i64(), 0)}));
                  Value e = LLVM::LoadOp::create(z, loc, ptr, execOut);
                  Value built = both(z, loc, inst, notNull(z, loc, e));
                  Value all = LLVM::LoadOp::create(z, loc, i1(), ok);
                  Value lacking =
                      LLVM::XOrOp::create(z, loc, all, cst(z, loc, i1(), 1));
                  when(z, loc, both(z, loc, built, lacking), [&](OpBuilder &w) {
                    call(w, loc, "GraphExecDestroy", {e});
                  });
                  Value complete = both(z, loc, built, all);
                  return LLVM::SelectOp::create(z, loc, complete, e,
                                                null(z, loc, ptr))
                      .getResult();
                },
                [&](OpBuilder &z) { return null(z, loc, ptr); });
            when(y, loc, haveGraph,
                 [&](OpBuilder &w) { call(w, loc, "GraphDestroy", {graph}); });
            return made;
          },
          [&](OpBuilder &y) { return null(y, loc, ptr); });
      Value lost = LLVM::ICmpOp::create(x, loc, LLVM::ICmpPredicate::eq,
                                        captured, null(x, loc, ptr));
      when(x, loc, lost,
           [&](OpBuilder &w) { call(w, loc, "GetLastError", {}); });
      return captured;
    });
    op.getGraph().replaceAllUsesWith(exec);
    op.erase();
  }

  /// Return whether device synchronization succeeded. Errors stay pending.
  void expandDeviceSynchronize(enzymexla::GPUDeviceSynchronizeOp op) {
    OpBuilder b(op);
    Location loc = op.getLoc();
    Value ok = isZero(b, loc, call(b, loc, "DeviceSynchronize", {}));
    op.getOk().replaceAllUsesWith(ok);
    op.erase();
  }

  /// Return whether submission succeeded, clearing its error for fallback.
  void expandGraphLaunch(enzymexla::GPUGraphLaunchOp op) {
    OpBuilder b(op);
    Location loc = op.getLoc();
    Value launched = unlessPending(b, loc, i1(), [&](OpBuilder &x) {
      Value ok = isZero(
          x, loc, call(x, loc, "GraphLaunch", {op.getGraph(), op.getStream()}));
      Value failed = LLVM::XOrOp::create(x, loc, ok, cst(x, loc, i1(), 1));
      when(x, loc, failed,
           [&](OpBuilder &w) { call(w, loc, "GetLastError", {}); });
      return ok;
    });
    op.getLaunched().replaceAllUsesWith(launched);
    op.erase();
  }

  /// Discard the call status and leave the runtime's last-error state intact.
  void expandCall(Operation *op, StringRef suffix) {
    OpBuilder b(op);
    call(b, op->getLoc(), suffix, op->getOperands());
    op->erase();
  }
};

/// A rewrite pattern to convert gpu.alloc operations into a GPU runtime
/// call. Currently it supports CUDA, ROCM, CPU, and XLA.
template <bool cStyle>
class ConvertDeallocOpToGpuRuntimeCallPattern
    : public ConvertOpToGpuRuntimeCallPattern<gpu::DeallocOp> {
public:
  /// The attribute name to use instead of `gpu.kernel`.
  StringRef backend;

  ConvertDeallocOpToGpuRuntimeCallPattern(LLVMTypeConverter &typeConverter,
                                          StringRef backend)
      : ConvertOpToGpuRuntimeCallPattern<gpu::DeallocOp>(typeConverter),
        backend(backend) {}

private:
  LogicalResult
  matchAndRewrite(gpu::DeallocOp deallocOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    MemRefType memRefType = deallocOp.getMemref().getType();

    if (failed(areAllLLVMTypes(deallocOp, adaptor.getOperands(), rewriter)) ||
        !isConvertibleAndHasIdentityMaps(memRefType))
      return failure();

    auto loc = deallocOp.getLoc();

    if (deallocOp.getAsyncToken())
      return rewriter.notifyMatchFailure(deallocOp, "Async free not supported");

    auto ptr = adaptor.getMemref();

    if (failed(isAsyncWithNoDependency(rewriter, deallocOp)))
      return failure();

    auto i32 = rewriter.getIntegerType(32);
    auto moduleOp = deallocOp->getParentOfType<ModuleOp>();

    auto ptrty = LLVM::LLVMPointerType::get(rewriter.getContext());

    if (backend == "cuda") {

      Type tys[] = {ptrty};
      auto cudaFreeFn =
          LLVM::lookupOrCreateFn(rewriter, moduleOp, "cudaFree", tys, i32);
      if (failed(cudaFreeFn)) {
        llvm::errs() << " cudafree already exists with different types\n";
        return failure();
      }

      Value ptr_arg = ptr;
      if (ptr.getType() != ptrty) {
        if (isa<LLVM::LLVMPointerType>(ptr.getType())) {
          ptr_arg = LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrty, ptr);
        } else {
          ptr_arg = LLVM::BitcastOp::create(rewriter, loc, ptrty, ptr);
        }
      }

      Value args[] = {
          ptr_arg,
      };
      LLVM::CallOp::create(rewriter, loc, cudaFreeFn.value(), args);
    } else if (backend == "rocm") {
      Type tys[] = {ptrty};
      auto hipFreeFn =
          LLVM::lookupOrCreateFn(rewriter, moduleOp, "hipFree", tys, i32);

      if (failed(hipFreeFn)) {
        llvm::errs() << " hipfree already exists with different types\n";
        return failure();
      }
      Value ptr_arg = ptr;
      if (ptr.getType() != ptrty) {
        if (isa<LLVM::LLVMPointerType>(ptr.getType())) {
          ptr_arg = LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrty, ptr);
        } else {
          ptr_arg = LLVM::BitcastOp::create(rewriter, loc, ptrty, ptr);
        }
      }
      Value args[] = {
          ptr_arg,
      };
      LLVM::CallOp::create(rewriter, loc, hipFreeFn.value(), args);

    } else if (backend.starts_with("cpu")) {

      FailureOr<LLVM::LLVMFuncOp> freeFunc =
          LLVM::lookupOrCreateFreeFn(rewriter, moduleOp);

      if (failed(freeFunc)) {
        llvm::errs() << " free already exists with different types\n";
        return failure();
      }

      auto ptrty = LLVM::LLVMPointerType::get(rewriter.getContext());
      Value ptr_arg = ptr;
      if (ptr.getType() != ptrty) {
        if (isa<LLVM::LLVMPointerType>(ptr.getType())) {
          ptr_arg = LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrty, ptr);
        } else {
          ptr_arg = LLVM::BitcastOp::create(rewriter, loc, ptrty, ptr);
        }
      }

      Value args[] = {
          ptr_arg,
      };
      LLVM::CallOp::create(rewriter, loc, freeFunc.value(), args);
    } else if (backend.starts_with("xla")) {
      auto ptrty = LLVM::LLVMPointerType::get(rewriter.getContext());

      // handle, ptr
      Type tys[] = {ptrty, ptrty};

      auto xlaFreeFn = LLVM::lookupOrCreateFn(
          rewriter, moduleOp, "reactantXLAFree", tys,
          LLVM::LLVMVoidType::get(moduleOp->getContext()));
      if (failed(xlaFreeFn)) {
        llvm::errs() << " xlaMalloc already exists with different types\n";
        return failure();
      }

      auto xdata = insertXLAInitDeinit(moduleOp, backend, rewriter);

      Value ptr_arg = ptr;
      if (ptr.getType() != ptrty) {
        if (isa<LLVM::LLVMPointerType>(ptr.getType())) {
          ptr_arg = LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrty, ptr);
        } else {
          ptr_arg = LLVM::BitcastOp::create(rewriter, loc, ptrty, ptr);
        }
      }

      Value args[] = {xdata, ptr_arg};

      LLVM::CallOp::create(rewriter, loc, xlaFreeFn.value(), args);
    } else {
      llvm::errs() << " unknown backend: " << backend << "\n";
      return failure();
    }

    rewriter.eraseOp(deallocOp);

    return success();
  }
};

template <bool cStyle>
class ConvertXLAWrapperPattern
    : public ConvertOpToGpuRuntimeCallPattern<enzymexla::XLAWrapperOp> {
public:
  /// The attribute name to use instead of `gpu.kernel`.
  StringRef backend;

  ConvertXLAWrapperPattern(LLVMTypeConverter &typeConverter, StringRef backend)
      : ConvertOpToGpuRuntimeCallPattern<enzymexla::XLAWrapperOp>(
            typeConverter),
        backend(backend) {}

private:
  LogicalResult
  matchAndRewrite(enzymexla::XLAWrapperOp wrap, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    if (failed(areAllLLVMTypes(wrap, adaptor.getOperands(), rewriter)))
      return failure();

    auto loc = wrap.getLoc();

    auto i64 = rewriter.getIntegerType(64);

    auto fn = cast<FunctionOpInterface>(
        SymbolTable::lookupNearestSymbolFrom(wrap, wrap.getFn()));

    // Every launch site of a kernel lowers through here, and separate
    // instantiations often raise to identical functions. The runtime renames
    // the parsed function to `main` anyway, so print under a fixed name and
    // key the embedded module by its content: every site of every identical
    // kernel shares one copy (and one runtime executable-cache entry).
    std::string str;
    {
      Operation *cloned = fn->clone();
      cloned->setAttr(SymbolTable::getSymbolAttrName(),
                      rewriter.getStringAttr("reactant_kernel"));
      llvm::raw_string_ostream stream(str);
      stream << *cloned << "\n" << '\0';
      cloned->erase();
    }
    llvm::MD5 md5;
    md5.update(str);
    llvm::MD5::MD5Result res;
    md5.final(res);
    SmallString<32> hex;
    llvm::MD5::stringifyResult(res, hex);
    std::string modName = ("xlamod$" + hex).str();
    Value stringval;
    if (auto existing = SymbolTable::lookupNearestSymbolFrom<LLVM::GlobalOp>(
            wrap, rewriter.getStringAttr(modName))) {
      stringval = LLVM::AddressOfOp::create(rewriter, loc, existing);
    } else {
      stringval = mlir::LLVM::createGlobalString(loc, rewriter, modName, str,
                                                 LLVM::Linkage::Internal);
    }

    auto ptrty = LLVM::LLVMPointerType::get(rewriter.getContext());

    auto zero = LLVM::ConstantOp::create(rewriter, loc, i64,
                                         rewriter.getI64IntegerAttr(0));

    size_t numSpec = wrap.getNumSpecialized();
    assert(numSpec <= adaptor.getInputs().size());
    size_t numBuf = adaptor.getInputs().size() - numSpec;

    auto nargs = LLVM::ConstantOp::create(rewriter, loc, i64,
                                          rewriter.getI64IntegerAttr(numBuf));

    auto AT = LLVM::LLVMArrayType::get(i64, numBuf);
    auto CT = LLVM::LLVMArrayType::get(i64, numSpec ? numSpec : 1);

    Value argsPtr, constsPtr = nullptr;
    {
      Block *allocaBlock = enzyme::getAllocaBlock(wrap);
      assert(allocaBlock &&
             "XLAWrapperOp must be inside a function or allocation scope");
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(allocaBlock);
      auto one_entry = LLVM::ConstantOp::create(rewriter, loc, i64,
                                                rewriter.getI64IntegerAttr(1));
      argsPtr = LLVM::AllocaOp::create(rewriter, loc, ptrty, AT, one_entry);
      if (numSpec)
        constsPtr = LLVM::AllocaOp::create(rewriter, loc, ptrty, CT, one_entry);
    }

    for (size_t i = 0; i < numBuf; i++) {
      auto idx = LLVM::ConstantOp::create(rewriter, loc, i64,
                                          rewriter.getI64IntegerAttr(i));
      Value idxs[] = {zero, idx};

      auto gep = LLVM::GEPOp::create(rewriter, loc, ptrty, AT, argsPtr, idxs);

      LLVM::StoreOp::create(rewriter, loc, adaptor.getInputs()[i], gep);
    }
    for (size_t i = 0; i < numSpec; i++) {
      auto idx = LLVM::ConstantOp::create(rewriter, loc, i64,
                                          rewriter.getI64IntegerAttr(i));
      Value idxs[] = {zero, idx};
      auto gep = LLVM::GEPOp::create(rewriter, loc, ptrty, CT, constsPtr, idxs);
      Value v = adaptor.getInputs()[numBuf + i];
      if (v.getType() != i64) {
        if (isa<IndexType>(v.getType()))
          v = arith::IndexCastOp::create(rewriter, loc, i64, v);
        else if (auto it = dyn_cast<IntegerType>(v.getType()))
          v = it.getWidth() < 64
                  ? (Value)arith::ExtSIOp::create(rewriter, loc, i64, v)
                  : (Value)arith::TruncIOp::create(rewriter, loc, i64, v);
      }
      LLVM::StoreOp::create(rewriter, loc, v, gep);
    }

    auto moduleOp = wrap->getParentOfType<ModuleOp>();
    auto xdata = insertXLAInitDeinit(moduleOp, backend, rewriter);

    // Without specialized scalars the constant pointer is simply null.
    if (!constsPtr)
      constsPtr = LLVM::ZeroOp::create(rewriter, loc, ptrty);
    auto nconsts = LLVM::ConstantOp::create(
        rewriter, loc, i64, rewriter.getI64IntegerAttr(numSpec));
    // handle, module, nargs, argptr, nconsts, constptr
    Type tys[] = {ptrty, ptrty, i64, ptrty, i64, ptrty};
    auto xlaExecFn = LLVM::lookupOrCreateFn(
        rewriter, moduleOp, "reactantXLAExec", tys,
        LLVM::LLVMVoidType::get(moduleOp->getContext()), true);
    if (failed(xlaExecFn)) {
      llvm::errs() << " reactantXLAExec already exists with different types\n";
      return failure();
    }
    Value args[6] = {xdata, stringval, nargs, argsPtr, nconsts, constsPtr};
    LLVM::CallOp::create(rewriter, loc, xlaExecFn.value(), args);

    wrap.setFnAttr(
        FlatSymbolRefAttr::get(rewriter.getStringAttr("<undefined>")));

    bool baduser = false;
    auto uses =
        SymbolTable::getSymbolUses(fn.getOperation(), fn->getParentOp());
    for (auto use : *uses) {
      if (use.getUser() == wrap)
        continue;
      baduser = true;
    }
    if (!baduser)
      rewriter.eraseOp(fn.getOperation());

    rewriter.eraseOp(wrap);

    return success();
  }
};

struct ReplaceErrOpWithSuccess : public OpRewritePattern<GPUErrorOp> {
  using OpRewritePattern<GPUErrorOp>::OpRewritePattern;
  const char *PATTERN = "lower-gpu-alternatives";

  LogicalResult matchAndRewrite(GPUErrorOp errOp,
                                PatternRewriter &rewriter) const override {
    rewriter.setInsertionPoint(errOp);
    if (errOp->getRegions()[0].hasOneBlock()) {
      rewriter.eraseOp(errOp.getBody()->getTerminator());
      rewriter.inlineBlockBefore(errOp.getBody(), errOp);
      rewriter.setInsertionPoint(errOp);
    } else {
      auto *condBlock = rewriter.getInsertionBlock();
      auto opPosition = rewriter.getInsertionPoint();
      auto *remainingOpsBlock = rewriter.splitBlock(condBlock, opPosition);

      auto &region = errOp.getRegion();
      rewriter.setInsertionPointToEnd(condBlock);
      cf::BranchOp::create(rewriter, errOp.getLoc(), &region.front());

      for (Block &block : errOp->getRegions()[0]) {
        if (auto terminator =
                dyn_cast<enzymexla::PolygeistYieldOp>(block.getTerminator())) {
          ValueRange terminatorOperands = terminator->getOperands();
          rewriter.setInsertionPointToEnd(&block);
          cf::BranchOp::create(rewriter, errOp.getLoc(), remainingOpsBlock,
                               terminatorOperands);
          rewriter.eraseOp(terminator);
        }
      }
      rewriter.inlineRegionBefore(region, remainingOpsBlock);
    }
    auto zero = arith::ConstantIndexOp::create(rewriter, errOp->getLoc(), 0);
    rewriter.replaceOp(errOp, zero->getResults());
    return success();
  }
};

static int64_t flatBlockSize(DenseI32ArrayAttr dims) {
  if (dims.empty())
    return 0;
  int64_t flat = 1;
  for (int32_t dim : dims.asArrayRef()) {
    if (dim <= 0 || flat > std::numeric_limits<int32_t>::max() / dim)
      return 0;
    flat *= dim;
  }
  return flat;
}

/// Pattern for gpu function declarations and definitions.
struct GPUFuncOpLowering : public ConvertOpToLLVMPattern<gpu::GPUFuncOp> {
private:
  /// The address spcae to use for `alloca`s in private memory.
  unsigned allocaAddrSpace;

  /// The attribute name to use instead of `gpu.kernel`.
  StringAttr kernelAttributeName;

public:
  using ConvertOpToLLVMPattern<gpu::GPUFuncOp>::ConvertOpToLLVMPattern;

  GPUFuncOpLowering(LLVMTypeConverter &converter, unsigned allocaAddrSpace,
                    StringAttr kernelAttributeName,
                    PatternBenefit benefit = PatternBenefit(1))
      : ConvertOpToLLVMPattern<gpu::GPUFuncOp>(converter, benefit),
        allocaAddrSpace(allocaAddrSpace),
        kernelAttributeName(kernelAttributeName) {}

  LogicalResult
  matchAndRewrite(gpu::GPUFuncOp gpuFuncOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = gpuFuncOp.getLoc();

    SmallVector<LLVM::GlobalOp, 3> workgroupBuffers;
    workgroupBuffers.reserve(gpuFuncOp.getNumWorkgroupAttributions());
    for (const auto &en :
         llvm::enumerate(gpuFuncOp.getWorkgroupAttributionBBArgs())) {
      Value attribution = en.value();

      auto type = dyn_cast<MemRefType>(attribution.getType());
      assert(type && type.hasStaticShape() && "unexpected type in attribution");

      uint64_t numElements = type.getNumElements();

      auto elementType = typeConverter->convertType(type.getElementType());
      auto arrayType = LLVM::LLVMArrayType::get(elementType, numElements);
      std::string name = std::string(
          llvm::formatv("__wg_{0}_{1}", gpuFuncOp.getName(), en.index()));
      auto globalOp = LLVM::GlobalOp::create(
          rewriter, gpuFuncOp.getLoc(), arrayType, /*isConstant=*/false,
          LLVM::Linkage::Internal, name, /*value=*/Attribute(),
          /*alignment=*/0,
          static_cast<unsigned>(gpu::GPUDialect::getWorkgroupAddressSpace()));
      workgroupBuffers.push_back(globalOp);
    }

    auto typePair = convertFunctionType(gpuFuncOp, *typeConverter);
    if (!typePair)
      return rewriter.notifyMatchFailure(gpuFuncOp->getLoc(),
                                         "failed to convert signature");

    auto [funcType, signatureConversion] = *typePair;

    // Create the new function operation. Only copy those attributes that are
    // not specific to function modeling.
    SmallVector<NamedAttribute> attributes;
    for (const auto &attr : gpuFuncOp->getAttrs()) {
      if (attr.getName() == SymbolTable::getSymbolAttrName() ||
          attr.getName() == gpuFuncOp.getFunctionTypeAttrName() ||
          attr.getName() == gpuFuncOp.getWorkgroupAttributionsAttrName())
        continue;
      attributes.push_back(attr);
    }
    // Add a dialect specific kernel attribute in addition to GPU kernel
    // attribute. The former is necessary for further translation while the
    // latter is expected by gpu.launch_func.
    if (gpuFuncOp.isKernel()) {
      attributes.emplace_back(kernelAttributeName, rewriter.getUnitAttr());
      if (kernelAttributeName == NVVM::NVVMDialect::getKernelFuncAttrName()) {
        if (auto blockSize = gpuFuncOp.getKnownBlockSizeAttr();
            blockSize &&
            !gpuFuncOp->hasAttr(NVVM::NVVMDialect::getMaxntidAttrName()))
          attributes.emplace_back(
              StringAttr::get(rewriter.getContext(),
                              NVVM::NVVMDialect::getMaxntidAttrName()),
              blockSize);
      } else if (kernelAttributeName ==
                 ROCDL::ROCDLDialect::getKernelFuncAttrName()) {
        // MLIR's ROCDL translation defaults kernels without a workgroup size
        // bound to amdgpu-flat-work-group-size="1,256" (OpenCL's default),
        // causing HIP to reject launches with >256 threads. Emit the exact
        // bound when known, or HIP's 1024-thread default otherwise.
        auto flatAttrName = ROCDL::ROCDLDialect::getFlatWorkGroupSizeAttrName();
        if (!gpuFuncOp->hasAttr(flatAttrName) &&
            !gpuFuncOp->hasAttr("rocdl.max_flat_work_group_size") &&
            !gpuFuncOp->hasAttr(
                ROCDL::ROCDLDialect::getReqdWorkGroupSizeAttrName())) {
          std::string flatRange = "1,1024";
          if (auto blockSize = gpuFuncOp.getKnownBlockSizeAttr()) {
            if (int64_t flat = flatBlockSize(blockSize); flat > 0)
              flatRange = std::to_string(flat) + "," + std::to_string(flat);
          } else if (auto maxntid = gpuFuncOp->getAttrOfType<DenseI32ArrayAttr>(
                         NVVM::NVVMDialect::getMaxntidAttrName())) {
            if (int64_t flat = flatBlockSize(maxntid); flat > 0)
              flatRange = "1," + std::to_string(flat);
          }
          attributes.emplace_back(
              StringAttr::get(rewriter.getContext(), flatAttrName),
              rewriter.getStringAttr(flatRange));
        }
      }
    }
    auto llvmFuncOp = LLVM::LLVMFuncOp::create(
        rewriter, gpuFuncOp.getLoc(), gpuFuncOp.getName(), funcType,
        LLVM::Linkage::External, /*dsoLocal*/ false, /*cconv*/ LLVM::CConv::C,
        /*comdat=*/nullptr, attributes);

    {
      // Insert operations that correspond to converted workgroup and private
      // memory attributions to the body of the function. This must operate on
      // the original function, before the body region is inlined in the new
      // function to maintain the relation between block arguments and the
      // parent operation that assigns their semantics.
      OpBuilder::InsertionGuard guard(rewriter);

      // Rewrite workgroup memory attributions to addresses of global buffers.
      rewriter.setInsertionPointToStart(&gpuFuncOp.front());
      unsigned numProperArguments = gpuFuncOp.getNumArguments();

      for (const auto &en : llvm::enumerate(workgroupBuffers)) {
        LLVM::GlobalOp global = en.value();
        Value memory = LLVM::AddressOfOp::create(rewriter, loc, global);

        // Build a memref descriptor pointing to the buffer to plug with the
        // existing memref infrastructure. This may use more registers than
        // otherwise necessary given that memref sizes are fixed, but we can try
        // and canonicalize that away later.
        Value attribution =
            gpuFuncOp.getWorkgroupAttributionBBArgs()[en.index()];
        auto type = cast<MemRefType>(attribution.getType());
        Value descr = MemRefDescriptor::fromStaticShape(
            rewriter, loc, *getTypeConverter(), type, memory);
        signatureConversion.remapInput(numProperArguments + en.index(), descr);
      }

      // Rewrite private memory attributions to alloca'ed buffers.
      unsigned numWorkgroupAttributions =
          gpuFuncOp.getNumWorkgroupAttributions();
      auto int64Ty = IntegerType::get(rewriter.getContext(), 64);
      for (const auto &en :
           llvm::enumerate(gpuFuncOp.getPrivateAttributions())) {
        Value attribution = en.value();
        auto type = cast<MemRefType>(attribution.getType());
        assert(type && type.hasStaticShape() &&
               "unexpected type in attribution");

        // Explicitly drop memory space when lowering private memory
        // attributions since NVVM models it as `alloca`s in the default
        // memory space and does not support `alloca`s with addrspace(5).
        auto ptrType =
            LLVM::LLVMPointerType::get(type.getContext(), allocaAddrSpace);
        Value numElements = LLVM::ConstantOp::create(
            rewriter, gpuFuncOp.getLoc(), int64Ty, type.getNumElements());
        Value allocated =
            LLVM::AllocaOp::create(rewriter, gpuFuncOp.getLoc(), ptrType,
                                   type.getElementType(), numElements,
                                   /*alignment=*/0);
        Value descr = MemRefDescriptor::fromStaticShape(
            rewriter, loc, *getTypeConverter(), type, allocated);
        signatureConversion.remapInput(
            numProperArguments + numWorkgroupAttributions + en.index(), descr);
      }
    }

    // Move the region to the new function, update the entry block signature.
    rewriter.inlineRegionBefore(gpuFuncOp.getBody(), llvmFuncOp.getBody(),
                                llvmFuncOp.end());
    if (failed(rewriter.convertRegionTypes(
            &llvmFuncOp.getBody(), *typeConverter, &signatureConversion)))
      return rewriter.notifyMatchFailure(
          gpuFuncOp->getLoc(), "failed to apply signature conversion");
    rewriter.eraseOp(gpuFuncOp);
    return success();
  }
};

static LogicalResult
isAsyncWithZeroDependencies(ConversionPatternRewriter &rewriter,
                            gpu::AsyncOpInterface op) {
  if (op.getAsyncDependencies().size() != 0)
    return rewriter.notifyMatchFailure(
        op, "Can only convert with exactly one async dependency.");

  if (!op.getAsyncToken())
    return rewriter.notifyMatchFailure(op, "Can convert only async version.");

  return success();
}

/// Pattern for function declarations and definitions.
struct FuncOpLowering : public ConvertOpToLLVMPattern<func::FuncOp> {
public:
  using ConvertOpToLLVMPattern<func::FuncOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp funcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool anyStablehlo =
        funcOp
            ->walk([](Operation *op) -> WalkResult {
              if (op->getDialect()->getNamespace() == "stablehlo")
                return WalkResult::interrupt();
              return WalkResult::advance();
            })
            .wasInterrupted();

    if (anyStablehlo) {
      if (SymbolTable::symbolKnownUseEmpty(funcOp, funcOp->getParentOp())) {
        rewriter.eraseOp(funcOp);
        return success();
      }
      return failure();
    }

    auto typePair = convertFunctionType(funcOp, *typeConverter);
    if (!typePair)
      return rewriter.notifyMatchFailure(funcOp->getLoc(),
                                         "failed to convert signature");

    auto [convertedType, conversionSignature] = *typePair;
    SmallVector<NamedAttribute> attributes = convertFuncAttributes(
        funcOp, *typeConverter, conversionSignature, rewriter);

    LLVM::Linkage linkage = LLVM::Linkage::External;
    if (funcOp->hasAttr(kLLVMLinkageAttrName)) {
      auto attr =
          cast<mlir::LLVM::LinkageAttr>(funcOp->getAttr(kLLVMLinkageAttrName));
      linkage = attr.getLinkage();
    }
    auto cconv = LLVM::CConv::C;
    if (funcOp->hasAttr(kLLVMCConvAttrName)) {
      auto attr =
          cast<mlir::LLVM::CConvAttr>(funcOp->getAttr(kLLVMCConvAttrName));
      cconv = attr.getCallingConv();
    }
    auto newFuncOp = LLVM::LLVMFuncOp::create(
        rewriter, funcOp.getLoc(), funcOp.getName(), convertedType, linkage,
        /*dsoLocal=*/false, /*cconv=*/cconv, /*comdat=*/nullptr, attributes);
    rewriter.inlineRegionBefore(funcOp.getBody(), newFuncOp.getBody(),
                                newFuncOp.end());
    if (failed(rewriter.convertRegionTypes(&newFuncOp.getBody(), *typeConverter,
                                           &conversionSignature))) {
      return rewriter.notifyMatchFailure(
          funcOp->getLoc(), "failed to apply signature conversion");
    }

    rewriter.eraseOp(funcOp);
    return success();
  }
};

/// Pattern for function calls, unpacks the results from the struct.
struct CallOpLowering : public ConvertOpToLLVMPattern<func::CallOp> {
public:
  using ConvertOpToLLVMPattern<func::CallOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(func::CallOp callOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    unsigned numResults = callOp.getNumResults();
    SmallVector<Type, 1> callResultTypes;
    if (!callOp.getResults().empty()) {
      callResultTypes.push_back(convertAndPackFunctionResultType(
          callOp.getCalleeType(), *typeConverter));
      if (!callResultTypes.back()) {
        return rewriter.notifyMatchFailure(
            callOp.getLoc(), "failed to convert callee signature");
      }
    }

    auto newCallOp =
        LLVM::CallOp::create(rewriter, callOp->getLoc(), callResultTypes,
                             callOp.getCallee(), adaptor.getOperands());
    newCallOp->setAttrs(callOp->getAttrs());

    if (numResults <= 1) {
      rewriter.replaceOp(callOp, newCallOp->getResults());
      return success();
    }

    SmallVector<Value> results;
    results.reserve(numResults);
    for (auto index : llvm::seq<unsigned>(0, numResults)) {
      results.push_back(LLVM::ExtractValueOp::create(
          rewriter, callOp->getLoc(), newCallOp->getResult(0), index));
    }
    rewriter.replaceOp(callOp, results);
    return success();
  }
};

/// Pattern for returning from a function, packs the results into a struct.
struct ReturnOpLowering : public ConvertOpToLLVMPattern<func::ReturnOp> {
public:
  using ConvertOpToLLVMPattern<func::ReturnOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(func::ReturnOp returnOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (returnOp->getNumOperands() <= 1) {
      rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(returnOp,
                                                  adaptor.getOperands());
      return success();
    }

    auto returnedType = LLVM::LLVMStructType::getLiteral(
        returnOp->getContext(),
        llvm::to_vector(adaptor.getOperands().getTypes()));
    Value packed =
        LLVM::UndefOp::create(rewriter, returnOp->getLoc(), returnedType);
    for (const auto &[index, value] : llvm::enumerate(adaptor.getOperands())) {
      packed = LLVM::InsertValueOp::create(rewriter, returnOp->getLoc(), packed,
                                           value, index);
    }
    rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(returnOp, packed);
    return success();
  }
};

/// Pattern for returning from a function, packs the results into a struct.
struct GPUReturnOpLowering : public ConvertOpToLLVMPattern<gpu::ReturnOp> {
public:
  using ConvertOpToLLVMPattern<gpu::ReturnOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(gpu::ReturnOp returnOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (returnOp->getNumOperands() <= 1) {
      rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(returnOp,
                                                  adaptor.getOperands());
      return success();
    }

    auto returnedType = LLVM::LLVMStructType::getLiteral(
        returnOp->getContext(),
        llvm::to_vector(adaptor.getOperands().getTypes()));
    Value packed =
        LLVM::UndefOp::create(rewriter, returnOp->getLoc(), returnedType);
    for (const auto &[index, value] : llvm::enumerate(adaptor.getOperands())) {
      packed = LLVM::InsertValueOp::create(rewriter, returnOp->getLoc(), packed,
                                           value, index);
    }
    rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(returnOp, packed);
    return success();
  }
};

/// TODO: Temporary until we migrate everything to opaque pointers
struct ReconcileUnrealizedPointerCasts
    : public OpRewritePattern<UnrealizedConversionCastOp> {
  using OpRewritePattern<UnrealizedConversionCastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(UnrealizedConversionCastOp ucc,
                                PatternRewriter &rewriter) const override {
    auto inputs = ucc.getInputs();
    auto results = ucc.getResults();
    if (!(inputs.size() == 1 && results.size() == 1))
      return failure();
    auto inputTy = inputs[0].getType();
    auto outputTy = results[0].getType();
    if (!(isa<LLVM::LLVMPointerType>(inputTy) &&
          isa<LLVM::LLVMPointerType>(outputTy)))
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::AddrSpaceCastOp>(ucc, outputTy,
                                                       inputs[0]);
    return success();
  }
};

struct AllocaScopeOpLowering
    : public ConvertOpToLLVMPattern<memref::AllocaScopeOp> {
  using ConvertOpToLLVMPattern<memref::AllocaScopeOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::AllocaScopeOp allocaScopeOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    OpBuilder::InsertionGuard guard(rewriter);
    Location loc = allocaScopeOp.getLoc();

    // Split the current block before the AllocaScopeOp to create the inlining
    // point.
    auto *currentBlock = rewriter.getInsertionBlock();
    auto *remainingOpsBlock =
        rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
    Block *continueBlock;
    if (allocaScopeOp.getNumResults() == 0) {
      continueBlock = remainingOpsBlock;
    } else {
      continueBlock = rewriter.createBlock(
          remainingOpsBlock, allocaScopeOp.getResultTypes(),
          SmallVector<Location>(allocaScopeOp->getNumResults(),
                                allocaScopeOp.getLoc()));
      LLVM::BrOp::create(rewriter, loc, ValueRange(), remainingOpsBlock);
    }

    // Inline body region.
    Block *beforeBody = &allocaScopeOp.getBodyRegion().front();
    Block *afterBody = &allocaScopeOp.getBodyRegion().back();
    rewriter.inlineRegionBefore(allocaScopeOp.getBodyRegion(), continueBlock);

    // Save stack and then branch into the body of the region.
    rewriter.setInsertionPointToEnd(currentBlock);
    auto stackSaveOp =
        LLVM::StackSaveOp::create(rewriter, loc, getVoidPtrType());
    LLVM::BrOp::create(rewriter, loc, ValueRange(), beforeBody);

    // Replace the alloca_scope return with a branch that jumps out of the body.
    // Stack restore before leaving the body region.
    rewriter.setInsertionPointToEnd(afterBody);
    auto returnOp =
        cast<memref::AllocaScopeReturnOp>(afterBody->getTerminator());
    auto branchOp = rewriter.replaceOpWithNewOp<LLVM::BrOp>(
        returnOp, returnOp.getResults(), continueBlock);

    // Insert stack restore before jumping out the body of the region.
    rewriter.setInsertionPoint(branchOp);
    LLVM::StackRestoreOp::create(rewriter, loc, stackSaveOp);

    // Replace the op with values return from the body region.
    rewriter.replaceOp(allocaScopeOp, continueBlock->getArguments());

    return success();
  }
};

/// Appends the patterns lowering operations from the Memref dialect to the LLVM
/// dialect using the C-style type conversion, i.e. converting memrefs to
/// pointer to arrays of arrays.
// With C-style memrefs a memref is a bare pointer in its memory space, so a
// memory space cast is exactly the LLVM addrspacecast.
struct CMemorySpaceCastOpLowering
    : public ConvertOpToLLVMPattern<memref::MemorySpaceCastOp> {
  using ConvertOpToLLVMPattern<
      memref::MemorySpaceCastOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::MemorySpaceCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resTy = getTypeConverter()->convertType(op.getDest().getType());
    if (!resTy)
      return failure();
    if (resTy == adaptor.getSource().getType())
      rewriter.replaceOp(op, adaptor.getSource());
    else
      rewriter.replaceOpWithNewOp<LLVM::AddrSpaceCastOp>(op, resTy,
                                                         adaptor.getSource());
    return success();
  }
};

static void
populateCStyleMemRefLoweringPatterns(RewritePatternSet &patterns,
                                     LLVMTypeConverter &typeConverter,
                                     StringRef backend) {
  patterns.add<CAllocaOpLowering, CAllocOpLowering, CDeallocOpLowering,
               GetGlobalOpLowering, GlobalOpLowering, CLoadOpLowering,
               CStoreOpLowering, CSubViewOpLowering, AllocaScopeOpLowering,
               CAtomicRMWOpLowering, CEnzymeAtomicRMWOpLowering,
               CMemorySpaceCastOpLowering>(typeConverter);
  patterns.add<FillZeroOpLowering>(typeConverter);
  patterns.add<CMemcpyOpLowering>(typeConverter, backend);
  patterns.add<CMemsetOpLowering>(typeConverter, backend);
  patterns.add<CMemcpy2DOpLowering>(typeConverter, backend);
}

struct GPUShuffleOpLowering : public ConvertOpToLLVMPattern<gpu::ShuffleOp> {
  using ConvertOpToLLVMPattern<gpu::ShuffleOp>::ConvertOpToLLVMPattern;

  /// Convert gpu dialect shfl mode enum to the equivalent nvvm one.
  static NVVM::ShflKind convertShflKind(gpu::ShuffleMode mode) {
    switch (mode) {
    case gpu::ShuffleMode::XOR:
      return NVVM::ShflKind::bfly;
    case gpu::ShuffleMode::UP:
      return NVVM::ShflKind::up;
    case gpu::ShuffleMode::DOWN:
      return NVVM::ShflKind::down;
    case gpu::ShuffleMode::IDX:
      return NVVM::ShflKind::idx;
    }
    llvm_unreachable("unknown shuffle mode");
  }

  /// Lowers a shuffle to the corresponding NVVM op.
  ///
  /// Convert the `width` argument into an activeMask (a bitmask which specifies
  /// which threads participate in the shuffle) and a maskAndClamp (specifying
  /// the highest lane which participates in the shuffle). NVVM shuffles 32
  /// bits, so a value of another width is shuffled one 32-bit word at a time.
  ///
  ///     %one = llvm.constant(1 : i32) : i32
  ///     %minus_one = llvm.constant(-1 : i32) : i32
  ///     %thirty_two = llvm.constant(32 : i32) : i32
  ///     %num_lanes = llvm.sub %thirty_two, %width : i32
  ///     %active_mask = llvm.lshr %minus_one, %num_lanes : i32
  ///     %mask_and_clamp = llvm.sub %width, %one : i32
  ///     %shfl = nvvm.shfl.sync.bfly %active_mask, %value, %offset,
  ///         %mask_and_clamp : !llvm<"{ i32, i1 }">
  ///     %shfl_value = llvm.extractvalue %shfl[0] :
  ///         !llvm<"{ i32, i1 }">
  ///     %shfl_pred = llvm.extractvalue %shfl[1] :
  ///         !llvm<"{ i32, i1 }">
  LogicalResult
  matchAndRewrite(gpu::ShuffleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();

    auto int32Type = IntegerType::get(rewriter.getContext(), 32);
    SmallVector<Value> words;
    if (failed(LLVM::decomposeValue(rewriter, loc, adaptor.getValue(),
                                    int32Type, words)))
      return rewriter.notifyMatchFailure(op, "cannot split value into i32s");
    auto predTy = IntegerType::get(rewriter.getContext(), 1);

    Value one = LLVM::ConstantOp::create(rewriter, loc, int32Type, 1);
    Value minusOne = LLVM::ConstantOp::create(rewriter, loc, int32Type, -1);
    Value thirtyTwo = LLVM::ConstantOp::create(rewriter, loc, int32Type, 32);
    Value numLeadInactiveLane = LLVM::SubOp::create(
        rewriter, loc, int32Type, thirtyTwo, adaptor.getWidth());
    // Bit mask of active lanes: `(-1) >> (32 - activeWidth)`.
    Value activeMask = LLVM::LShrOp::create(rewriter, loc, int32Type, minusOne,
                                            numLeadInactiveLane);
    Value maskAndClamp;
    if (op.getMode() == gpu::ShuffleMode::UP) {
      // Clamp lane: `32 - activeWidth`
      maskAndClamp = numLeadInactiveLane;
    } else {
      // Clamp lane: `activeWidth - 1`
      maskAndClamp = LLVM::SubOp::create(rewriter, loc, int32Type,
                                         adaptor.getWidth(), one);
    }

    bool predIsUsed = !op->getResult(1).use_empty();
    UnitAttr returnValueAndIsValidAttr = nullptr;
    Type resultTy = int32Type;
    if (predIsUsed) {
      returnValueAndIsValidAttr = rewriter.getUnitAttr();
      resultTy = LLVM::LLVMStructType::getLiteral(rewriter.getContext(),
                                                  {int32Type, predTy});
    }
    Value isActiveSrcLane;
    for (Value &word : words) {
      word = NVVM::ShflOp::create(rewriter, loc, resultTy, activeMask, word,
                                  adaptor.getOffset(), maskAndClamp,
                                  convertShflKind(op.getMode()),
                                  returnValueAndIsValidAttr);
      if (predIsUsed) {
        isActiveSrcLane = LLVM::ExtractValueOp::create(rewriter, loc, word, 1);
        word = LLVM::ExtractValueOp::create(rewriter, loc, word, 0);
      }
    }
    Value shflValue =
        LLVM::composeValue(rewriter, loc, words, adaptor.getValue().getType());
    rewriter.replaceOp(op, {shflValue, isActiveSrcLane});
    return success();
  }
};

struct GPULaneIdOpToNVVM : ConvertOpToLLVMPattern<gpu::LaneIdOp> {
  using ConvertOpToLLVMPattern<gpu::LaneIdOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(gpu::LaneIdOp op, gpu::LaneIdOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    MLIRContext *context = rewriter.getContext();
    LLVM::ConstantRangeAttr bounds = nullptr;
    if (std::optional<APInt> upperBound = op.getUpperBound())
      bounds = rewriter.getAttr<LLVM::ConstantRangeAttr>(
          /*bitWidth=*/32, /*lower=*/0, upperBound->getZExtValue());
    else
      bounds = rewriter.getAttr<LLVM::ConstantRangeAttr>(
          /*bitWidth=*/32, /*lower=*/0, /*upper=*/kWarpSize);
    Value newOp =
        NVVM::LaneIdOp::create(rewriter, loc, rewriter.getI32Type(), bounds);
    // Truncate or extend the result depending on the index bitwidth specified
    // by the LLVMTypeConverter options.
    const unsigned indexBitwidth = getTypeConverter()->getIndexTypeBitwidth();
    if (indexBitwidth > 32) {
      newOp = LLVM::SExtOp::create(
          rewriter, loc, IntegerType::get(context, indexBitwidth), newOp);
    } else if (indexBitwidth < 32) {
      newOp = LLVM::TruncOp::create(
          rewriter, loc, IntegerType::get(context, indexBitwidth), newOp);
    }
    rewriter.replaceOp(op, {newOp});
    return success();
  }
};

struct GPUBarrierToNVVM : ConvertOpToLLVMPattern<gpu::BarrierOp> {
  using ConvertOpToLLVMPattern<gpu::BarrierOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(gpu::BarrierOp op, gpu::BarrierOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<NVVM::BarrierOp>(op);
    return success();
  }
};

namespace mlir {
namespace gpu {
namespace index_lowering {
enum class IndexKind : uint32_t { Other = 0, Block = 1, Grid = 2 };
enum class IntrType : uint32_t {
  None = 0,
  Id = 1,
  Dim = 2,
};

// Rewriting that replaces Op with XOp, YOp, or ZOp depending on the dimension
// that Op operates on.  Op is assumed to return an `index` value and
// XOp, YOp and ZOp are assumed to return an `llvm.i32` value.  Depending on
// `indexBitwidth`, sign-extend or truncate the resulting value to match the
// bitwidth expected by the consumers of the value.
template <typename Op, typename XOp, typename YOp, typename ZOp>
struct OpLowering : public OpConversionPattern<Op> {
private:
  unsigned indexBitwidth;
  IndexKind indexKind;
  IntrType intrType;

public:
  explicit OpLowering(const LLVMTypeConverter &typeConverter,
                      PatternBenefit benefit = 1)
      : OpConversionPattern<Op>(typeConverter, &typeConverter.getContext(),
                                benefit),
        indexBitwidth(typeConverter.getIndexTypeBitwidth()),
        indexKind(IndexKind::Other), intrType(IntrType::None) {}

  explicit OpLowering(const LLVMTypeConverter &typeConverter,
                      IndexKind indexKind, IntrType intrType,
                      PatternBenefit benefit = 1)
      : OpConversionPattern<Op>(typeConverter, &typeConverter.getContext(),
                                benefit),
        indexBitwidth(typeConverter.getIndexTypeBitwidth()),
        indexKind(indexKind), intrType(intrType) {}

  // Convert the kernel arguments to an LLVM type, preserve the rest.
  LogicalResult
  matchAndRewrite(Op op, typename OpConversionPattern<Op>::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    MLIRContext *context = rewriter.getContext();
    Operation *newOp = nullptr;
    switch (op.getDimension()) {
    case gpu::Dimension::x:
      newOp = XOp::create(rewriter, loc, IntegerType::get(context, 32));
      break;
    case gpu::Dimension::y:
      newOp = YOp::create(rewriter, loc, IntegerType::get(context, 32));
      break;
    case gpu::Dimension::z:
      newOp = ZOp::create(rewriter, loc, IntegerType::get(context, 32));
      break;
    }

    // Order of priority for bounds:
    // 1. The upper_bound attribute
    // 2. Inherent attributes on a surrounding gpu.func
    // 3. Discardable attributes on a surrounding function of any kind
    // The below code handles these in reverse order so that more important
    // sources overwrite less important ones.
    DenseI32ArrayAttr funcBounds = nullptr;
    if (auto funcOp = op->template getParentOfType<FunctionOpInterface>()) {
      switch (indexKind) {
      case IndexKind::Block: {
        auto blockHelper =
            gpu::GPUDialect::KnownBlockSizeAttrHelper(op.getContext());
        if (blockHelper.isAttrPresent(funcOp))
          funcBounds = blockHelper.getAttr(funcOp);
        break;
      }
      case IndexKind::Grid: {
        auto gridHelper =
            gpu::GPUDialect::KnownGridSizeAttrHelper(op.getContext());
        if (gridHelper.isAttrPresent(funcOp))
          funcBounds = gridHelper.getAttr(funcOp);
        break;
      }
      case IndexKind::Other:
        break;
      }
    }
    if (auto gpuFunc = op->template getParentOfType<gpu::GPUFuncOp>()) {
      switch (indexKind) {
      case IndexKind::Block:
        funcBounds = gpuFunc.getKnownBlockSizeAttr();
        break;
      case IndexKind::Grid:
        funcBounds = gpuFunc.getKnownGridSizeAttr();
        break;
      case IndexKind::Other:
        break;
      }
    }
    std::optional<int32_t> upperBound;
    if (funcBounds)
      upperBound =
          funcBounds.asArrayRef()[static_cast<uint32_t>(op.getDimension())];
    if (auto opBound = op.getUpperBound())
      upperBound = opBound->getZExtValue();

    if (upperBound && intrType != IntrType::None) {
      int32_t min = (intrType == IntrType::Dim ? 1 : 0);
      int32_t max = *upperBound == std::numeric_limits<int32_t>::max()
                        ? *upperBound
                        : *upperBound + (intrType == IntrType::Id ? 0 : 1);
      newOp->setAttr("range", LLVM::ConstantRangeAttr::get(
                                  rewriter.getContext(), 32, min, max));
    }
    if (indexBitwidth > 32) {
      newOp = LLVM::SExtOp::create(rewriter, loc,
                                   IntegerType::get(context, indexBitwidth),
                                   newOp->getResult(0));
    } else if (indexBitwidth < 32) {
      newOp = LLVM::TruncOp::create(rewriter, loc,
                                    IntegerType::get(context, indexBitwidth),
                                    newOp->getResult(0));
    }

    rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(
        op, op->getResultTypes(), newOp->getResults());
    return success();
  }
};
} // namespace index_lowering
} // namespace gpu
} // namespace mlir

/// Appends the patterns lowering operations from the Func dialect to the LLVM
/// dialect using the C-style type conversion, i.e. converting memrefs to
/// pointer to arrays of arrays.
static void
populateCStyleGPUFuncLoweringPatterns(RewritePatternSet &patterns,
                                      LLVMTypeConverter &typeConverter,
                                      std::string gpuTarget, bool func) {
  if (func) {
    patterns.add<GPUReturnOpLowering>(typeConverter);
    patterns.add<GPUFuncOpLowering>(
        typeConverter,
        /*allocaAddrSpace=*/0,
        StringAttr::get(&typeConverter.getContext(),
                        gpuTarget == "cuda"
                            ? NVVM::NVVMDialect::getKernelFuncAttrName()
                            : ROCDL::ROCDLDialect::getKernelFuncAttrName()));
  } else {
    if (gpuTarget == "cuda") {
      using namespace mlir::gpu::index_lowering;
      PatternBenefit benefit(1);
      patterns.add<gpu::index_lowering::OpLowering<
          gpu::ThreadIdOp, NVVM::ThreadIdXOp, NVVM::ThreadIdYOp,
          NVVM::ThreadIdZOp>>(typeConverter, IndexKind::Block, IntrType::Id,
                              benefit);
      patterns.add<gpu::index_lowering::OpLowering<
          gpu::BlockDimOp, NVVM::BlockDimXOp, NVVM::BlockDimYOp,
          NVVM::BlockDimZOp>>(typeConverter, IndexKind::Block, IntrType::Dim,
                              benefit);
      patterns.add<gpu::index_lowering::OpLowering<
          gpu::ClusterIdOp, NVVM::ClusterIdXOp, NVVM::ClusterIdYOp,
          NVVM::ClusterIdZOp>>(typeConverter, IndexKind::Other, IntrType::Id,
                               benefit);
      patterns.add<gpu::index_lowering::OpLowering<
          gpu::ClusterDimOp, NVVM::ClusterDimXOp, NVVM::ClusterDimYOp,
          NVVM::ClusterDimZOp>>(typeConverter, IndexKind::Other, IntrType::Dim,
                                benefit);
      patterns.add<gpu::index_lowering::OpLowering<
          gpu::ClusterBlockIdOp, NVVM::BlockInClusterIdXOp,
          NVVM::BlockInClusterIdYOp, NVVM::BlockInClusterIdZOp>>(
          typeConverter, IndexKind::Other, IntrType::Id, benefit);
      patterns.add<gpu::index_lowering::OpLowering<
          gpu::ClusterDimBlocksOp, NVVM::ClusterDimBlocksXOp,
          NVVM::ClusterDimBlocksYOp, NVVM::ClusterDimBlocksZOp>>(
          typeConverter, IndexKind::Other, IntrType::Dim, benefit);
      patterns.add<
          gpu::index_lowering::OpLowering<gpu::BlockIdOp, NVVM::BlockIdXOp,
                                          NVVM::BlockIdYOp, NVVM::BlockIdZOp>>(
          typeConverter, IndexKind::Grid, IntrType::Id, benefit);
      patterns.add<
          gpu::index_lowering::OpLowering<gpu::GridDimOp, NVVM::GridDimXOp,
                                          NVVM::GridDimYOp, NVVM::GridDimZOp>>(
          typeConverter, IndexKind::Grid, IntrType::Dim, benefit);
      patterns.add<GPULaneIdOpToNVVM, GPUShuffleOpLowering>(typeConverter,
                                                            benefit);

      populateLibDeviceConversionPatterns(typeConverter, patterns, benefit);
      patterns.add<GPUBarrierToNVVM>(typeConverter, benefit);
    } else if (gpuTarget == "rocm") {
      mlir::populateGpuToROCDLConversionPatterns(typeConverter, patterns,
                                                 mlir::gpu::amd::Runtime::HIP,
                                                 ROCDL::TargetInfo());
    }
  }
}

/// Appends the patterns lowering operations from the Func dialect to the LLVM
/// dialect using the C-style type conversion, i.e. converting memrefs to
/// pointer to arrays of arrays.
static void
populateCStyleFuncLoweringPatterns(RewritePatternSet &patterns,
                                   LLVMTypeConverter &typeConverter) {
  patterns.add<CallOpLowering, FuncOpLowering, ReturnOpLowering>(typeConverter);
}

static LLVM::LLVMFuncOp addMocCUDAFunction(ModuleOp module, Type streamTy) {
  const char fname[] = "fake_cuda_dispatch";

  MLIRContext *ctx = module.getContext();
  auto loc = module.getLoc();
  auto moduleBuilder = ImplicitLocOpBuilder::atBlockEnd(loc, module.getBody());

  for (auto fn : module.getBody()->getOps<LLVM::LLVMFuncOp>()) {
    if (fn.getName() == fname)
      return fn;
  }

  auto voidTy = LLVM::LLVMVoidType::get(ctx);
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);

  auto resumeOp = LLVM::LLVMFuncOp::create(
      moduleBuilder, fname,
      LLVM::LLVMFunctionType::get(voidTy, {ptrTy, ptrTy, streamTy}));
  resumeOp.setPrivate();
  return resumeOp;
}

struct NoAsyncOpLowering : public OpConversionPattern<async::ExecuteOp> {
  using OpConversionPattern<async::ExecuteOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(async::ExecuteOp execute, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto exec =
        scf::ExecuteRegionOp::create(rewriter, execute->getLoc(), TypeRange());
    rewriter.inlineRegionBefore(execute.getRegion(), exec.getRegion(),
                                exec.getRegion().begin());
    for (auto &blk : exec.getRegion()) {
      auto yld = dyn_cast_or_null<async::YieldOp>(blk.getTerminator());
      rewriter.setInsertionPointAfter(yld);
      rewriter.replaceOpWithNewOp<scf::YieldOp>(yld);
    }
    rewriter.eraseOp(execute);
    return success();
  }
};

struct AsyncOpLowering : public ConvertOpToLLVMPattern<async::ExecuteOp> {
  using ConvertOpToLLVMPattern<async::ExecuteOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(async::ExecuteOp execute, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ModuleOp module = execute->getParentOfType<ModuleOp>();

    MLIRContext *ctx = module.getContext();
    Location loc = execute.getLoc();

    auto voidTy = LLVM::LLVMVoidType::get(ctx);
    Type voidPtr = LLVM::LLVMPointerType::get(ctx);

    // Make sure that all constants will be inside the outlined async function
    // to reduce the number of function arguments.
    Region &execReg = execute.getBodyRegion();

    // Collect all outlined function inputs.
    SetVector<mlir::Value> functionInputs;

    getUsedValuesDefinedAbove(execute.getBodyRegion(), execReg, functionInputs);
    SmallVector<Value> toErase;
    for (auto a : functionInputs) {
      Operation *op = a.getDefiningOp();
      if (op && op->hasTrait<OpTrait::ConstantLike>())
        toErase.push_back(a);
    }
    for (auto a : toErase) {
      functionInputs.remove(a);
    }

    // Collect types for the outlined function inputs and outputs.
    const TypeConverter *converter = getTypeConverter();
    auto typesRange = llvm::map_range(functionInputs, [&](Value value) {
      return converter->convertType(value.getType());
    });
    SmallVector<Type, 4> inputTypes(typesRange.begin(), typesRange.end());

    Type ftypes[] = {voidPtr};
    auto funcType = LLVM::LLVMFunctionType::get(voidTy, ftypes);

    // TODO: Derive outlined function name from the parent FuncOp (support
    // multiple nested async.execute operations).
    LLVM::LLVMFuncOp func;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(module.getBody());
      static int off = 0;
      off++;
      func = LLVM::LLVMFuncOp::create(
          rewriter, execute.getLoc(),
          "kernelbody." + std::to_string((long long int)&execute) + "." +
              std::to_string(off),
          funcType);
    }

    rewriter.setInsertionPointToStart(func.addEntryBlock(rewriter));
    IRMapping valueMapping;
    for (Value capture : toErase) {
      Operation *op = capture.getDefiningOp();
      for (auto r :
           llvm::zip(op->getResults(),
                     rewriter.clone(*op, valueMapping)->getResults())) {
        valueMapping.map(rewriter.getRemappedValue(std::get<0>(r)),
                         std::get<1>(r));
      }
    }
    // Prepare for coroutine conversion by creating the body of the function.
    {
      // Map from function inputs defined above the execute op to the function
      // arguments.
      auto arg = func.getArgument(0);

      if (functionInputs.size() == 0) {
      } else if (functionInputs.size() == 1 &&
                 isa<LLVM::LLVMPointerType>(
                     converter->convertType(functionInputs[0].getType()))) {
        valueMapping.map(
            functionInputs[0],
            LLVM::BitcastOp::create(
                rewriter, execute.getLoc(),
                converter->convertType(functionInputs[0].getType()), arg));
      } else if (functionInputs.size() == 1 &&
                 isa<IntegerType>(
                     converter->convertType(functionInputs[0].getType()))) {
        valueMapping.map(
            functionInputs[0],
            LLVM::PtrToIntOp::create(
                rewriter, execute.getLoc(),
                converter->convertType(functionInputs[0].getType()), arg));
      } else {
        SmallVector<Type> types;
        for (auto v : functionInputs)
          types.push_back(converter->convertType(v.getType()));
        auto alloc = LLVM::BitcastOp::create(
            rewriter, execute.getLoc(), LLVM::LLVMPointerType::get(ctx), arg);
        for (auto idx : llvm::enumerate(functionInputs)) {

          mlir::Value idxs[] = {
              arith::ConstantIntOp::create(rewriter, loc, 0, 32),
              arith::ConstantIntOp::create(rewriter, loc, idx.index(), 32),
          };
          Value next = LLVM::GEPOp::create(rewriter, loc,
                                           LLVM::LLVMPointerType::get(ctx),
                                           idx.value().getType(), alloc, idxs);
          valueMapping.map(
              idx.value(),
              LLVM::LoadOp::create(rewriter, loc, idx.value().getType(), next));
        }
        auto freef = getTypeConverter()->getOptions().useGenericFunctions
                         ? LLVM::lookupOrCreateGenericFreeFn(rewriter, module)
                         : LLVM::lookupOrCreateFreeFn(rewriter, module);
        Value args[] = {arg};
        LLVM::CallOp::create(rewriter, loc, freef.value(), args);
      }

      // Clone all operations from the execute operation body into the outlined
      // function body.
      rewriter.cloneRegionBefore(execute.getBodyRegion(), func.getRegion(),
                                 func.getRegion().end(), valueMapping);
      LLVM::BrOp::create(rewriter, execute.getLoc(), ValueRange(),
                         &*std::next(func.getRegion().begin()));
      for (Block &b : func.getRegion()) {
        auto term = b.getTerminator();
        if (isa<async::YieldOp>(term)) {
          rewriter.setInsertionPointToEnd(&b);
          rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(term, ValueRange());
        }
      }
    }

    // Replace the original `async.execute` with a call to outlined function.
    {
      rewriter.setInsertionPoint(execute);
      SmallVector<Value> crossing;
      for (auto tup : llvm::zip(functionInputs, inputTypes)) {
        Value val = std::get<0>(tup);
        crossing.push_back(val);
      }

      SmallVector<Value> vals;
      if (crossing.size() == 0) {
        vals.push_back(
            LLVM::ZeroOp::create(rewriter, execute.getLoc(), voidPtr));
      } else if (crossing.size() == 1 &&
                 isa<LLVM::LLVMPointerType>(
                     converter->convertType(crossing[0].getType()))) {
        vals.push_back(LLVM::BitcastOp::create(rewriter, execute.getLoc(),
                                               voidPtr, crossing[0]));
      } else if (crossing.size() == 1 &&
                 isa<IntegerType>(
                     converter->convertType(crossing[0].getType()))) {
        vals.push_back(LLVM::IntToPtrOp::create(rewriter, execute.getLoc(),
                                                voidPtr, crossing[0]));
      } else {
        SmallVector<Type> types;
        for (auto v : crossing)
          types.push_back(v.getType());
        auto ST = LLVM::LLVMStructType::getLiteral(ctx, types);
        if (!LLVM::isCompatibleType(ST)) {
          return failure();
        }

        DataLayout DLI(execute->getParentOfType<ModuleOp>());

        Value arg = arith::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64Type(), DLI.getTypeSize(ST));
        auto mallocFunc =
            LLVM::lookupOrCreateMallocFn(rewriter, module, getIndexType());
        mlir::Value alloc =
            LLVM::CallOp::create(rewriter, loc, mallocFunc.value(), arg)
                .getResult();
        rewriter.setInsertionPoint(execute);
        for (auto idx : llvm::enumerate(crossing)) {

          mlir::Value idxs[] = {
              arith::ConstantIntOp::create(rewriter, loc, 0, 32),
              arith::ConstantIntOp::create(rewriter, loc, idx.index(), 32),
          };
          Value next = LLVM::GEPOp::create(
              rewriter, loc, LLVM::LLVMPointerType::get(rewriter.getContext()),
              idx.value().getType(), alloc, idxs);
          LLVM::StoreOp::create(rewriter, loc, idx.value(), next);
        }
        vals.push_back(LLVM::BitcastOp::create(rewriter, execute.getLoc(),
                                               voidPtr, alloc));
      }
      vals.push_back(LLVM::BitcastOp::create(
          rewriter, execute.getLoc(), voidPtr,
          LLVM::AddressOfOp::create(rewriter, execute.getLoc(), func)));
      for (auto dep : execute.getDependencies()) {
        auto src = dep.getDefiningOp<enzymexla::StreamToTokenOp>().getSource();
        if (auto MT = dyn_cast<MemRefType>(src.getType()))
          src = enzymexla::Memref2PointerOp::create(
              rewriter, dep.getDefiningOp()->getLoc(),
              LLVM::LLVMPointerType::get(rewriter.getContext(),
                                         MT.getMemorySpaceAsInt()),
              src);
        vals.push_back(src);
      }
      assert(vals.size() == 3);

      auto f = addMocCUDAFunction(execute->getParentOfType<ModuleOp>(),
                                  vals.back().getType());

      LLVM::CallOp::create(rewriter, execute.getLoc(), f, vals);
      rewriter.eraseOp(execute);
    }

    return success();
  }
};

static void removeUnsupportedLifeTimes(mlir::Operation *root) {
  llvm::SmallVector<mlir::Operation *> toErase;
  root->walk([&](mlir::Operation *op) {
    if (auto lifetimeStart = llvm::dyn_cast<mlir::LLVM::LifetimeStartOp>(op)) {
      if (!llvm::isa_and_nonnull<mlir::LLVM::AllocaOp, mlir::LLVM::PoisonOp>(
              lifetimeStart.getPtr().getDefiningOp()))
        toErase.push_back(op);
    } else if (auto lifetimeEnd =
                   llvm::dyn_cast<mlir::LLVM::LifetimeEndOp>(op)) {
      if (!llvm::isa_and_nonnull<mlir::LLVM::AllocaOp, mlir::LLVM::PoisonOp>(
              lifetimeEnd.getPtr().getDefiningOp()))
        toErase.push_back(op);
    }
  });
  for (mlir::Operation *op : toErase)
    op->erase();
}

template <typename T>
static void addOpaquePointerConversion(LLVMTypeConverter &converter) {
  converter.addConversion([&converter](T) -> Type {
    return LLVM::LLVMPointerType::get(&converter.getContext());
  });
}

//===-----------------------------------------------------------------------===/

namespace {

struct ConvertPolygeistToLLVMPass
    : public mlir::enzyme::impl::ConvertPolygeistToLLVMBase<
          ConvertPolygeistToLLVMPass> {
  using ConvertPolygeistToLLVMBase::ConvertPolygeistToLLVMBase;

  /// Creates the type converter lowering the ops nested in `scope`. Unless the
  /// index-bitwidth option overrides it, the index bitwidth comes from the data
  /// layout closest to `scope`, so a GPU module whose data layout sets a 32-bit
  /// index lowers `index` to i32 even when the host lowers it to i64.
  std::unique_ptr<LLVMTypeConverter>
  createTypeConverter(Operation *scope,
                      const DataLayoutAnalysis &dataLayoutAnalysis) const {
    MLIRContext *ctx = scope->getContext();
    LowerToLLVMOptions options(ctx, dataLayoutAnalysis.getAtOrAbove(scope));
    options.useBarePtrCallConv = useBarePtrCallConv;
    if (indexBitwidth != kDeriveIndexBitwidthFromDataLayout)
      options.overrideIndexBitwidth(indexBitwidth);

    options.dataLayout = llvm::DataLayout(this->dataLayout);

    auto converter =
        std::make_unique<LLVMTypeConverter>(ctx, options, &dataLayoutAnalysis);
    // Override the default behavior for memrefs if requested.
    if (useCStyleMemRef) {
      LLVMTypeConverter *conv = converter.get();
      conv->addConversion([conv](MemRefType type) -> std::optional<Type> {
        auto elTy = convertMemrefElementTypeForLLVMPointer(type, *conv);
        if (!elTy)
          return Type();
        return LLVM::LLVMPointerType::get(type.getContext(),
                                          type.getMemorySpaceAsInt());
      });
      conv->addTargetMaterialization([](OpBuilder &builder, Type resultType,
                                        ValueRange inputs, Location loc,
                                        Type originalType) -> Value {
        if (inputs.size() != 1)
          return Value();

        auto resPtrType = dyn_cast<LLVM::LLVMPointerType>(resultType);
        auto inPtrType =
            dyn_cast<LLVM::LLVMPointerType>(inputs.front().getType());
        if (resPtrType && inPtrType &&
            resPtrType.getAddressSpace() != inPtrType.getAddressSpace()) {
          emitWarning(inputs.front().getLoc())
              << "mismatched address space, emitting addrspacecast";
          return LLVM::AddrSpaceCastOp::create(builder, loc, resultType,
                                               inputs.front());
        }
        return Value();
      });
    }
    addOpaquePointerConversion<gpu::AsyncTokenType>(*converter);
    return converter;
  }

  /// Populates the patterns and legality shared by the host and the GPU module
  /// lowerings.
  void populateCommonConversion(LLVMTypeConverter &converter,
                                RewritePatternSet &patterns,
                                LLVMConversionTarget &target) const {
    populatePolygeistToLLVMConversionPatterns(converter, patterns, backend);
    populateAffineToStdConversionPatterns(patterns);
    populateSCFToControlFlowConversionPatterns(patterns);
    // populateForBreakToWhilePatterns(patterns);
    cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
    if (useCStyleMemRef) {
      populateCStyleMemRefLoweringPatterns(patterns, converter, backend);
      populateCStyleFuncLoweringPatterns(patterns, converter);
    } else {
      populateFinalizeMemRefToLLVMConversionPatterns(converter, patterns);
      populateFuncToLLVMConversionPatterns(converter, patterns);
    }

    ub::populateUBToLLVMConversionPatterns(converter, patterns);

    // TODO use lower priority for libm pending
    // https://github.com/llvm/llvm-project/pull/127291
    populateMathToLLVMConversionPatterns(converter, patterns);
    populateMathToLibmConversionPatterns(patterns);

    populateOpenMPToLLVMConversionPatterns(converter, patterns);
    arith::populateArithToLLVMConversionPatterns(converter, patterns);

    patterns
        .add<LLVMOpLowering, GlobalOpTypeConversion, ReturnOpTypeConversion>(
            converter);
    patterns.add<URLLVMOpLowering>(converter);

    // Legality callback for operations that checks whether their operand and
    // results types are converted.
    LLVMTypeConverter *conv = &converter;
    auto areAllTypesConverted = [conv](Operation *op) -> std::optional<bool> {
      // Check if TyepAttrs got converted
      for (auto &attr : op->getAttrs())
        if (auto tyAttr = dyn_cast<TypeAttr>(attr.getValue()))
          if (conv->convertType(tyAttr.getValue()) != tyAttr.getValue())
            return std::nullopt;

      SmallVector<Type> convertedResultTypes;
      if (failed(
              conv->convertTypes(op->getResultTypes(), convertedResultTypes)))
        return std::nullopt;
      SmallVector<Type> convertedOperandTypes;
      if (failed(
              conv->convertTypes(op->getOperandTypes(), convertedOperandTypes)))
        return std::nullopt;

      return convertedResultTypes == op->getResultTypes() &&
             convertedOperandTypes == op->getOperandTypes();
    };

    configureOpenMPToLLVMConversionLegality(target, converter);
    target.addIllegalOp<scf::ForOp, scf::IfOp, scf::ParallelOp, scf::WhileOp,
                        scf::ExecuteRegionOp, func::FuncOp,
                        enzymexla::RcpApproxFtzOp>();
    target.addDynamicallyLegalDialect<LLVM::LLVMDialect>(areAllTypesConverted);
    target.addDynamicallyLegalOp<LLVM::GlobalOp>(
        [conv](LLVM::GlobalOp op) -> std::optional<bool> {
          if (conv->convertType(op.getGlobalType()) == op.getGlobalType())
            return true;
          return std::nullopt;
        });
    target.addDynamicallyLegalOp<LLVM::ReturnOp>(
        [conv, areAllTypesConverted](LLVM::ReturnOp op) -> std::optional<bool> {
          // Outside global ops, defer to the normal type-based check. Note
          // that the infrastructure will not do it automatically because
          // per-op checks override dialect-level checks unconditionally.
          if (!isa<LLVM::GlobalOp>(op->getParentOp()))
            return areAllTypesConverted(op);

          SmallVector<Type> convertedOperandTypes;
          if (failed(conv->convertTypes(op->getOperandTypes(),
                                        convertedOperandTypes)))
            return std::nullopt;
          return convertedOperandTypes == op->getOperandTypes();
        });
  }

  /// Lowers the contents of `gpuModule` to LLVM with a type converter built
  /// from the module's own data layout. The module is isolated from above and
  /// only rewritten in place, so several modules can be lowered concurrently.
  LogicalResult
  lowerGPUModule(Operation *gpuModule,
                 const DataLayoutAnalysis &dataLayoutAnalysis) const {
    MLIRContext *ctx = gpuModule->getContext();
    std::unique_ptr<LLVMTypeConverter> converter =
        createTypeConverter(gpuModule, dataLayoutAnalysis);

    // Lower the GPU intrinsics first and fold the result before the rest of
    // the module.
    {
      RewritePatternSet patterns(ctx);
      ConversionTarget target(*ctx);
      if (useCStyleMemRef) {
        populateCStyleGPUFuncLoweringPatterns(patterns, *converter, backend,
                                              false);
        if (backend == "cuda") {
          target.addIllegalDialect<gpu::GPUDialect>();
          target.addLegalOp<gpu::GPUModuleOp, gpu::GPUFuncOp, gpu::ReturnOp>();
          target.addLegalDialect<NVVM::NVVMDialect, LLVM::LLVMDialect>();
          target.addLegalOp<UnrealizedConversionCastOp>();
        } else if (backend == "rocm") {
          target.addIllegalDialect<gpu::GPUDialect>();
          target.addLegalOp<gpu::GPUModuleOp, gpu::GPUFuncOp, gpu::ReturnOp>();
          target.addLegalDialect<ROCDL::ROCDLDialect, LLVM::LLVMDialect>();
          target.addLegalOp<UnrealizedConversionCastOp>();
        }
      }

      if (failed(
              applyPartialConversion(gpuModule, target, std::move(patterns))))
        return gpuModule->emitError() << "failed to apply conversion patterns";
      if (failed(applyPatternsGreedily(
              gpuModule, {},
              GreedyRewriteConfig()
                  .enableFolding()
                  .setRegionSimplificationLevel(
                      GreedySimplifyRegionLevel::Normal))))
        return gpuModule->emitError() << "failed to apply folding";
    }

    LLVMConversionTarget target(*ctx);
    RewritePatternSet patterns(ctx);
    populateCommonConversion(*converter, patterns, target);
    // Math ops with no LLVM counterpart lower to target intrinsics.
    if (backend == "cuda")
      target.addLegalDialect<NVVM::NVVMDialect>();
    // Insert our custom version of GPUFuncLowering
    if (useCStyleMemRef)
      populateCStyleGPUFuncLoweringPatterns(patterns, *converter, backend,
                                            true);
    // The host lowering registers the module itself with the runtime.
    target.addLegalOp<gpu::GPUModuleOp>();
    if (failed(applyPartialConversion(gpuModule, target, std::move(patterns))))
      return gpuModule->emitError() << "failed to lower GPU module to LLVM";
    return success();
  }

  void convertModule(ModuleOp m, bool gpuModule) {
    const auto &dataLayoutAnalysis = getAnalysis<DataLayoutAnalysis>();

    if (m->walk([](enzymexla::AlternativesOp op) {
           emitError(op.getLoc())
               << "lowering of alternatives op not currently supported; set "
                  "the block-size option of convert-parallel-to-gpu1";
           return WalkResult::interrupt();
         }).wasInterrupted()) {
      signalPassFailure();
      return;
    }

    if (useCStyleMemRef && useBarePtrCallConv) {
      emitError(m.getLoc()) << "C-style memref lowering is not compatible with "
                               "bare-pointer calling convention";
      signalPassFailure();
      return;
    }
    if (failed(lowerGlobalTemps(m, backend, useCStyleMemRef))) {
      signalPassFailure();
      return;
    }
    // Expand host GPU runtime operations before lowering SCF to LLVM.
    if (!gpuModule && failed(StreamGraphExpansion(m, backend).run())) {
      signalPassFailure();
      return;
    }
    if (gpuModule) {
      // Request C wrapper emission.
      for (auto func : m.getOps<func::FuncOp>()) {
        func->setAttr(LLVM::LLVMDialect::getEmitCWrapperAttrName(),
                      UnitAttr::get(&getContext()));
      }
    }

    // The host code is lowered with the data layout of the top-level module;
    // each GPU module gets its own converter below.
    std::unique_ptr<LLVMTypeConverter> hostConverter =
        createTypeConverter(m, dataLayoutAnalysis);
    LLVMTypeConverter &converter = *hostConverter;

    SmallVector<Operation *> gmods;
    m->walk([&](gpu::GPUModuleOp mod) { gmods.push_back(mod); });

    bool hasLaunch = m->walk([](gpu::LaunchFuncOp) {
                        return WalkResult::interrupt();
                      }).wasInterrupted();

    std::string launchFuncName;
    if (backend == "rocm") {
      launchFuncName = "hipLaunchKernel";
    } else {
      launchFuncName = "cudaLaunchKernel";
    }
    if (hasLaunch) {
      OpBuilder rewriter(m);
      auto i32 = rewriter.getIntegerType(32);
      auto i64 = rewriter.getIntegerType(64);
      auto ptrty = LLVM::LLVMPointerType::get(rewriter.getContext());
      Type tys[] = {ptrty, i64, i32, i64, i32, ptrty, i64, ptrty};
      (void)LLVM::lookupOrCreateFn(rewriter, m, launchFuncName, tys, i32);
    }

    std::string gpuTarget = backend;

    // The host symbol each kernel registers under is decided while kernels are
    // still gpu.func ops, and so is the registration of each GPU module with
    // the runtime: lowering the modules turns their kernels into llvm.func ops.
    HostStubNames hostStubNames;
    if (useCStyleMemRef) {
      hostStubNames = computeHostStubNames(m);

      RewritePatternSet patterns(&getContext());
      patterns.add<ConvertGPUModuleOp>(converter, "gpu.binary", gpuTarget,
                                       hostStubNames, cudaGetKernel);
      ConversionTarget target(getContext());
      target.addLegalDialect<LLVM::LLVMDialect>();
      target.addDynamicallyLegalOp<gpu::GPUModuleOp>(
          [](gpu::GPUModuleOp op) -> std::optional<bool> {
            if (op->hasAttr("polygeist_stubs"))
              return true;
            return std::nullopt;
          });
      if (failed(applyPartialConversion(m, target, std::move(patterns)))) {
        m->emitError() << "failed to register GPU modules with the runtime";
        return signalPassFailure();
      }
    }

    // Each GPU module is lowered with its own type converter, so its index
    // type follows its own data layout rather than the host's.
    if (failed(
            failableParallelForEach(&getContext(), gmods, [&](Operation *mod) {
              return lowerGPUModule(mod, dataLayoutAnalysis);
            })))
      return signalPassFailure();

    LLVMConversionTarget target(getContext());
    RewritePatternSet patterns(&getContext());
    populateCommonConversion(converter, patterns, target);

    if (backend == "cpu") {
      if (use_async)
        patterns.add<AsyncOpLowering>(converter);
      else
        patterns.add<NoAsyncOpLowering>(patterns.getContext());
    } else if (backend == "xla-gpu" || backend == "xla-tpu" ||
               backend == "xla-cpu") {
      patterns.add<NoAsyncOpLowering>(patterns.getContext());
    }
    // Our custom versions of the gpu patterns
    if (useCStyleMemRef) {
      patterns.add<ConvertLaunchFuncOpToGpuRuntimeCallPattern>(
          converter, "gpu.binary", gpuTarget, hostStubNames, cudaGetKernel);
      // patterns.add<LegalizeLaunchFuncOpPattern>(
      //     converter, /*kernelBarePtrCallConv*/ true,
      //     /*kernelIntersperseSizeCallConv*/ false);
      patterns.add<ConvertAllocOpToGpuRuntimeCallPattern<true>>(converter,
                                                                gpuTarget);
      patterns.add<ConvertOccupancyOp>(converter, gpuTarget, hostStubNames,
                                       cudaGetKernel);

      patterns.add<ConvertGPUKernelAddressOp>(converter, gpuTarget,
                                              hostStubNames, cudaGetKernel);

      patterns.add<ConvertDeallocOpToGpuRuntimeCallPattern<true>>(converter,
                                                                  gpuTarget);
      patterns.add<ConvertXLAWrapperPattern<true>>(converter, gpuTarget);
    } else {
      patterns.add<ConvertAllocOpToGpuRuntimeCallPattern<false>>(converter,
                                                                 gpuTarget);
      patterns.add<ConvertDeallocOpToGpuRuntimeCallPattern<false>>(converter,
                                                                   gpuTarget);
      patterns.add<ConvertXLAWrapperPattern<false>>(converter, gpuTarget);
    }

    if (preserveXLAFuncs) {
      // Functions belonging to the XLA host program (holding StableHLO or
      // taking/returning tensors) are kept as-is, body included. Functions
      // referenced by an xla_wrapper are still consumed by its lowering.
      // A public function without arguments or results that no jit_call
      // targets is an XLA entry point computing nothing (e.g. one whose
      // results were all folded on the host), and is kept as well.
      SymbolTableCollection symbolTables;
      DenseSet<Operation *> wrapped, jitted;
      m->walk([&](enzymexla::XLAWrapperOp wrap) {
        if (auto fn = symbolTables.lookupNearestSymbolFrom(wrap, wrap.getFn()))
          wrapped.insert(fn);
      });
      m->walk([&](enzymexla::JITCallOp call) {
        if (auto fn = symbolTables.lookupNearestSymbolFrom(call, call.getFn()))
          jitted.insert(fn);
      });
      auto isTensor = [](Type t) { return isa<TensorType>(t); };
      DenseSet<Operation *> xlaFuncs;
      for (auto func : m.getOps<func::FuncOp>()) {
        if (wrapped.contains(func))
          continue;
        bool anyStablehlo =
            func->walk([](Operation *op) -> WalkResult {
                  if (op->getDialect() &&
                      op->getDialect()->getNamespace() == "stablehlo")
                    return WalkResult::interrupt();
                  return WalkResult::advance();
                })
                .wasInterrupted();
        bool emptyEntry = func.isPublic() && func.getNumArguments() == 0 &&
                          func.getNumResults() == 0 && !jitted.contains(func);
        if (anyStablehlo || emptyEntry ||
            llvm::any_of(func.getArgumentTypes(), isTensor) ||
            llvm::any_of(func.getResultTypes(), isTensor))
          xlaFuncs.insert(func);
      }
      target.addDynamicallyLegalOp<func::FuncOp>(
          [xlaFuncs](func::FuncOp func) -> std::optional<bool> {
            return xlaFuncs.contains(func);
          });
      target.markOpRecursivelyLegal<func::FuncOp>(
          [xlaFuncs](func::FuncOp func) -> std::optional<bool> {
            return xlaFuncs.contains(func);
          });
    }
    // The GPU modules are lowered above, each with its own type converter.
    target.addLegalOp<gpu::GPUModuleOp>();
    target.markOpRecursivelyLegal<gpu::GPUModuleOp>();
    /*
    target.addDynamicallyLegalOp<UnrealizedConversionCastOp>(
        [&](Operation *op) { return op->getOperand(0).getType() !=
    op->getResult(0).getType(); });
        */

    // target.addIllegalOp<UnrealizedConversionCastOp>();
    if (failed(applyPartialConversion(m, target, std::move(patterns)))) {
      llvm::errs() << " failed to apply conversion\n";
      llvm::errs() << *m << "\n";
      signalPassFailure();
      return;
    }

    {
      RewritePatternSet patterns(&getContext());
      patterns.insert<ReconcileUnrealizedPointerCasts>(&getContext());
      if (failed(applyPatternsGreedily(
              m, std::move(patterns),
              GreedyRewriteConfig()
                  .setRegionSimplificationLevel(
                      mlir::GreedySimplifyRegionLevel::Disabled)
                  .enableFolding(true)))) {
        llvm::errs() << " failed to reconcile unrealized pointer casts\n";
        llvm::errs() << *m << "\n";
        signalPassFailure();
        return;
      }
    }

    if (StringRef(gpuTarget).starts_with("xla")) {
      const char *toErase[] = {"cudaDeviceSetLimit", "cudaThreadSynchronize"};
      m->walk([=](LLVM::CallOp call) {
        if (auto callee = call.getCallee()) {
          for (auto e : toErase) {
            if (callee == e) {
              call->erase();
              return;
            }
          }
        }
      });
      // The invoke form arrives when exception handling is preserved; these
      // cannot throw and their results are unused, so each becomes a branch
      // to its normal destination.
      m->walk([=](LLVM::InvokeOp inv) {
        if (auto callee = inv.getCallee()) {
          for (auto e : toErase) {
            if (*callee == e) {
              OpBuilder builder(inv);
              LLVM::BrOp::create(builder, inv.getLoc(),
                                 inv.getNormalDestOperands(),
                                 inv.getNormalDest());
              inv->erase();
              return;
            }
          }
        }
      });
      m->walk([=](LLVM::LLVMFuncOp call) {
        for (auto e : toErase) {
          if (call.getName() == e) {
            call->erase();
            return;
          }
        }
      });
      m->walk([](LLVM::LLVMFuncOp call) {
        if (call.getName() == "cudaDeviceSynchronize") {
          call->erase();
        } else if (call.getName() == "hipDeviceSynchronize") {
          call->erase();
          return;
        }
      });
    }
    if (StringRef(gpuTarget).starts_with("xla") || gpuTarget == "cpu") {
      constexpr llvm::StringLiteral toErase[] = {
          "cudaGetLastError", "cudaPeekAtLastError", "cudaDeviceSynchronize"};
      m->walk([=](LLVM::CallOp call) {
        if (auto callee = call.getCallee()) {
          for (auto e : toErase) {
            if (callee == e) {

              OpBuilder builder(call);
              if (call.getNumResults()) {
                auto replace = LLVM::ZeroOp::create(builder, call.getLoc(),
                                                    call.getType(0));
                call->replaceAllUsesWith(replace);
              }
              call->erase();
            }
          }
        }
      });
      // The invoke form arrives when exception handling is preserved; these
      // runtime calls cannot throw, so the invoke becomes its result (zero)
      // and a branch to the normal destination.
      m->walk([=](LLVM::InvokeOp inv) {
        if (auto callee = inv.getCallee()) {
          for (auto e : toErase) {
            if (*callee == e) {
              OpBuilder builder(inv);
              if (inv->getNumResults()) {
                auto replace = LLVM::ZeroOp::create(
                    builder, inv.getLoc(), inv->getResult(0).getType());
                inv->replaceAllUsesWith(ArrayRef<Value>{replace.getResult()});
              }
              LLVM::BrOp::create(builder, inv.getLoc(),
                                 inv.getNormalDestOperands(),
                                 inv.getNormalDest());
              inv->erase();
              return;
            }
          }
        }
      });
      m->walk([=](LLVM::LLVMFuncOp call) {
        for (auto e : toErase) {
          if (call.getName() == e) {
            call->erase();
            return;
          }
        }
      });
    }

    removeUnsupportedLifeTimes(m);
    if (m->walk<WalkOrder::PreOrder>([](Operation *op) {
           if (isa<gpu::GPUModuleOp>(op))
             return WalkResult::skip();
           if (isa<gpu::ThreadIdOp, gpu::BlockIdOp, gpu::BlockDimOp,
                   gpu::GridDimOp>(op)) {
             op->emitError() << " GPU instruction outside of gpu module op "
                                "(convert-polygeist)\n";
             return WalkResult::interrupt();
           }

           return WalkResult::advance();
         }).wasInterrupted()) {
      signalPassFailure();
      return;
    }

    if (m->walk([](UnrealizedConversionCastOp op) {
           // The stream is only known once lower-jit builds the entry point,
           // which replaces these casts with its stream argument.
           if (op->getNumOperands() == 1 &&
               op->getOperand(0).getDefiningOp<enzymexla::GetStreamOp>())
             return WalkResult::advance();
           InFlightDiagnostic diag =
               op->emitError() << "Unhandled unrealized conversion cast " << op;
           if (auto fn = op->getParentOfType<FunctionOpInterface>())
             diag.attachNote(fn->getLoc()) << "in " << fn.getName();
           for (Operation *user : op->getUsers())
             diag.attachNote(user->getLoc()) << "used by " << user->getName();
           return WalkResult::interrupt();
         }).wasInterrupted()) {
      signalPassFailure();
      return;
    }
    {
      const char *GetDeviceFromHostFuncName = "__reactant$get_device_from_host";
      SmallVector<LLVM::CallOp> toHandle;
      m->walk([&](LLVM::CallOp call) {
        CallInterfaceCallable callable = call.getCallableForCallee();
        auto callee = dyn_cast<SymbolRefAttr>(callable);
        if (!callee)
          return;
        if (callee.getLeafReference() == GetDeviceFromHostFuncName)
          toHandle.push_back(call);
      });
      for (auto call : toHandle) {
        assert(call->getNumResults() == 1 && call.getNumOperands() == 1);
        call.getResult().replaceAllUsesWith(call.getArgOperands()[0]);
        call->erase();
      }
    }
  }

  void runOnOperation() override {
    ModuleOp m = getOperation();
    // An xla backend has no raw device memory: buffers live behind the XLA
    // runtime, so a kernel launch that survived raising would consume
    // pointers that do not exist on the device. Fail the compile rather
    // than emit a binary that crashes at runtime.
    if (StringRef(backend).starts_with("xla")) {
      bool anyLaunch = false;
      m->walk([&](gpu::LaunchFuncOp l) {
        l.emitError("kernel launch survived raising; the ")
            << backend << " backend cannot execute raw device kernels";
        anyLaunch = true;
      });
      if (anyLaunch)
        return signalPassFailure();
    }
    convertModule(m, /* gpuModule */ false);
  }
};
} // namespace
