//===- ThrustRewrite.cpp - Rewrite Thrust cuda_cub wrappers for non-GPU ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Passes/ThrustRewrite.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Demangle/ItaniumDemangle.h"
#include "llvm/IR/AttributeMask.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Allocator.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"

#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>

namespace {

using namespace llvm;

constexpr StringLiteral kItaniumManglingPrefix = "_Z";

// Demangled namespace and Thrust/STL symbol names.
constexpr StringLiteral kThrustNamespace = "thrust";
constexpr StringLiteral kCudaCubNamespace = "cuda_cub";
constexpr StringLiteral kCudaNamespace = "cuda";
constexpr StringLiteral kStdNamespace = "std";
constexpr StringLiteral kPlusOpName = "plus";
constexpr StringLiteral kReduceNImplName = "reduce_n_impl";
constexpr StringLiteral kCountName = "count";
constexpr StringLiteral kSmartSortName = "smart_sort";
constexpr StringLiteral kInplacePartitionName = "inplace_partition";
constexpr StringLiteral kUnsupportedThrustWrappers[] = {
    kCountName,
    kSmartSortName,
    kInplacePartitionName,
};

// Demangled C++ builtin scalar type names.
constexpr StringLiteral kTypeLongLong = "long long";
constexpr StringLiteral kTypeUnsignedLongLong = "unsigned long long";
constexpr StringLiteral kTypeLong = "long";
constexpr StringLiteral kTypeUnsignedLong = "unsigned long";
constexpr StringLiteral kTypeInt = "int";
constexpr StringLiteral kTypeUnsignedInt = "unsigned int";
constexpr StringLiteral kTypeShort = "short";
constexpr StringLiteral kTypeUnsignedShort = "unsigned short";
constexpr StringLiteral kTypeSignedChar = "signed char";
constexpr StringLiteral kTypeUnsignedChar = "unsigned char";
constexpr StringLiteral kTypeBool = "bool";
constexpr StringLiteral kTypeVoid = "void";
constexpr StringLiteral kTypeChar = "char";
constexpr StringLiteral kTypeFloat = "float";
constexpr StringLiteral kTypeDouble = "double";

// CUDA runtime and Reactant synthetic launch symbol names.
constexpr StringLiteral kCudaMallocFn = "cudaMalloc";
constexpr StringLiteral kCudaMemcpyFn = "cudaMemcpy";
constexpr StringLiteral kCudaFreeFn = "cudaFree";
constexpr StringLiteral kMlirCudaCallerPhase3Fn = "__mlir_cuda_caller_phase3";
constexpr StringLiteral kSynthReduceKernelPrefix =
    "reactant$__thrust_reduce_kernel_";

StringRef toStringRef(std::string_view sv) {
  return StringRef(sv.data(), sv.size());
}

// Bump-pointer arena owning the temporary AST built by `ManglingParser`.
// Demangling builds a DAG of `Node`s and `Node*` arrays (shared via Itanium
// substitutions) that are never individually freed; this arena allocates them
// and drops the whole AST when `parser` exits scope. `ItaniumDemangle.h`
// (shared with `libcxxabi`) leaves AST storage to the caller and does not
// export LLVM's internal `DefaultAllocator`.
struct DemangleAllocator {
  BumpPtrAllocator Alloc;

  void reset() { Alloc.Reset(); }

  template <typename T, typename... Args> T *makeNode(Args &&...args) {
    return new (Alloc.Allocate(sizeof(T), alignof(T)))
        T(std::forward<Args>(args)...);
  }

  void *allocateNodeArray(size_t sz) {
    return Alloc.Allocate(sizeof(itanium_demangle::Node *) * sz,
                          alignof(itanium_demangle::Node *));
  }
};

const itanium_demangle::FunctionEncoding *
parseFunctionEncoding(itanium_demangle::ManglingParser<DemangleAllocator> &P) {
  using namespace llvm::itanium_demangle;
  const Node *root = P.parse();
  while (root && root->getKind() == Node::KDotSuffix) {
    static_cast<const DotSuffix *>(root)->match(
        [&](const Node *prefix, std::string_view) { root = prefix; });
  }
  if (!root || root->getKind() != Node::KFunctionEncoding)
    return nullptr;
  return static_cast<const FunctionEncoding *>(root);
}

bool hasEnclosingQualifier(const itanium_demangle::Node *N, StringRef target) {
  using namespace llvm::itanium_demangle;
  while (N) {
    if (N->getKind() == Node::KNameWithTemplateArgs) {
      N = static_cast<const NameWithTemplateArgs *>(N)->Name;
    } else if (N->getKind() == Node::KAbiTagAttr) {
      N = static_cast<const AbiTagAttr *>(N)->Base;
    } else if (N->getKind() == Node::KNestedName) {
      const auto *NN = static_cast<const NestedName *>(N);
      if (NN->Qual && toStringRef(NN->Qual->getBaseName()) == target)
        return true;
      N = NN->Qual;
    } else {
      return toStringRef(N->getBaseName()) == target;
    }
  }
  return false;
}

const itanium_demangle::Node *unwrapType(const itanium_demangle::Node *N) {
  using namespace llvm::itanium_demangle;
  SmallPtrSet<const Node *, 8> visited;
  while (N) {
    if (N->getKind() == Node::KQualType) {
      N = static_cast<const QualType *>(N)->getChild();
    } else if (N->getKind() == Node::KForwardTemplateReference) {
      if (!visited.insert(N).second)
        return nullptr;
      N = static_cast<const ForwardTemplateReference *>(N)->Ref;
    } else {
      break;
    }
  }
  return N;
}

StringRef getOutermostQualifier(const itanium_demangle::Node *N) {
  using namespace llvm::itanium_demangle;
  while (N) {
    if (N->getKind() == Node::KNameWithTemplateArgs) {
      N = static_cast<const NameWithTemplateArgs *>(N)->Name;
    } else if (N->getKind() == Node::KAbiTagAttr) {
      N = static_cast<const AbiTagAttr *>(N)->Base;
    } else if (N->getKind() == Node::KNestedName) {
      N = static_cast<const NestedName *>(N)->Qual;
    } else {
      return toStringRef(N->getBaseName());
    }
  }
  return {};
}

Triple getModuleTriple(const Module &module) {
#if LLVM_VERSION_MAJOR >= 21
  return module.getTargetTriple();
#else
  return Triple(module.getTargetTriple());
#endif
}

// Resolve C/C++ `long` / `unsigned long` width from `module`'s target ABI:
// Windows (LLP64) and 32-bit targets (ILP32) use `i32`; 64-bit POSIX targets
// (LP64) use `i64`.
Type *getTargetLongTy(const Module &module) {
  LLVMContext &ctx = module.getContext();
  Triple triple = getModuleTriple(module);
  bool is32BitLong =
      triple.isOSWindows() || triple.isArch32Bit() ||
      module.getDataLayout().getPointerSizeInBits(/*AS=*/0) <= 32;
  return is32BitLong ? Type::getInt32Ty(ctx) : Type::getInt64Ty(ctx);
}

// Default signedness of unqualified C/C++ `char` for `module`'s target ABI:
// unsigned on AArch64/ARM (except Darwin and Windows), signed elsewhere (e.g.
// x86).
bool isTargetCharSigned(const Module &module) {
  Triple triple = getModuleTriple(module);
  if (triple.isAArch64() || triple.isARM())
    return triple.isOSDarwin() || triple.isOSWindows();
  return true;
}

struct DemangledScalarType {
  Type *ty = nullptr;
  bool isSigned = false;
};

DemangledScalarType parseDemangledScalarType(const Module &module,
                                             const itanium_demangle::Node *N) {
  using namespace llvm::itanium_demangle;
  N = unwrapType(N);
  if (!N || N->getKind() != Node::KNameType)
    return {};

  LLVMContext &ctx = module.getContext();
  StringRef elemName = toStringRef(static_cast<const NameType *>(N)->getName());
  return StringSwitch<DemangledScalarType>(elemName)
      .Case(kTypeLongLong, {Type::getInt64Ty(ctx), /*isSigned=*/true})
      .Case(kTypeUnsignedLongLong, {Type::getInt64Ty(ctx), /*isSigned=*/false})
      .Case(kTypeLong, {getTargetLongTy(module), /*isSigned=*/true})
      .Case(kTypeUnsignedLong, {getTargetLongTy(module), /*isSigned=*/false})
      .Case(kTypeInt, {Type::getInt32Ty(ctx), /*isSigned=*/true})
      .Case(kTypeUnsignedInt, {Type::getInt32Ty(ctx), /*isSigned=*/false})
      .Case(kTypeShort, {Type::getInt16Ty(ctx), /*isSigned=*/true})
      .Case(kTypeUnsignedShort, {Type::getInt16Ty(ctx), /*isSigned=*/false})
      .Case(kTypeSignedChar, {Type::getInt8Ty(ctx), /*isSigned=*/true})
      .Cases({kTypeUnsignedChar, kTypeBool},
             {Type::getInt8Ty(ctx), /*isSigned=*/false})
      .Case(kTypeChar, {Type::getInt8Ty(ctx), isTargetCharSigned(module)})
      .Case(kTypeFloat, {Type::getFloatTy(ctx), /*isSigned=*/true})
      .Case(kTypeDouble, {Type::getDoubleTy(ctx), /*isSigned=*/true})
      .Default({});
}

const itanium_demangle::Node *getTemplateArgs(const itanium_demangle::Node *N) {
  using namespace llvm::itanium_demangle;
  while (N) {
    if (N->getKind() == Node::KNameWithTemplateArgs)
      return static_cast<const NameWithTemplateArgs *>(N)->TemplateArgs;
    if (N->getKind() == Node::KNestedName)
      N = static_cast<const NestedName *>(N)->Name;
    else if (N->getKind() == Node::KAbiTagAttr)
      N = static_cast<const AbiTagAttr *>(N)->Base;
    else
      break;
  }
  return nullptr;
}

bool isPlusBinaryOp(const Module &module,
                    const itanium_demangle::FunctionEncoding *FE, Type *elemTy,
                    Type *retTy, DemangledScalarType retInfo) {
  using namespace llvm::itanium_demangle;
  NodeArray params = FE->getParams();
  if (params.size() < 5)
    return false;
  const Node *op = unwrapType(params[4]);
  if (!op || toStringRef(op->getBaseName()) != kPlusOpName)
    return false;
  StringRef root = getOutermostQualifier(op);
  bool isStdOrThrust =
      root == kStdNamespace || root == kThrustNamespace ||
      (root == kCudaNamespace && hasEnclosingQualifier(op, kStdNamespace));
  if (!isStdOrThrust)
    return false;

  const Node *taNode = getTemplateArgs(op);
  if (!taNode || taNode->getKind() != Node::KTemplateArgs)
    return false;
  NodeArray tparams;
  static_cast<const TemplateArgs *>(taNode)->match(
      [&](NodeArray args, const Node *) { tparams = args; });
  if (tparams.size() != 1)
    return false;

  const Node *arg = unwrapType(tparams[0]);
  if (!arg || arg->getKind() != Node::KNameType)
    return false;
  StringRef argName =
      toStringRef(static_cast<const NameType *>(arg)->getName());
  // Transparent `plus<>` (`plus<void>`) accumulates in the common type of
  // element and init, so only lower it when both have the same LLVM type.
  if (argName == kTypeVoid)
    return elemTy && elemTy == retTy;
  // `plus<bool>` converts operands to `bool` before adding.
  if (argName == kTypeBool)
    return false;

  DemangledScalarType opInfo = parseDemangledScalarType(module, arg);
  if (!opInfo.ty || opInfo.ty != retTy)
    return false;
  return !retInfo.ty || opInfo.isSigned == retInfo.isSigned;
}

DemangledScalarType
extractSecondParamPtrElemTy(const Module &module,
                            const itanium_demangle::FunctionEncoding *FE) {
  using namespace llvm::itanium_demangle;
  NodeArray params = FE->getParams();
  if (params.size() < 2)
    return {};

  const Node *param = unwrapType(params[1]);
  if (!param || param->getKind() != Node::KPointerType)
    return {};
  return parseDemangledScalarType(
      module,
      static_cast<const itanium_demangle::PointerType *>(param)->getPointee());
}

// Restrict atomicrmw lowering to widths supported by LLVM/MLIR atomic add/fadd
// (in particular excluding `i1` / `bool`, which fails instruction selection and
// MLIR `llvm.atomicrmw` verification).
bool isSupportedAtomicReductionTy(Type *ty) {
  if (ty->isIntegerTy()) {
    unsigned bits = ty->getIntegerBitWidth();
    return bits == 8 || bits == 16 || bits == 32 || bits == 64;
  }
  return ty->isFloatTy() || ty->isDoubleTy();
}

IRBuilder<> resetFnBody(Function *F) {
  F->deleteBody();
  F->setComdat(nullptr);
  F->setLinkage(Function::InternalLinkage);
  F->setPersonalityFn(nullptr);
  // Drop body-derived effect, speculation, and return attributes that no longer
  // hold after replacing the body (e.g. `memory(none)` + `willreturn` would let
  // DCE drop trap stubs), while keeping ABI and target attributes intact.
  AttributeMask staleFnAttrs;
  staleFnAttrs.addAttribute(Attribute::Memory)
      .addAttribute(Attribute::Speculatable)
      .addAttribute(Attribute::WillReturn)
      .addAttribute(Attribute::NoReturn)
      .addAttribute(Attribute::NoFree)
      .addAttribute(Attribute::NoSync)
      .addAttribute(Attribute::NoCallback)
      .addAttribute(Attribute::NoRecurse)
      .addAttribute(Attribute::Convergent)
      .addAttribute(Attribute::MustProgress);
  F->removeFnAttrs(staleFnAttrs);
  AttributeMask staleParamAttrs;
  staleParamAttrs.addAttribute(Attribute::Returned)
      .addAttribute(Attribute::ReadNone)
      .addAttribute(Attribute::WriteOnly);
  for (unsigned i = 0, e = F->arg_size(); i < e; ++i)
    F->removeParamAttrs(i, staleParamAttrs);
  F->addFnAttr(Attribute::NoUnwind);
  return IRBuilder<>(BasicBlock::Create(F->getContext(), "entry", F));
}

// Replace an unlowered Thrust `cuda_cub` wrapper with an unconditional trap so
// unreachable CUB device kernels are still stripped by GlobalDCE while any
// reachable call fails loudly at runtime instead of returning silent garbage.
void emitUnsupportedThrustTrap(Function *F) {
  IRBuilder<> B = resetFnBody(F);
  B.CreateIntrinsic(Intrinsic::trap, ArrayRef<Type *>{}, {});
  B.CreateUnreachable();
}

} // namespace

void mlir::enzyme::rewriteThrustForNonGpuBackends(llvm::Module &M) {
  LLVMContext &Ctx = M.getContext();
  PointerType *PtrTy = PointerType::getUnqual(Ctx);
  unsigned synthKernelId = 0;
  bool changed = false;

  SmallVector<Function *> funcsToProcess;
  for (Function &F : M) {
    if (!F.isDeclaration())
      funcsToProcess.push_back(&F);
  }

  for (Function *F : funcsToProcess) {
    StringRef name = F->getName();
    if (!name.starts_with(kItaniumManglingPrefix) ||
        !name.contains(kCudaCubNamespace))
      continue;

    itanium_demangle::ManglingParser<DemangleAllocator> parser(name.begin(),
                                                               name.end());
    const itanium_demangle::FunctionEncoding *FE =
        parseFunctionEncoding(parser);
    if (!FE || !FE->getName() ||
        !hasEnclosingQualifier(FE->getName(), kThrustNamespace) ||
        !hasEnclosingQualifier(FE->getName(), kCudaCubNamespace))
      continue;

    StringRef baseName = toStringRef(FE->getName()->getBaseName());
    if (baseName == kReduceNImplName) {
      changed = true;
      Type *RetTy = F->getReturnType();
      itanium_demangle::NodeArray params = FE->getParams();
      DemangledScalarType elemInfo = extractSecondParamPtrElemTy(M, FE);
      DemangledScalarType sizeInfo =
          params.size() >= 3 ? parseDemangledScalarType(M, params[2])
                             : DemangledScalarType{};
      DemangledScalarType retInfo = params.size() >= 4
                                        ? parseDemangledScalarType(M, params[3])
                                        : DemangledScalarType{};
      bool canConvertElemToRet =
          elemInfo.ty &&
          (elemInfo.ty == RetTy ||
           (elemInfo.ty->isIntegerTy() && RetTy->isIntegerTy()) ||
           (elemInfo.ty->isFloatingPointTy() && RetTy->isFloatingPointTy()) ||
           (elemInfo.ty->isIntegerTy() && RetTy->isFloatingPointTy()) ||
           (elemInfo.ty->isFloatingPointTy() && RetTy->isIntegerTy() &&
            retInfo.ty));
      bool canLowerReduce =
          F->arg_size() >= 4 && !RetTy->isVoidTy() &&
          isSupportedAtomicReductionTy(RetTy) &&
          F->getArg(1)->getType()->isPointerTy() &&
          !F->hasParamAttribute(1, Attribute::ByVal) &&
          F->getArg(2)->getType()->isIntegerTy() &&
          F->getArg(2)->getType()->getIntegerBitWidth() <= 64 &&
          F->getArg(3)->getType() == RetTy &&
          isPlusBinaryOp(M, FE, elemInfo.ty, RetTy, retInfo) &&
          canConvertElemToRet;
      if (!canLowerReduce) {
        emitUnsupportedThrustTrap(F);
        continue;
      }

      constexpr uint64_t threadsPerBlock = 128;
      constexpr uint64_t maxGridX = std::numeric_limits<int32_t>::max();
      bool sizeIsSigned = sizeInfo.ty ? sizeInfo.isSigned : true;
      Type *ElemTy = elemInfo.ty;

      IRBuilder<> B = resetFnBody(F);
      BasicBlock *entryBB = B.GetInsertBlock();
      BasicBlock *launchBB = BasicBlock::Create(Ctx, "launch", F);
      BasicBlock *trapBB = BasicBlock::Create(Ctx, "grid_overflow", F);
      BasicBlock *doLaunchBB = BasicBlock::Create(Ctx, "do_launch", F);
      BasicBlock *doneBB = BasicBlock::Create(Ctx, "done", F);

      AllocaInst *dOutSlot = B.CreateAlloca(PtrTy, nullptr, "d_out_slot");
      AllocaInst *initSlot = B.CreateAlloca(RetTy, nullptr, "init_slot");
      AllocaInst *resSlot = B.CreateAlloca(RetTy, nullptr, "res_slot");

      Value *numItems64 =
          B.CreateIntCast(F->getArg(2), B.getInt64Ty(), sizeIsSigned);
      Value *zero64 = B.getInt64(0);
      Value *hasItems = sizeIsSigned ? B.CreateICmpSGT(numItems64, zero64)
                                     : B.CreateICmpUGT(numItems64, zero64);
      B.CreateCondBr(hasItems, launchBB, doneBB);

      B.SetInsertPoint(launchBB);
      Value *gridX64 =
          B.CreateAdd(B.CreateUDiv(B.CreateSub(numItems64, B.getInt64(1)),
                                   B.getInt64(threadsPerBlock)),
                      B.getInt64(1));
      Value *gridOverflow = B.CreateICmpUGT(gridX64, B.getInt64(maxGridX));
      B.CreateCondBr(gridOverflow, trapBB, doLaunchBB);

      B.SetInsertPoint(trapBB);
      B.CreateIntrinsic(Intrinsic::trap, ArrayRef<Type *>{}, {});
      B.CreateUnreachable();

      B.SetInsertPoint(doLaunchBB);
      B.CreateStore(F->getArg(3), initSlot);

      Type *sizeTTy = M.getDataLayout().getIntPtrType(Ctx);
      uint64_t retBytes = M.getDataLayout().getTypeAllocSize(RetTy);
      Value *retBytesVal = ConstantInt::get(sizeTTy, retBytes);
      auto cudaMallocFn = M.getOrInsertFunction(
          kCudaMallocFn,
          FunctionType::get(B.getInt32Ty(), {PtrTy, sizeTTy}, false));
      auto cudaMemcpyFn = M.getOrInsertFunction(
          kCudaMemcpyFn,
          FunctionType::get(B.getInt32Ty(),
                            {PtrTy, PtrTy, sizeTTy, B.getInt32Ty()}, false));
      auto cudaFreeFn = M.getOrInsertFunction(
          kCudaFreeFn, FunctionType::get(B.getInt32Ty(), {PtrTy}, false));

      B.CreateCall(cudaMallocFn, {dOutSlot, retBytesVal});
      Value *dOut = B.CreateLoad(PtrTy, dOutSlot, "d_out");
      B.CreateCall(cudaMemcpyFn,
                   {dOut, initSlot, retBytesVal, B.getInt32(1)});

      Function *KernelF = Function::Create(
          FunctionType::get(B.getVoidTy(), {PtrTy, B.getInt64Ty(), PtrTy},
                            false),
          Function::InternalLinkage,
          kSynthReduceKernelPrefix + Twine(synthKernelId++), &M);
      KernelF->addFnAttr(Attribute::NoUnwind);
      {
        BasicBlock *KEntry = BasicBlock::Create(Ctx, "entry", KernelF);
        BasicBlock *KBody = BasicBlock::Create(Ctx, "body", KernelF);
        BasicBlock *KExit = BasicBlock::Create(Ctx, "exit", KernelF);
        IRBuilder<> KB(KEntry);
        auto readSReg64 = [&](Intrinsic::ID id) {
          return KB.CreateZExt(KB.CreateIntrinsic(id, ArrayRef<Type *>{}, {}),
                               KB.getInt64Ty());
        };
        Value *idx64 = KB.CreateAdd(
            KB.CreateMul(readSReg64(Intrinsic::nvvm_read_ptx_sreg_ctaid_x),
                         readSReg64(Intrinsic::nvvm_read_ptx_sreg_ntid_x)),
            readSReg64(Intrinsic::nvvm_read_ptx_sreg_tid_x));
        KB.CreateCondBr(KB.CreateICmpULT(idx64, KernelF->getArg(1)), KBody,
                        KExit);

        KB.SetInsertPoint(KBody);
        Value *elemVal = KB.CreateLoad(
            ElemTy, KB.CreateInBoundsGEP(ElemTy, KernelF->getArg(0), idx64));
        Value *castVal = elemVal;
        if (ElemTy != RetTy) {
          if (ElemTy->isIntegerTy() && RetTy->isIntegerTy())
            castVal = KB.CreateIntCast(elemVal, RetTy, elemInfo.isSigned);
          else if (ElemTy->isFloatingPointTy() && RetTy->isFloatingPointTy())
            castVal = KB.CreateFPCast(elemVal, RetTy);
          else if (ElemTy->isIntegerTy() && RetTy->isFloatingPointTy())
            castVal = elemInfo.isSigned ? KB.CreateSIToFP(elemVal, RetTy)
                                        : KB.CreateUIToFP(elemVal, RetTy);
          else if (ElemTy->isFloatingPointTy() && RetTy->isIntegerTy())
            castVal = retInfo.isSigned ? KB.CreateFPToSI(elemVal, RetTy)
                                       : KB.CreateFPToUI(elemVal, RetTy);
        }
        KB.CreateAtomicRMW(RetTy->isFloatingPointTy() ? AtomicRMWInst::FAdd
                                                      : AtomicRMWInst::Add,
                           KernelF->getArg(2), castVal, MaybeAlign(),
                           AtomicOrdering::Monotonic);
        KB.CreateBr(KExit);

        KB.SetInsertPoint(KExit);
        KB.CreateRetVoid();
      }

      Value *gridX = B.CreateTrunc(gridX64, B.getInt32Ty());
      auto mlirLaunchFn = M.getOrInsertFunction(
          kMlirCudaCallerPhase3Fn, FunctionType::get(B.getVoidTy(), {}, true));
      B.CreateCall(mlirLaunchFn,
                   {KernelF, gridX, B.getInt32(1), B.getInt32(1),
                    B.getInt32(threadsPerBlock), B.getInt32(1), B.getInt32(1),
                    B.getInt64(0), ConstantPointerNull::get(PtrTy),
                    F->getArg(1), numItems64, dOut});
      B.CreateCall(cudaMemcpyFn,
                   {resSlot, dOut, retBytesVal, B.getInt32(2)});
      B.CreateCall(cudaFreeFn, {dOut});
      Value *reducedVal = B.CreateLoad(RetTy, resSlot);
      B.CreateBr(doneBB);

      B.SetInsertPoint(doneBB);
      PHINode *retPhi = B.CreatePHI(RetTy, 2);
      retPhi->addIncoming(F->getArg(3), entryBB);
      retPhi->addIncoming(reducedVal, doLaunchBB);
      B.CreateRet(retPhi);
    } else if (llvm::is_contained(kUnsupportedThrustWrappers, baseName)) {
      changed = true;
      emitUnsupportedThrustTrap(F);
    }
  }

  if (changed) {
    PassBuilder PB(Ctx);
    LoopAnalysisManager LAM;
    FunctionAnalysisManager FAM;
    CGSCCAnalysisManager CGAM;
    ModuleAnalysisManager MAM;
    PB.registerModuleAnalyses(MAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerLoopAnalyses(LAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
    GlobalDCEPass().run(M, MAM);
  }
}
