//===- DiscardUnreferencedLinkonce.cpp - GlobalDCE for linkonce functions -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------------===//
//
// symbol-dce keeps every symbol that is not private, so a linkonce
// definition the inliner has folded into all its callers survives it. Each
// translation unit that uses such a function defines its own copy, so an
// unreferenced definition is discardable, as in LLVM's GlobalDCE. A weak
// definition is not: an explicit template instantiation is weak_odr and the
// only definition its `extern template` users will find.
//
//===---------------------------------------------------------------------===//
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_DISCARDUNREFERENCEDLINKONCEPASS
#include "src/enzyme_ad/jax/Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;

namespace {
static bool isDiscardableLinkage(LLVM::Linkage linkage) {
  switch (linkage) {
  case LLVM::Linkage::Linkonce:
  case LLVM::Linkage::LinkonceODR:
    return true;
  default:
    return false;
  }
}

struct DiscardUnreferencedLinkoncePass
    : public enzyme::impl::DiscardUnreferencedLinkoncePassBase<
          DiscardUnreferencedLinkoncePass> {
  using DiscardUnreferencedLinkoncePassBase::
      DiscardUnreferencedLinkoncePassBase;

  void runOnOperation() override {
    Operation *root = getOperation();
    DenseMap<StringAttr, LLVM::LLVMFuncOp> candidates;
    SmallVector<LLVM::LLVMFuncOp> candidateList;
    SmallVector<Operation *, 16> worklist;

    for (Region &region : root->getRegions()) {
      for (Block &block : region) {
        for (Operation &op : block) {
          if (auto func = dyn_cast<LLVM::LLVMFuncOp>(&op);
              func && !func.isExternal() &&
              isDiscardableLinkage(func.getLinkage())) {
            candidates.try_emplace(func.getSymNameAttr(), func);
            candidateList.push_back(func);
          } else {
            worklist.push_back(&op);
          }
        }
      }
    }
    if (candidateList.empty())
      return;

    // Single-pass mark-and-sweep from non-discardable roots: O(N) regardless of
    // dead-chain depth, and also reclaims unreachable recursive linkonce
    // cycles.
    DenseSet<Operation *> liveCandidates;
    while (!worklist.empty()) {
      Operation *op = worklist.pop_back_val();
      std::optional<SymbolTable::UseRange> uses =
          SymbolTable::getSymbolUses(op);
      if (!uses)
        return;
      for (const SymbolTable::SymbolUse &use : *uses) {
        auto it = candidates.find(use.getSymbolRef().getRootReference());
        if (it != candidates.end() && liveCandidates.insert(it->second).second)
          worklist.push_back(it->second);
      }
    }

    for (LLVM::LLVMFuncOp func : candidateList)
      if (!liveCandidates.contains(func))
        func.erase();
  }
};
} // namespace
