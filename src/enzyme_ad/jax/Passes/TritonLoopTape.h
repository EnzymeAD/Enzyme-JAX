//===- TritonLoopTape.h - Paired TTIR forward and reverse loops -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_JAX_PASSES_TRITONLOOPTAPE_H
#define ENZYME_JAX_PASSES_TRITONLOOPTAPE_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"
#include <optional>

namespace mlir::enzyme {
struct EnzymeTritonOptPassOptions;
namespace triton_detail {

// A single producer writes slot i and a single consumer reads n-1-j.
struct LoopTape {
  Operation *store, *load;
  memref::DeallocOp dealloc;
  scf::ForOp forward, reverse;
  arith::SubIOp slot;

  static std::optional<LoopTape> match(memref::AllocOp alloc);
  // A pure address calculation that can use the matching reverse slot.
  bool collectAddress(Value address, llvm::SetVector<Operation *> &ops) const;
  void erase(PatternRewriter &rewriter) const;
};

bool isImmutableInput(Value ptr, StringRef function, ArrayRef<int64_t> readonly,
                      ArrayRef<int64_t> noalias);

// A gradient store computed solely from a forward value, an output seed and
// the iteration number. Moving the store leaves seed consumption in reverse.
struct GradientSlice {
  LoopTape &tape;
  Operation *state;
  llvm::SetVector<Operation *> ops;
  DenseSet<Operation *> dead;
  triton::LoadOp seed;
  triton::ReduceOp sum;
  triton::StoreOp clear;

  bool collect(Value v);
  bool match(triton::StoreOp store, const EnzymeTritonOptPassOptions &options);
  void moveStore(PatternRewriter &rewriter, triton::StoreOp store,
                 Value forwardValue, bool reread = false);
};

void addReduceStateAdjoint(RewritePatternSet &patterns,
                           const EnzymeTritonOptPassOptions &options);
} // namespace triton_detail
} // namespace mlir::enzyme

#endif
