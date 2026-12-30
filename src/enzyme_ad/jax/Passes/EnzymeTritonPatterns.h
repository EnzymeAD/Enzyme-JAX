//===- EnzymeTritonPatterns.h - TTIR pattern population ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_JAX_PASSES_ENZYMETRITONPATTERNS_H
#define ENZYME_JAX_PASSES_ENZYMETRITONPATTERNS_H

#include "mlir/IR/PatternMatch.h"

namespace mlir::triton {
class FuncOp;
} // namespace mlir::triton

namespace mlir::enzyme {
struct EnzymeTritonOptPassOptions;
void shareTritonPolynomialProducts(triton::FuncOp fn,
                                   ArrayRef<int64_t> outputs);
void packTritonColumnSums(triton::FuncOp fn);
void scheduleTritonLoopLoads(triton::FuncOp fn,
                             const EnzymeTritonOptPassOptions &options);
void splitTritonAtomicReductions(triton::FuncOp fn,
                                 ArrayRef<int64_t> gradientArgs,
                                 ArrayRef<int64_t> grid,
                                 ArrayRef<int64_t> constants,
                                 ArrayRef<int64_t> zeroed,
                                 ArrayRef<int64_t> immutable, bool cuda);
void addFoldExpandedSum(RewritePatternSet &patterns,
                        PatternBenefit benefit = 1);
void addSimplifyRmsJvp(RewritePatternSet &patterns);
void addDetachAttentionShift(RewritePatternSet &patterns);
void addExpandPaddedDots(RewritePatternSet &patterns);
void addRollFP32Dots(RewritePatternSet &patterns);
void addDetachSoftmaxShift(RewritePatternSet &patterns,
                           PatternBenefit benefit = 1);
void narrowTritonAtomicDots(triton::FuncOp fn, ArrayRef<int64_t> gradientArgs,
                            bool narrowCarriedDotInputs,
                            bool narrowPairedDotInputs,
                            bool narrowNegatedDotInputs);
void addTensorCoreReduce(RewritePatternSet &patterns, StringRef function,
                         PatternBenefit benefit = 1);
void addStoreZeroedGradient(RewritePatternSet &patterns, StringRef function,
                            ArrayRef<int64_t> zeroedArgs,
                            ArrayRef<int64_t> widthArgs, int64_t rowWidth,
                            int64_t columnTiles, bool fp32AtomicFtz,
                            bool cudaAtomicAdd, PatternBenefit benefit = 1);
void addRemoveTritonAtomics(RewritePatternSet &patterns, StringRef function,
                            ArrayRef<int64_t> gradientArgs,
                            ArrayRef<int64_t> gradientGrid,
                            ArrayRef<int64_t> gradientConstants,
                            ArrayRef<int64_t> zeroedArgs, bool fp32AtomicFtz,
                            bool cudaAtomicAdd, PatternBenefit benefit = 1,
                            ArrayRef<int64_t> noaliasArgs = {},
                            bool reduceUniformAtomics = false);
void addReplayImmutableLoad(RewritePatternSet &patterns, StringRef function,
                            ArrayRef<int64_t> readonlyArgs,
                            ArrayRef<int64_t> noaliasArgs,
                            PatternBenefit benefit = 1,
                            bool saveResiduals = false);
} // namespace mlir::enzyme

#endif
