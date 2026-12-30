//===- TritonAtomicAccess.h - TTIR write conflicts ---------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_JAX_ANALYSIS_TRITONATOMICACCESS_H
#define ENZYME_JAX_ANALYSIS_TRITONATOMICACCESS_H

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include <optional>

namespace mlir::enzyme {
// The caller supplies every access to a disjoint gradient allocation.
// Prove one writer per element within each loop. Return the sites that
// can revisit an element written by the same program in an earlier loop.
// Failure to prove exclusive ownership leaves all updates atomic.
std::optional<DenseSet<Operation *>>
getTritonRevisitedUpdates(ArrayRef<triton::AtomicRMWOp> updates,
                          BlockArgument base, ArrayRef<int64_t> grid,
                          ArrayRef<int64_t> gradientConstants);

// A CTA barrier can only order updates within a program. Check all
// programs, without requiring contributions across programs to be unique.
bool isLocallyInjectiveTritonUpdate(triton::AtomicRMWOp update,
                                    BlockArgument base, ArrayRef<int64_t> grid,
                                    ArrayRef<int64_t> gradientConstants);

// Prove injectivity within and across the read sites of a single seed.
// Any unpaired clear must also be disjoint from all reads.
// Only use branch guards when each paired clear executes in the same
// block as its load. Otherwise a read must cover both branch arms.
bool areDisjointTritonLoads(ArrayRef<triton::LoadOp> loads, BlockArgument base,
                            ArrayRef<int64_t> grid,
                            ArrayRef<int64_t> gradientConstants,
                            ArrayRef<triton::StoreOp> unpaired = {},
                            bool useGuards = false);

// At i, gather the contribution from i+distance only inside a segment of
// length period and the active prefix. Prove the seed and owner use i,
// the coefficient has the same address at both ends, and no contributing
// lane takes the optional zero arm of a select.
struct TritonSegmentShift {
  int32_t period, distance, active;
};
std::optional<TritonSegmentShift> getTritonSegmentShift(
    triton::AtomicRMWOp owner, triton::AtomicRMWOp shifted, triton::LoadOp seed,
    triton::LoadOp factor, BlockArgument destination, BlockArgument source,
    BlockArgument weight, Value zeroMask, ArrayRef<int64_t> grid,
    ArrayRef<int64_t> gradientConstants);

// A shifted update to a tile can be gathered from a read-only buffer.
// Lanes before the cutoff read values contributed by the same program.
// The remaining lanes need the next program along programAxis, if any.
struct TritonShiftedLoad {
  unsigned programAxis, laneAxis;
  int32_t cutoff, offset;
  // The proof covers one batch at a time if its stride is unknown.
  bool keepAtomic;
};
std::optional<TritonShiftedLoad>
getTritonShiftedLoad(triton::AtomicRMWOp owner, triton::AtomicRMWOp shifted,
                     triton::LoadOp load, BlockArgument destination,
                     BlockArgument source, ArrayRef<int64_t> grid,
                     ArrayRef<int64_t> gradientConstants);

// Number of consecutive lanes guaranteed to have the same rank-one
// index within each aligned group. The proof includes inactive lanes.
// Return one when we cannot prove a profitable grouping.
int64_t getTritonUniformWidth(Value value, BlockArgument base,
                              ArrayRef<int64_t> grid,
                              ArrayRef<int64_t> gradientConstants);

// Representative lanes whose indices cover the whole program, including
// inactive lanes. An empty result means that the proof failed.
SmallVector<int64_t> getTritonIndexLeaders(Value value, BlockArgument base,
                                           ArrayRef<int64_t> grid,
                                           ArrayRef<int64_t> gradientConstants);

// Comparisons that are constant over the entire launch, including inactive
// lanes. A grid upper bound suffices because the proof covers the whole box.
SmallVector<std::pair<Value, bool>>
getTritonConstantMasks(triton::FuncOp fn, ArrayRef<int64_t> grid,
                       ArrayRef<int64_t> gradientConstants);

// Resolve a positive upper bound using the same launch constants and
// checked arithmetic as the write-conflict analysis.
std::optional<int64_t>
getTritonLoopBound(triton::FuncOp fn, Value bound, ArrayRef<int64_t> grid,
                   ArrayRef<int64_t> gradientConstants);

// Prove that no two active program, iteration or lane coordinates
// write the same address. Unlike coverage, this permits gaps.
bool isInjectiveTritonStore(triton::StoreOp store, BlockArgument base,
                            ArrayRef<int64_t> grid,
                            ArrayRef<int64_t> gradientConstants);

// Prove that all store sites, programs, iterations and active lanes
// select distinct elements. In particular no later store overwrites
// a value saved by another iteration or program.
bool areDisjointTritonStores(ArrayRef<triton::StoreOp> stores,
                             BlockArgument base, ArrayRef<int64_t> grid,
                             ArrayRef<int64_t> gradientConstants);

// For the exact grid, prove the stores cover [0, n) without any holes.
// The caller must also check that the argument is write-only.
std::optional<int64_t>
getTritonWrittenElements(ArrayRef<triton::StoreOp> stores, BlockArgument base,
                         ArrayRef<int64_t> grid,
                         ArrayRef<int64_t> gradientConstants);

// At a fixed owner tile, visit all contributing programs on this axis.
// In a reverse sweep the old loop visited tiles in descending order.
struct TritonReductionSchedule {
  unsigned axis;
  int64_t width;
  bool reverse;
};

// An optional diagonal update may be a loop or a single tile. Prove the
// iteration bijection and equality of every active lane's destination.
std::optional<TritonReductionSchedule>
getTritonReductionSchedule(triton::AtomicRMWOp update,
                           triton::AtomicRMWOp diagonal, BlockArgument base,
                           ArrayRef<int64_t> grid,
                           ArrayRef<int64_t> gradientConstants);
} // namespace mlir::enzyme

#endif
