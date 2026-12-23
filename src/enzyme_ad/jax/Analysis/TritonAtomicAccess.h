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
#include <optional>

namespace mlir::enzyme {
// The caller supplies every access to a disjoint gradient allocation.
// Check for collisions within and between sites, including loop iterations.
bool hasUniqueTritonWriters(ArrayRef<triton::AtomicRMWOp> updates,
                            BlockArgument base, ArrayRef<int64_t> grid,
                            ArrayRef<int64_t> gradientConstants);

// At a fixed owner tile, visit all contributing programs on this axis.
// In a reverse sweep the old loop visited tiles in descending order.
struct TritonReductionSchedule {
  unsigned axis;
  int64_t width;
  bool reverse;
};

// A separate diagonal loop is optional. Prove both the bijection between
// iterations and the equality of each active lane's destination address.
std::optional<TritonReductionSchedule>
getTritonReductionSchedule(triton::AtomicRMWOp update,
                           triton::AtomicRMWOp diagonal, BlockArgument base,
                           ArrayRef<int64_t> grid,
                           ArrayRef<int64_t> gradientConstants);
} // namespace mlir::enzyme

#endif
