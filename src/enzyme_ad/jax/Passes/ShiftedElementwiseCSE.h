//===- ShiftedElementwiseCSE.h - Merge shifted computations -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "src/enzyme_ad/jax/BlockOpOrder.h"

namespace mlir {
namespace enzyme {

/// Merge the elementwise computations of `a` and `b` if they are structurally
/// equal and their inputs agree on at least half of the rows after a shift
/// along one dimension.
///
/// The union of their rows is computed once, and both values become slices of
/// it. Rows that cannot be shown to agree, such as those next to a boundary,
/// become extra rows of the union. Computations of fewer than `minOps`
/// operations are left alone. Does not change the IR on failure.
LogicalResult mergeShiftedElementwise(Value a, Value b, int64_t minOps,
                                      PatternRewriter &rewriter,
                                      BlockOpOrder *blockOrder = nullptr);

} // namespace enzyme
} // namespace mlir
