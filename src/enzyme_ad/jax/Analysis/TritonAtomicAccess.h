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

namespace mlir::enzyme {
// Check a single update site, including its active lanes. The caller proves
// that the base allocation is private and the site executes once per program.
bool hasUniqueTritonWriters(triton::AtomicRMWOp op, BlockArgument base,
                            ArrayRef<int64_t> grid);
} // namespace mlir::enzyme

#endif
