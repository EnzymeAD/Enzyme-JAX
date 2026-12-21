//===- RemoveAtomics.h - Conflicts between atomic updates --------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_JAX_PASSES_REMOVEATOMICS_H
#define ENZYME_JAX_PASSES_REMOVEATOMICS_H

#include <isl/isl-noexceptions.h>

namespace mlir::enzyme {
// Each map goes from active statement instances to elements of the same
// allocation. Pair instances that touch the same element. For one operation
// exclude only the identity, not all pairs from the same static instruction.
inline isl::map getAtomicConflicts(const isl::map &a, const isl::map &b) {
  return a.apply_range(b.reverse());
}

inline isl::map getAtomicSelfConflicts(const isl::map &access) {
  return getAtomicConflicts(access, access)
      .subtract(access.domain().identity());
}
} // namespace mlir::enzyme

#endif
