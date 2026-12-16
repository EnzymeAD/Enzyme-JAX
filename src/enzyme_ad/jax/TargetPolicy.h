//===- TargetPolicy.h - Target-aware HLO optimization policy ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines target backend detection and qualitative HLO optimization policy
// defaults shared across the C API and HLO optimization passes.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEXLA_TARGET_POLICY_H
#define ENZYMEXLA_TARGET_POLICY_H

#include "llvm/ADT/StringRef.h"

namespace mlir::enzymexla {

/// Returns whether `backend` names a GPU target (case-insensitive).
///
/// Matches PJRT/JAX/Reactant GPU platform names (`"cuda"`, `"rocm"`, `"gpu"`,
/// plus version-suffixed plugin names such as `"cuda_*"` and `"rocm_*"`) and
/// the kernel-raising backend `"xla-gpu"`. Empty or unrecognized strings (as
/// well as `"cpu"`, `"julia-cpu"`, `"tpu"`, etc.) return false and select
/// generic defaults.
inline bool isGpuBackend(llvm::StringRef backend) {
  return backend.equals_insensitive("cuda") ||
         backend.starts_with_insensitive("cuda_") ||
         backend.equals_insensitive("rocm") ||
         backend.starts_with_insensitive("rocm_") ||
         backend.equals_insensitive("gpu") ||
         backend.equals_insensitive("xla-gpu");
}

/// Resolved target-aware optimization policy combining backend defaults and
/// compilation phase.
struct TargetPolicy {
  /// Whether to enable `select_comp_iota_const_simplify`,
  /// `select_comp_iota_to_dus`, and `select_pad_to_dus`. When false on GPU,
  /// the `select` is retained (though other passes may still fold or pad its
  /// boolean mask); other concat-forming patterns such as
  /// `dynamic_update_to_concat` are unaffected.
  bool enableSelectToConcat = true;
  /// Whether `add_pad_pad_to_concat`, `binop_pad_to_concat_add`, and
  /// `binop_pad_to_concat_mul` skip concatenating along the innermost non-unit
  /// dimension (where every trailing dimension has static extent 1). Does not
  /// affect non-concatenating overlapping-pad containment rewrites in
  /// `AddPadPadToConcat` or other concat-forming passes.
  bool skipMinorDimPadToConcat = false;
};

/// Builds a `TargetPolicy` from a backend string and pre-AD phase flag.
///
/// Empty or unrecognized `backend` strings select generic defaults matching
/// legacy behavior. On GPU backends, the three select-to-concat/DUS patterns
/// stay enabled only when `preAD` is true and pad-to-concat patterns skip
/// concatenating along the innermost non-unit dimension.
inline TargetPolicy getTargetPolicy(llvm::StringRef backend,
                                    bool preAD = false) {
  TargetPolicy policy;
  if (isGpuBackend(backend)) {
    policy.enableSelectToConcat = preAD;
    policy.skipMinorDimPadToConcat = true;
  }
  return policy;
}

} // namespace mlir::enzymexla

#endif // ENZYMEXLA_TARGET_POLICY_H
