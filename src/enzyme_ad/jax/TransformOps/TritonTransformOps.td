//===- TritonTransformOps.td - TTIR transform patterns -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.td"
include "mlir/Dialect/Transform/IR/TransformDialect.td"

class EnzymeTritonPatternOp<string mnemonic>
    : Op<Transform_Dialect, "apply_patterns.enzyme_triton." # mnemonic,
         [DeclareOpInterfaceMethods<PatternDescriptorOpInterface>]> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit);
  let assemblyFormat = "prop-dict attr-dict";
}

def ApplyTritonFoldExpandedSum : EnzymeTritonPatternOp<"fold_expanded_sum"> {
  let summary = "Fold sums along a newly expanded dimension";
}

def ApplyTritonDetachSoftmaxShift
    : EnzymeTritonPatternOp<"detach_softmax_shift"> {
  let summary = "Detach cancelling maximum shifts in softmax, log-softmax and guarded log-sum-exp before AD";
}

def ApplyTritonTensorCoreReduce : EnzymeTritonPatternOp<"tensor_core_reduce"> {
  let summary = "Recover low-precision dot operands and carry reductions in FP32";
  let arguments = (ins StrAttr:$function, OptionalAttr<I64Attr>:$benefit);
}

def ApplyTritonStoreZeroedGradient
    : EnzymeTritonPatternOp<"store_zeroed_gradient"> {
  let summary = "Store single-writer gradients into zeroed private buffers";
  let description = [{
    As in enzyme-triton-opt, the caller guarantees disjoint zeroed gradient
    buffers, a (rows, column_tiles, 1) launch, and the value row_width for
    each listed width argument. Indices refer to the named TTIR function.
    fp32_atomic_ftz promises that global FP32 atomics flush subnormals.
    cuda_atomic_add permits PTX to combine an indexed contribution
    with the dense update for a single column tile.
  }];
  let arguments = (ins StrAttr:$function, DenseI64ArrayAttr:$zeroed_args,
                       OptionalAttr<DenseI64ArrayAttr>:$width_args,
                       I64Attr:$row_width, I64Attr:$column_tiles,
                       OptionalAttr<BoolAttr>:$fp32_atomic_ftz,
                       OptionalAttr<BoolAttr>:$cuda_atomic_add,
                       OptionalAttr<I64Attr>:$benefit);
}

def ApplyTritonRemoveAtomics : EnzymeTritonPatternOp<"remove_atomics"> {
  let summary = "Replace private TTIR gradient atomics with ordinary updates";
  let description = [{
    The launch respects the three positive gradient_grid bounds. As in
    enzyme-triton-opt, gradient_args are disjoint allocations, zeroed_args
    are initially positive zero and all accesses stay in their allocation.
    gradient_constants lists pairs of argument indices and exact i32 values.
    cuda_atomic_add permits PTX on NVIDIA targets (SM80+ for BF16).
  }];
  let arguments = (ins StrAttr:$function, DenseI64ArrayAttr:$gradient_args,
                       DenseI64ArrayAttr:$gradient_grid,
                       OptionalAttr<DenseI64ArrayAttr>:$gradient_constants,
                       OptionalAttr<DenseI64ArrayAttr>:$zeroed_args,
                       OptionalAttr<BoolAttr>:$fp32_atomic_ftz,
                       OptionalAttr<BoolAttr>:$cuda_atomic_add,
                       OptionalAttr<I64Attr>:$benefit);
}

def ApplyTritonReplayImmutableLoad
    : EnzymeTritonPatternOp<"replay_immutable_load"> {
  let summary = "Recreate immutable input tiles in the reverse loop";
  let description = [{
    Argument indices refer to the named tt.func. The caller guarantees
    launch-wide immutability for readonly_args or disjoint storage for
    noalias_args, as in enzyme-triton-opt. Unsafe uses keep their tapes.
  }];
  let arguments = (ins StrAttr:$function,
                       OptionalAttr<DenseI64ArrayAttr>:$readonly_args,
                       OptionalAttr<DenseI64ArrayAttr>:$noalias_args,
                       OptionalAttr<I64Attr>:$benefit);
}
