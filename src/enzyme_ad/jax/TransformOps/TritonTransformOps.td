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
  let summary = "Detach the common maximum of a finite row softmax before AD";
}

def ApplyTritonNarrowDotInputs : EnzymeTritonPatternOp<"narrow_dot_inputs"> {
  let summary = "Permit FP16 rounding of promoted dot inputs in a named kernel";
  let arguments = (ins StrAttr:$function, OptionalAttr<I64Attr>:$benefit);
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

def ApplyTritonDiscardOutputStore
    : EnzymeTritonPatternOp<"discard_output_store"> {
  let summary = "Erase writes to explicitly unobserved and disjoint outputs";
  let arguments = (ins StrAttr:$function, DenseI64ArrayAttr:$discard_output,
                       OptionalAttr<I64Attr>:$benefit);
}
