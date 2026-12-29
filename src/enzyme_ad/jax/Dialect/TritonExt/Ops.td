#ifndef ENZYME_AD_JAX_DIALECT_TRITONEXT_OPS_TD
#define ENZYME_AD_JAX_DIALECT_TRITONEXT_OPS_TD

include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

include "Dialect.td"

def TensorI64
    : Type<CPred<"::llvm::isa<::mlir::TensorType>($_self) && "
                 "::llvm::cast<::mlir::TensorType>($_self).getShape().size() "
                 "== 0 && "
                 "::llvm::cast<::mlir::TensorType>($_self).getElementType()."
                 "isSignlessInteger(64)">,
           "tensor<i64>", "::mlir::TensorType">,
      BuildableType<"RankedTensorType::get({}, $_builder.getIntegerType(64))">;

def TritonModuleOp : TritonExtOp<"module", [
  IsolatedFromAbove, NoRegionArguments, SymbolTable, Symbol, SymbolName,
  SymbolVisibility, NoTerminator
]> {
  let summary = "Triton Module operation";

  let arguments = (ins SymbolNameAttr : $sym_name,
                       OptionalAttr<StrAttr> : $sym_visibility);
  let regions = (region SizedRegion<1> : $bodyRegion);

  // clang-format off
  let assemblyFormat = [{
    $sym_name
    prop-dict attr-dict-with-keyword $bodyRegion
  }];
  // clang-format on
}

// Like the underlying tt.reduce, this is side-effect free but should not
// be speculated into the reverse loop by Enzyme's cache minimization.
def LogSoftmaxOp : TritonExtOp<"log_softmax",
    [NoMemoryEffect, SameOperandsAndResultType]> {
  let summary = "Log probabilities along one axis of a centered FP32 or FP64 tensor";
  let description = [{
    Compute x - log(sum(exp(x), axis)) with the reduced axis broadcast
    back to the input shape. With base2, use exp2 and log2 instead.
    EnzymeTritonOpt keeps this operation through AD so the pullback can
    use its result, then expands the primal back to the original TTIR.
  }];
  let arguments = (ins RankedTensorOf<[F32, F64]>:$input, I32Attr:$axis,
                       BoolAttr:$base2);
  let results = (outs RankedTensorOf<[F32, F64]>:$result);
  let assemblyFormat = "$input prop-dict attr-dict `:` type($input)";
  let hasVerifier = 1;
}

def StableSigmoidOp : TritonExtOp<"stable_sigmoid",
    [NoMemoryEffect, SameOperandsAndResultType]> {
  let summary = "Binary normalization with an exponent bounded above by zero";
  let description = [{
    With z = exp(x >= 0 ? -x : x), compute (x >= 0 ? 1 : z) / (1 + z).
    Keep this form through AD to use the bounded derivative on both sides
    of zero. For FP64 the primal and derivative share the reciprocal of
    the bounded denominator when both are needed.
  }];
  let arguments = (ins RankedTensorOf<[F32, F64]>:$input);
  let results = (outs RankedTensorOf<[F32, F64]>:$result);
  let assemblyFormat = "$input prop-dict attr-dict `:` type($input)";
  let hasVerifier = 1;
}

def TritonCallOp : TritonExtOp<"call", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  DeclareOpInterfaceMethods<CallOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Triton Call operation";

  let arguments = (ins
    SymbolRefAttr:$fn,
    TensorI64:$gridx,
    TensorI64:$gridy,
    TensorI64:$gridz,
    TensorI64:$clusterx,
    TensorI64:$clustery,
    TensorI64:$clusterz,
    Variadic<AnyType>:$inputs,
    DefaultValuedStrAttr<StrAttr, "">:$backend_config,
    OptionalAttr<AnyAttr>:$operand_layouts,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs,
    DefaultValuedOptionalAttr<
        ArrayAttr, "{}">:$output_operand_aliases,
    OptionalAttr<UnitAttr>:$xla_side_effect_free
  );

  let results = (outs Variadic<AnyType>);

  // clang-format off
  let assemblyFormat = [{
    $fn
    `clusters` `in` `(` $clusterx `,` $clustery `,` $clusterz `)`
    `blocks` `in` `(` $gridx `,` $gridy `,` $gridz `)`
    `(` $inputs `)`
    prop-dict attr-dict `:` functional-type($inputs, results)
  }];
  // clang-format on

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

#endif // ENZYME_AD_JAX_DIALECT_TRITONEXT_OPS_TD
