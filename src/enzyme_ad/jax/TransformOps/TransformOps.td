include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.td"
include "mlir/Dialect/Transform/IR/TransformDialect.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def SearchablePatternDescriptorOpInterface :
    OpInterface<"SearchablePatternDescriptorOpInterface",
                [PatternDescriptorOpInterface]> {
  let methods = [
    StaticInterfaceMethod<
      [{Generates possible attribute combinations for opaque op construction.}],
      "::llvm::SmallVector<::mlir::DictionaryAttr>",
      "getPossibleAttrCombinations",
      (ins "::mlir::Builder &":$builder),
      /*methodBody=*/[{}],
      /*defaultImplementation=*/[{
        return {builder.getDictionaryAttr({})};
      }]>,
  ];
}

def BlockOrderPatternDescriptorOpInterface :
    OpInterface<"BlockOrderPatternDescriptorOpInterface",
                [PatternDescriptorOpInterface]> {
  let cppNamespace = "::mlir::transform";
  let methods = [
    InterfaceMethod<
      [{Populates patterns with an optional incremental block op order.}],
      "void",
      "populatePatternsWithBlockOrder",
      (ins "::mlir::RewritePatternSet &":$patterns,
           "::mlir::enzyme::BlockOpOrder *":$blockOrder)>,
  ];
}

def ApplyEnzymeHLOPatternsOp : TransformDialectOp<"enzyme_hlo.apply_patterns",
    [TransformOpInterface, TransformEachOpTrait,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     ReportTrackingListenerFailuresOpTrait]
        # GraphRegionNoTerminator.traits> {
  let summary = "Greedily applies patterns with incremental block op ordering";
  let description = [{
    Applies the patterns listed in its region to the body of the target op,
    mirroring `transform.apply_patterns` while maintaining an incremental
    `mlir::enzyme::BlockOpOrder` alongside the transform tracking listener.
  }];

  let arguments = (ins
    TransformHandleTypeInterface:$target,
    UnitAttr:$apply_cse,
    DefaultValuedAttr<I64Attr, "-1">:$max_iterations,
    DefaultValuedAttr<I64Attr, "-1">:$max_num_rewrites);
  let results = (outs);
  let regions = (region MaxSizedRegion<1>:$patterns);

  let assemblyFormat = "`to` $target $patterns oilist(`apply_cse` $apply_cse | `max_iterations` `=` $max_iterations | `max_num_rewrites` `=` $max_num_rewrites) attr-dict `:` type($target)";
  let hasVerifier = 1;

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins
        "Value":$target,
        CArg<"function_ref<void(OpBuilder &, Location)>", "nullptr">:
            $bodyBuilder)>,
  ];

  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
      ::mlir::transform::TransformRewriter &rewriter,
      ::mlir::Operation *target,
      ::mlir::transform::ApplyToEachResultList &results,
      ::mlir::transform::TransformState &state);
  }];
}

class EnzymeHLOPatternOp<string mnemonic, list<Trait> traits = []>
    : Op<Transform_Dialect,
         "apply_patterns.enzyme_hlo." # mnemonic,
          // For some reason, inherited methods are not getting declared...
         !listconcat(
            [DeclareOpInterfaceMethods<SearchablePatternDescriptorOpInterface>,
             DeclareOpInterfaceMethods<BlockOrderPatternDescriptorOpInterface>,
             DeclareOpInterfaceMethods<PatternDescriptorOpInterface>],
            traits)> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit);
  list<string> patterns = [];
  let assemblyFormat = "prop-dict attr-dict";
}

// A pattern op whose patterns take an optional integer parameter, 0 when it
// is absent (`name(parameter)` in a pattern list).
class EnzymeHLOOptionalParameterPatternOp<string mnemonic,
                                          list<Trait> traits = []>
    : EnzymeHLOPatternOp<mnemonic, traits> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit,
                       OptionalAttr<I64Attr>:$parameter);
  bit hasParameter = 1;
}

class EnzymeHLOParameterizedPatternOp<string mnemonic, list<Trait> traits = []>
    : Op<Transform_Dialect,
         "apply_patterns.enzyme_hlo." # mnemonic,
          // For some reason, inherited methods are not getting declared...
         !listconcat(
            [SearchablePatternDescriptorOpInterface,
             DeclareOpInterfaceMethods<PatternDescriptorOpInterface>],
            traits)> {
}

// benefit 65k
def ApplyAddSimplifyPatterns : EnzymeHLOPatternOp<
    "add_simplify"> {
  let patterns = ["AddSimplify"];
}
def ApplyReplaceNegAddWithSubtract: EnzymeHLOPatternOp<
    "replace_neg_add_with_subtract"> {
  let patterns = ["ReplaceNegAddWithSubtract"];
}
def ApplyReplaceSubtractNegWithAdd: EnzymeHLOPatternOp<
    "replace_subtract_neg_with_add"> {
  let patterns = ["ReplaceSubtractNegWithAdd"];
}
def ApplySubSimplifyPatterns : EnzymeHLOPatternOp<
    "sub_simplify"> {
  let patterns = ["SubSimplify"];
}
def ApplyAndSimplifyPatterns : EnzymeHLOPatternOp<
    "and_simplify"> {
  let patterns = ["AndSimplify"];
}
def ApplyReduceOrAndPadPatterns : EnzymeHLOPatternOp<
    "reduce_or_and_pad"> {
  let patterns = ["ReduceOrAndPad"];
}
def ApplyReduceOrAndPatterns : EnzymeHLOPatternOp<
    "reduce_or_and"> {
  let patterns = ["ReduceOrAnd"];
}
def ApplyMaxSimplifyPatterns : EnzymeHLOPatternOp<
    "max_simplify"> {
  let patterns = ["MaxSimplify"];
}
def ApplyMinSimplifyPatterns : EnzymeHLOPatternOp<
    "min_simplify"> {
  let patterns = ["MinSimplify"];
}
def ApplyOrSimplifyPatterns : EnzymeHLOPatternOp<
    "or_simplify"> {
  let patterns = ["OrSimplify"];
}
def ApplyMulSimplifyPatterns : EnzymeHLOPatternOp<
    "mul_simplify"> {
  let patterns = ["MulSimplify"];
}
def ApplyFmaSimplifyPatterns : EnzymeHLOPatternOp<
    "fma_simplify"> {
  let patterns = ["FmaSimplify"];
}
def ApplyDivSimplifyPatterns : EnzymeHLOPatternOp<
    "div_simplify"> {
  let patterns = ["DivSimplify"];
}
def ApplyPowSimplifyPatterns : EnzymeHLOPatternOp<
    "pow_simplify"> {
  let patterns = ["PowSimplify"];
}
def ApplyNoopSlicePatterns : EnzymeHLOPatternOp<
    "noop_slice"> {
  let patterns = ["NoopSlice"];
}
def ApplyNoopReversePatterns : EnzymeHLOPatternOp<
    "noop_reverse"> {
  let patterns = ["NoopReverse"];
}
def ApplySliceReversePatterns : EnzymeHLOPatternOp<
    "slice_reverse"> {
  let patterns = ["SliceReverse"];
}
def ApplySliceSlicePatterns : EnzymeHLOPatternOp<
    "slice_slice"> {
  let patterns = ["SliceSlice"];
}
def ApplyPadSimplifyPatterns : EnzymeHLOParameterizedPatternOp<
    "pad_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(1024)))};
    }
  }];
}
def ApplyNegativePadToSlicePatterns : EnzymeHLOPatternOp<
    "negative_pad_to_slice"> {
  let patterns = ["NegativePadToSlice"];
}
def ApplySliceSimplifyPatterns : EnzymeHLOPatternOp<
    "slice_simplify"> {
  let patterns = ["SliceSimplify"];
}
def ApplyConvertSimplifyPatterns : EnzymeHLOPatternOp<
    "convert_simplify"> {
  let patterns = ["ConvertSimplify"];
}
def ApplyDynamicSliceToStaticPatterns : EnzymeHLOPatternOp<
    "dynamic_slice_to_static"> {
  let patterns = ["DynamicSliceToStatic"];
}
def ApplyDynamicUpdateSliceElimPatterns : EnzymeHLOPatternOp<
    "dynamic_update_slice_elim"> {
  let patterns = ["DynamicUpdateSliceElim"];
}
def ApplyDeadDUSWriteElimPatterns : EnzymeHLOPatternOp<
    "dead_dus_write_elim"> {
  let patterns = ["DeadDUSWriteElim"];
}
def ApplyReduceToReshapePatterns : EnzymeHLOPatternOp<
    "reduce_to_reshape"> {
  let patterns = ["ReduceToReshape"];
}
def ApplyBroadcastToReshapePatterns : EnzymeHLOPatternOp<
    "broadcast_to_reshape"> {
  let patterns = ["BroadcastToReshape"];
}
def ApplyNotConstProp : EnzymeHLOOptionalParameterPatternOp<
    "not_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::NotOp,stablehlo::notOp>"];
}
def ApplyIsFiniteConstProp : EnzymeHLOOptionalParameterPatternOp<
    "is_finite_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::IsFiniteOp,stablehlo::isFiniteOp>"];
}
def ApplyLogConstProp : EnzymeHLOOptionalParameterPatternOp<
    "log_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::LogOp,stablehlo::logOp>"];
}
def ApplyLogPlusConstProp : EnzymeHLOOptionalParameterPatternOp<
    "log_plus_one_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::Log1pOp,stablehlo::log1pOp>"];
}
def ApplyLog2ConstProp : EnzymeHLOOptionalParameterPatternOp<
    "log2_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::Log2Op,stablehlo::log2Op>"];
}
def ApplyNegConstProp : EnzymeHLOOptionalParameterPatternOp<
    "neg_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::NegOp,stablehlo::negOp>"];
}
def ApplySqrtConstProp : EnzymeHLOOptionalParameterPatternOp<
    "sqrt_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::SqrtOp,stablehlo::sqrtOp>"];
}
def ApplyRsqrtConstProp : EnzymeHLOOptionalParameterPatternOp<
    "rsqrt_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::RsqrtOp,stablehlo::rsqrtOp>"];
}
def ApplyCosConstProp : EnzymeHLOOptionalParameterPatternOp<
    "cos_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::CosineOp,stablehlo::cosineOp>"];
}
def ApplySinConstProp : EnzymeHLOOptionalParameterPatternOp<
    "sin_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::SineOp,stablehlo::sineOp>"];
}
def ApplyExpConstProp : EnzymeHLOOptionalParameterPatternOp<
    "exp_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::ExpOp,stablehlo::exponentialOp>"];
}
def ApplyExpm1ConstProp : EnzymeHLOOptionalParameterPatternOp<
    "expm1_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::Expm1Op,stablehlo::expm1Op>"];
}
def ApplyExp2ConstProp : EnzymeHLOOptionalParameterPatternOp<
    "exp2_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::Exp2Op,stablehlo::exp2Op>"];
}
def ApplyTanhConstProp : EnzymeHLOOptionalParameterPatternOp<
    "tanh_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::TanhOp,stablehlo::tanhOp>"];
}
def AbsConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "abs_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::AbsOp,stablehlo::absOp>"];
}
def ApplyLogisticConstProp : EnzymeHLOOptionalParameterPatternOp<
    "logistic_const_prop"> {
  let patterns = ["UnaryConstProp<stablehlo::LogisticOp,stablehlo::logisticOp>"];
}
def ApplyConjConstProp : EnzymeHLOOptionalParameterPatternOp<
    "conj_const_prop"> {
  let patterns = ["UnaryConstProp<chlo::ConjOp,conjOp>"];
}
def ApplyChloInfConstProp : EnzymeHLOPatternOp<
    "chlo_inf_const_prop">{
  let patterns = ["ChloInfConstProp"];
}
def ApplyGammaConstProp : EnzymeHLOPatternOp<
    "gamma_const_prop">{
  let patterns = ["GammaConstProp"];
}
def ApplyCeilConstProp : EnzymeHLOOptionalParameterPatternOp<
    "ceil_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::CeilOp,stablehlo::ceilOp>"];
}
def ApplyCbrtConstProp : EnzymeHLOOptionalParameterPatternOp<
    "cbrt_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::CbrtOp,stablehlo::cbrtOp>"];
}
def ApplyRealConstProp : EnzymeHLOOptionalParameterPatternOp<
    "real_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::RealOp,stablehlo::realOp>"];
}
def ApplyImagConstProp : EnzymeHLOOptionalParameterPatternOp<
    "imag_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::ImagOp,stablehlo::imagOp>"];
}
def ApplyRoundConstProp : EnzymeHLOOptionalParameterPatternOp<
    "round_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::RoundOp,stablehlo::roundOp>"];
}
def ApplyRoundNearestEvenConstProp : EnzymeHLOOptionalParameterPatternOp<
    "round_nearest_even_const_prop">{
  let patterns = [
    "UnaryConstProp<stablehlo::RoundNearestEvenOp,stablehlo::roundNearestEvenOp>"
  ];
}
def ApplySignConstProp : EnzymeHLOOptionalParameterPatternOp<
    "sign_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::SignOp,stablehlo::signOp>"];
}
def ApplyFloorConstProp : EnzymeHLOOptionalParameterPatternOp<
    "floor_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::FloorOp,stablehlo::floorOp>"];
}
def ApplyTanConstProp : EnzymeHLOOptionalParameterPatternOp<
    "tan_const_prop">{
  let patterns = ["UnaryConstProp<stablehlo::TanOp,stablehlo::tanOp>"];
}
def ApplyAcosConstProp : EnzymeHLOOptionalParameterPatternOp<
    "acos_const_prop">{
  let patterns = ["UnaryConstProp<chlo::AcosOp,acosOp>"];
}
def ApplyAcoshConstProp : EnzymeHLOOptionalParameterPatternOp<
    "acosh_const_prop">{
  let patterns = ["UnaryConstProp<chlo::AcoshOp,acoshOp>"];
}
def ApplyAsinConstProp : EnzymeHLOOptionalParameterPatternOp<
    "asin_const_prop">{
  let patterns = ["UnaryConstProp<chlo::AsinOp,asinOp>"];
}
def ApplyAsinhConstProp : EnzymeHLOOptionalParameterPatternOp<
    "asinh_const_prop">{
  let patterns = ["UnaryConstProp<chlo::AsinhOp,asinhOp>"];
}
def ApplyAtanConstProp : EnzymeHLOOptionalParameterPatternOp<
    "atan_const_prop">{
  let patterns = ["UnaryConstProp<chlo::AtanOp,atanOp>"];
}
def ApplyAtanhConstProp : EnzymeHLOOptionalParameterPatternOp<
    "atanh_const_prop">{
  let patterns = ["UnaryConstProp<chlo::AtanhOp,atanhOp>"];
}
def ApplyCoshConstProp : EnzymeHLOOptionalParameterPatternOp<
    "cosh_const_prop">{
  let patterns = ["UnaryConstProp<chlo::CoshOp,coshOp>"];
}
def ApplySinhConstProp : EnzymeHLOOptionalParameterPatternOp<
    "sinh_const_prop">{
  let patterns = ["UnaryConstProp<chlo::SinhOp,sinhOp>"];
}
def ApplyReluConstProp : EnzymeHLOOptionalParameterPatternOp<
    "relu_const_prop">{
  let patterns = ["UnaryConstProp<enzymexla::ReluOp,reluOp>"];
}
def ApplyGeluConstProp : EnzymeHLOOptionalParameterPatternOp<
    "gelu_const_prop">{
  let patterns = ["GeluConstProp"];
}
def ApplyTGammaConstProp : EnzymeHLOPatternOp<
    "tgamma_const_prop">{
  let patterns = ["TGammaConstProp"];
}
def ApplyLGammaConstProp : EnzymeHLOPatternOp<
    "lgamma_const_prop">{
  let patterns = ["LGammaConstProp", "CHLOLGammaConstProp"];
}
def ApplyBinomialProgressConstProp : EnzymeHLOPatternOp<
    "binomial_progress_const_prop"> {
  let patterns = ["BinomialProgressConstProp"];
}
def ApplySoftplusConstProp : EnzymeHLOOptionalParameterPatternOp<
    "softplus_const_prop"> {
  let patterns = ["UnaryConstProp<enzymexla::SoftplusOp,softplusOp>"];
}
def ApplyEluConstProp : EnzymeHLOOptionalParameterPatternOp<
    "elu_const_prop"> {
  let patterns = ["EluConstProp"];
}
def ApplySeluConstProp : EnzymeHLOOptionalParameterPatternOp<
    "selu_const_prop"> {
  let patterns = ["UnaryConstProp<enzymexla::SeluOp,seluOp>"];
}
def ApplyCeluConstProp : EnzymeHLOOptionalParameterPatternOp<
    "celu_const_prop"> {
  let patterns = ["CeluConstProp"];
}
def SignAbsSimplifyPatterns : EnzymeHLOPatternOp<
    "sign_abs_simplify"> {
  let patterns = ["SignAbsSimplify"];
}
def AbsPositiveSimplifyPatterns : EnzymeHLOPatternOp<
    "abs_positive_simplify"> {
  let patterns = ["AbsPositiveSimplify"];
}

def ApplySquareAbsSimplify : EnzymeHLOParameterizedPatternOp<
    "square_abs_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyDivideDivideSimplifyPatterns : EnzymeHLOPatternOp<
    "divide_divide_simplify"> {
  let patterns = ["DivideDivideSimplify"];
}

// regular benefit
def ApplyConvertConcatPatterns : EnzymeHLOPatternOp<
    "convert_concat"> {
  let patterns = ["ConvertConcat"];
}
def ApplyDynamicUpdateToConcatPatterns : EnzymeHLOPatternOp<
    "dynamic_update_to_concat"> {
  let patterns = ["DynamicUpdateToConcat"];
}
def ApplySliceOfDynamicUpdatePatterns : EnzymeHLOPatternOp<
    "slice_of_dynamic_update"> {
  let patterns = ["SliceOfDynamicUpdate"];
}
def ApplySliceOfUpdateWithoutCornersPatterns : EnzymeHLOPatternOp<
    "slice_of_updatewithoutcorners"> {
  let patterns = ["SliceOfUpdateWithoutCorners"];
}
def ApplySliceElementwisePatterns : EnzymeHLOPatternOp<
    "slice_elementwise"> {
  let patterns = ["SliceElementwise"];
}
def ApplyDynamicSliceElementwisePatterns : EnzymeHLOPatternOp<
    "dynamic_slice_elementwise"> {
  let patterns = ["DynamicSliceElementwise"];
}
def ApplySlicePadPatterns : EnzymeHLOPatternOp<
    "slice_pad"> {
  let patterns = ["SlicePad"];
}
def ApplyPadReduceWindowPatterns : EnzymeHLOPatternOp<
    "pad_reduce_window"> {
  let patterns = ["PadReduceWindow"];
}
def ApplyReduceWindowWrapSimplify : EnzymeHLOPatternOp<
    "reduce_window_wrap"> {
  let patterns = ["ReduceWindowWrapSimplify"];
}
def ApplyConvolutionPadPatterns : EnzymeHLOPatternOp<
    "convolution_pad"> {
  let patterns = ["ConvolutionPad"];
}
def ReshapeEmptyBroadcastPatterns : EnzymeHLOPatternOp<
    "reshape_empty_broadcast"> {
  let patterns = ["ReshapeEmptyBroadcast"];
}
def ReshapeBroadcastPatterns : EnzymeHLOPatternOp<
    "reshape_broadcast"> {
  let patterns = ["ReshapeBroadcast"];
}
def ApplySliceReshapePadPatterns : EnzymeHLOPatternOp<
    "slice_reshape_pad"> {
  let patterns = ["SliceReshapePad"];
}
def ApplyDotReshapeDotPatterns : EnzymeHLOPatternOp<
    "dot_reshape_dot"> {
  let patterns = ["DotReshapeDot"];
}
def ApplyConcatConstPropPatterns : EnzymeHLOParameterizedPatternOp<
    "concat_const_prop"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(1024)))};
    }
  }];
}
def ApplyScatterConstFoldPatterns : EnzymeHLOParameterizedPatternOp<
    "scatter_const_fold"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(1024)))};
    }
  }];
}
def ApplyDynamicUpdateSliceConstPropPatterns : EnzymeHLOParameterizedPatternOp<
    "dynamic_update_slice_const_prop"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(1024)))};
    }
  }];
}
def ApplyConcatFusePatterns : EnzymeHLOPatternOp<
    "concat_fuse"> {
  let patterns = ["ConcatFuse"];
}
def ApplyPadPadPatterns : EnzymeHLOPatternOp<
    "pad_pad"> {
  let patterns = ["PadPad"];
}
def ApplyRecognizeMultiPadPatterns : EnzymeHLOPatternOp<
    "recognize_multi_pad"> {
  let patterns = ["RecognizeMultiPad"];
}
def ApplyScatterToDynamicUpdateSlicePatterns : EnzymeHLOPatternOp<
    "scatter_to_dynamic_update_slice"> {
  let patterns = ["ScatterToDynamicUpdateSlice"];
}
def ApplyReduceConcatPatterns : EnzymeHLOPatternOp<
    "reduce_concat"> {
  let patterns = ["ReduceConcat"];
}
def ApplyConcatSlicePatterns : EnzymeHLOPatternOp<
    "concat_slice"> {
  let patterns = ["ConcatSlice"];
}
def ApplyConcatSliceStackPatterns : EnzymeHLOPatternOp<
    "concat_slice_stack"> {
  let patterns = ["ConcatSliceStack"];
}
def ApplySliceConcatPatterns : EnzymeHLOPatternOp<
    "slice_concat"> {
  let patterns = ["SliceConcat"];
}
def ApplyTransposeDotReorderPatterns : EnzymeHLOPatternOp<
    "transpose_dot_reorder"> {
  let patterns = ["TransposeDotReorder"];
}
def ApplyTransposeEinsumPatterns : EnzymeHLOPatternOp<
    "transpose_einsum"> {
  let patterns = ["TransposeEinsum"];
}
def ApplyEinsumTransposePatterns : EnzymeHLOPatternOp<
    "einsum_transpose"> {
  let patterns = ["EinsumTranspose"];
}
def ApplyTransposeConvolutionPatterns : EnzymeHLOPatternOp<
    "transpose_convolution"> {
  let patterns = ["TransposeConvolution"];
}
def ApplyConvolutionTransposePatterns : EnzymeHLOPatternOp<
    "convolution_transpose"> {
  let patterns = ["ConvolutionTranspose"];
}
def ApplyDotTransposePatterns : EnzymeHLOPatternOp<
    "dot_transpose"> {
  let patterns = ["DotTranspose"];
}
def ApplyConvertConvertFloatPatterns : EnzymeHLOPatternOp<
    "convert_convert_float"> {
  let patterns = ["ConvertConvertFloat"];
}
def ApplyConvertConvertIntPatterns : EnzymeHLOPatternOp<
    "convert_convert_int"> {
  let patterns = ["ConvertConvertInt"];
}
def ApplyConvertMulConvertPatterns : EnzymeHLOPatternOp<
    "convert_mul_convert"> {
  let patterns = ["ConvertMulConvert"];
}
def ApplyConvertBinopConvertMinPatterns : EnzymeHLOPatternOp<
    "convert_binop_convert_min"> {
  let patterns = ["ConvertBinopConvert<stablehlo::MinOp>"];
}
def ApplyConvertBinopConvertMaxPatterns : EnzymeHLOPatternOp<
    "convert_binop_convert_max"> {
  let patterns = ["ConvertBinopConvert<stablehlo::MaxOp>"];
}
def ApplyNegateReduceWindowSubPatterns : EnzymeHLOPatternOp<
    "negate_reduce_window_sub"> {
  let patterns = ["NegateReduceWindowSub"];
}
def ApplyConcatToPadPatterns : EnzymeHLOPatternOp<
    "concat_to_pad"> {
  let patterns = ["ConcatToPad"];
}
def ApplyConcatAppendingReshapePatterns : EnzymeHLOPatternOp<
    "concat_appending_reshape"> {
  let patterns = ["ConcatAppendingReshape"];
}
def ApplyReshapeIotaPatterns : EnzymeHLOPatternOp<
    "reshape_iota"> {
  let patterns = ["ReshapeIota"];
}
def ApplyFullReduceReshapeOrTransposePatterns : EnzymeHLOPatternOp<
    "full_reduce_reshape_or_transpose"> {
  let patterns = ["FullReduceReshapeOrTranspose"];
}
def ApplySliceTransposePatterns : EnzymeHLOPatternOp<
    "slice_transpose"> {
  let patterns = ["SliceTransposeBase<stablehlo::SliceOp>"];
}
def ApplyDynamicSliceTransposePatterns : EnzymeHLOPatternOp<
    "dynamic_slice_transpose"> {
  let patterns = ["SliceTransposeBase<stablehlo::DynamicSliceOp>"];
}
def ApplySliceTransposeToReshapePatterns : EnzymeHLOPatternOp<
    "slice_transpose_to_reshape"> {
  let patterns = ["SliceTransposeToReshapeBase<stablehlo::SliceOp>"];
}
def ApplyDynamicSliceTransposeToReshapePatterns : EnzymeHLOPatternOp<
    "dynamic_slice_transpose_to_reshape"> {
  let patterns = ["SliceTransposeToReshapeBase<stablehlo::DynamicSliceOp>"];
}
def ApplySliceBroadcastPatterns : EnzymeHLOPatternOp<
    "slice_broadcast"> {
  let patterns = ["SliceBroadcast"];
}
def SliceIota : EnzymeHLOPatternOp<
    "slice_iota"> {
  let patterns = ["SliceIota"];
}
def ApplySliceGatherPatterns : EnzymeHLOPatternOp<
    "slice_gather"> {
  let patterns = ["SliceGather"];
}
def ApplyTransposeGatherPatterns : EnzymeHLOPatternOp<
    "transpose_gather"> {
  let patterns = ["TransposeGather"];
}
def ApplyTransposeLikeBroadcastGatherPatterns : EnzymeHLOPatternOp<
    "transpose_like_broadcast_gather"> {
  let patterns = ["TransposeLikeBroadcastGather"];
}
def ApplyReshapeGatherPatterns : EnzymeHLOPatternOp<
    "reshape_gather"> {
  let patterns = ["ReshapeGather"];
}
def ApplyTransposeScatterPatterns : EnzymeHLOPatternOp<
    "transpose_scatter"> {
  let patterns = ["TransposeScatter"];
}
def ApplyReducePadPatterns : EnzymeHLOPatternOp<
    "reduce_pad"> {
  let patterns = ["ReducePad"];
}
def ApplyBroadcastPadPatterns : EnzymeHLOPatternOp<
    "broadcast_pad"> {
  let patterns = ["BroadcastPad"];
}
def ApplyMulZeroPadPatterns : EnzymeHLOParameterizedPatternOp<
    "mul_zero_pad"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit,
                   DefaultValuedAttr<BoolAttr, "true">:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}
def ApplyDivZeroPadPatterns : EnzymeHLOParameterizedPatternOp<
    "div_zero_pad"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit,
                   DefaultValuedAttr<BoolAttr, "true">:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}
def ApplyTransposePadPatterns : EnzymeHLOPatternOp<
    "transpose_pad"> {
  let patterns = ["TransposePad"];
}
def ApplyReshapePadPatterns : EnzymeHLOPatternOp<
    "reshape_pad"> {
  let patterns = ["ReshapePad"];
}
def ApplyReshapeSelectPatterns : EnzymeHLOPatternOp<
    "reshape_select"> {
  let patterns = ["ReshapeSelect"];
}
def ApplyTransposeConvertPatterns : EnzymeHLOPatternOp<
    "transpose_convert"> {
  let patterns = ["TransposeConvert"];
}
def ApplyEnzymeTransposeToStableHLOPatterns : EnzymeHLOPatternOp<
    "enzyme_transpose_to_stablehlo"> {
  let patterns = ["EnzymeTransposeToStableHLO"];
}

def ApplyTransposeTransposePatterns : EnzymeHLOPatternOp<
    "transpose_transpose"> {
  let patterns = ["TransposeTranspose"];
}
def ApplyBroadcastReducePatterns : EnzymeHLOPatternOp<
    "broadcast_reduce"> {
  let patterns = ["BroadcastReduce"];
}
def ApplySliceDotGeneralPatterns : EnzymeHLOPatternOp<
    "slice_dot_general"> {
  let patterns = ["SliceDotGeneral"];
}
def ApplySliceReshapePatterns : EnzymeHLOPatternOp<
    "slice_reshape"> {
  let patterns = ["SliceReshape"];
}
def ApplyAllFiniteIsFinitePatterns : EnzymeHLOPatternOp<
    "all_finite_is_finite"> {
  let patterns = ["AllFiniteIsFinite"];
}
def ApplyAllFiniteIsInfPatterns : EnzymeHLOPatternOp<
    "all_finite_is_inf"> {
  let patterns = ["AllFiniteIsInf"];
}
def ApplyAllFiniteIsPosInfPatterns : EnzymeHLOPatternOp<
    "all_finite_is_pos_inf"> {
  let patterns = ["AllFiniteIsPosInf"];
}
def ApplyAllFiniteIsNegInfPatterns : EnzymeHLOPatternOp<
    "all_finite_is_neg_inf"> {
  let patterns = ["AllFiniteIsNegInf"];
}

def ApplyConcatReshapeSlicePatterns : EnzymeHLOPatternOp<
    "concat_reshape_slice"> {
  let patterns = ["ConcatReshapeSlice"];
}
def ApplyConcatReshapeBroadcastPatterns : EnzymeHLOPatternOp<
    "concat_reshape_broadcast"> {
  let patterns = ["ConcatReshapeBroadcast"];
}

def ApplyConcatBroadcastSlicePatterns : EnzymeHLOPatternOp<
    "concat_broadcast_slice"> {
  let patterns = ["ConcatBroadcastSlice"];
}

def ApplyConcatReshapeReducePatterns : EnzymeHLOPatternOp<
    "concat_reshape_reduce"> {
  let patterns = ["ConcatReshapeReduce"];
}

def ApplyConcatElementwisePatterns : EnzymeHLOPatternOp<
    "concat_elementwise"> {
  let patterns = ["ConcatElementwise"];
}
def ApplyConcatElementwiseSlicePatterns : EnzymeHLOPatternOp<
    "concat_elementwise_slice"> {
  let patterns = ["ConcatElementwiseSlice"];
}

def ApplyConcatReshapeElementwisePatterns : EnzymeHLOPatternOp<
    "concat_reshape_elementwise"> {
  let patterns = ["ConcatReshapeElementwise"];
}

def ApplyNoNanCompareSimplify : EnzymeHLOParameterizedPatternOp<
    "no_nan_compare_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyNoNanSelfSubSimplify : EnzymeHLOParameterizedPatternOp<
    "no_nan_self_sub_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

// benefit 65k + max_constant_expansion flag
def ApplyNoNanAddSubSimplify : EnzymeHLOParameterizedPatternOp<
    "no_nan_add_sub_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyNoNanMulSimplify : EnzymeHLOParameterizedPatternOp<
    "no_nan_mul_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyNoNanDivSimplify : EnzymeHLOParameterizedPatternOp<
    "no_nan_div_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyNoNanZeroBasePowSimplify : EnzymeHLOParameterizedPatternOp<
    "no_nan_zero_base_pow_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyTransposeSymmetricSimplify : EnzymeHLOPatternOp<
    "transpose_symmetric_simplify"> {
  let patterns = ["TransposeSymmetricSimplify"];
}

def ApplyTransposePartialSymmetrySimplify : EnzymeHLOPatternOp<
    "transpose_partial_symmetry_simplify"> {
  let patterns = ["TransposePartialSymmetrySimplify"];
}

def ApplyFactorScalarsInDotGeneral : EnzymeHLOPatternOp<
    "factor_scalars_in_dot_general"> {
  let patterns = ["FactorScalarsInDotGeneral"];
}

def ApplyTransposeElementwisePatterns : EnzymeHLOParameterizedPatternOp<
    "transpose_elementwise",
    [DeclareOpInterfaceMethods<BlockOrderPatternDescriptorOpInterface>]> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyTransposeLikeBroadcastElementwisePatterns : EnzymeHLOParameterizedPatternOp<
    "transpose_like_broadcast_elementwise"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyConcatPushBinopAddPatterns : EnzymeHLOPatternOp<
    "concat_push_binop_add"> {
  let patterns = ["ConcatPushBinop<stablehlo::AddOp>"];
}
def ApplyConcatPushBinopMulPatterns : EnzymeHLOPatternOp<
    "concat_push_binop_mul"> {
  let patterns = ["ConcatPushBinop<stablehlo::MulOp>"];
}
def ApplyBinBroadcastSplatAddPatterns : EnzymeHLOPatternOp<
    "bin_broadcast_splat_add"> {
  let patterns = ["BinBroadcastSplat<stablehlo::AddOp>"];
}
def ApplyBinBroadcastSplatSubtractPatterns : EnzymeHLOPatternOp<
    "bin_broadcast_splat_subtract"> {
  let patterns = ["BinBroadcastSplat<stablehlo::SubtractOp>"];
}
def ApplyBinBroadcastSplatDivPatterns : EnzymeHLOPatternOp<
    "bin_broadcast_splat_div"> {
  let patterns = ["BinBroadcastSplat<stablehlo::DivOp>"];
}
def ApplyBinBroadcastSplatMulPatterns : EnzymeHLOPatternOp<
    "bin_broadcast_splat_mul"> {
  let patterns = ["BinBroadcastSplat<stablehlo::MulOp>"];
}

def ApplyElementwiseAllTransposeOperandsSimplifyPatterns : EnzymeHLOPatternOp<
    "elementwise_all_transpose_operands_simplify"> {
  let patterns = ["ElementwiseAllTransposeOperandsSimplify"];
}

def ApplyBroadcastingElementwiseAllTransposeOperandsSimplifyPatterns : EnzymeHLOPatternOp<
    "broadcasting_elementwise_all_transpose_operands_simplify"> {
  let patterns = ["BroadcastingElementwiseAllTransposeOperandsSimplify"];
}

def  AssociativeCommonMulOpReorderingPatterns : EnzymeHLOPatternOp<
    "associative_common_mul_op_reordering"> {
  let patterns = ["AssociativeCommonMulOpReordering<stablehlo::AddOp>",
                  "AssociativeCommonMulOpReordering<stablehlo::SubtractOp>"];
}

def ApplyAssociativeBinaryOpReorderingPatterns : EnzymeHLOPatternOp<
    "associative_binary_op_reordering"> {
  let patterns = ["AssociativeBinaryOpReordering"];
}

def ApplyCommonAssociativeCommutativeOpReorderPatterns : EnzymeHLOPatternOp<
    "common_associative_commutative_op_reorder"> {
  let patterns = ["CommonAssociativeCommutativeOpReorder"];
}

def ApplyTransposeElementwiseTransposeAbsPatterns : EnzymeHLOParameterizedPatternOp<
    "transpose_elementwise_transpose"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def TransposeBroadcastInDimToBroadcastInDimPatterns : EnzymeHLOPatternOp<
    "transpose_broadcast_in_dim_to_broadcast_in_dim"> {
  let patterns = ["TransposeBroadcastInDimToBroadcastInDim", "BroadcastInDimTransposeToBroadcastInDim"];
}

def AddPadPadToConcatPatterns : EnzymeHLOPatternOp<
    "add_pad_pad_to_concat"> {
  let patterns = ["AddPadPadToConcat"];
}
def ApplyBinopPadToConcatAddPatterns : EnzymeHLOPatternOp<
    "binop_pad_to_concat_add"> {
  let patterns = ["BinopPadToConcat<stablehlo::AddOp>"];
}
def ApplyBinopPadToConcatMulPatterns : EnzymeHLOParameterizedPatternOp<
    "binop_pad_to_concat_mul"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit,
                   DefaultValuedAttr<BoolAttr, "true">:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}
def ApplyBinopConstPadAddPatterns : EnzymeHLOPatternOp<
    "binop_const_pad_add"> {
  let patterns = ["BinopConstPad<stablehlo::AddOp>"];
}
def ApplyBinopConstPadSubtractPatterns : EnzymeHLOPatternOp<
    "binop_const_pad_subtract"> {
  let patterns = ["BinopConstPad<stablehlo::SubtractOp>"];
}
def ApplyBinopConstPadMulPatterns : EnzymeHLOPatternOp<
    "binop_const_pad_mul"> {
  let patterns = ["BinopConstPad<stablehlo::MulOp>"];
}
def ApplyBinopConstPadDivPatterns : EnzymeHLOPatternOp<
    "binop_const_pad_div"> {
  let patterns = ["BinopConstPad<stablehlo::DivOp>"];
}
def ApplyBinopBinopPadPadAddPatterns : EnzymeHLOPatternOp<
    "binop_binop_pad_pad_add"> {
  let patterns = ["BinopBinopPadPad<stablehlo::AddOp>"];
}
def ApplyBinopBinopPadPadMulPatterns : EnzymeHLOPatternOp<
    "binop_binop_pad_pad_mul"> {
  let patterns = ["BinopBinopPadPad<stablehlo::MulOp>"];
}
def ApplyBinopPadPadAddPatterns : EnzymeHLOPatternOp<
    "binop_pad_pad_add"> {
  let patterns = ["BinopPadPad<stablehlo::AddOp>"];
}
def ApplyBinopPadPadSubtractPatterns : EnzymeHLOPatternOp<
    "binop_pad_pad_subtract"> {
  let patterns = ["BinopPadPad<stablehlo::SubtractOp>"];
}
def ApplyBinopPadPadMulPatterns : EnzymeHLOPatternOp<
    "binop_pad_pad_mul"> {
  let patterns = ["BinopPadPad<stablehlo::MulOp>"];
}
def ApplyBinopPadPadDivPatterns : EnzymeHLOPatternOp<
    "binop_pad_pad_div"> {
  let patterns = ["BinopPadPad<stablehlo::DivOp>"];
}
def ApplyBinopPadPadMinPatterns : EnzymeHLOPatternOp<
    "binop_pad_pad_min"> {
  let patterns = ["BinopPadPad<stablehlo::MinOp>"];
}
def ApplyBinopPadPadMaxPatterns : EnzymeHLOPatternOp<
    "binop_pad_pad_max"> {
  let patterns = ["BinopPadPad<stablehlo::MaxOp>"];
}
def ApplyBinopConstSimplify : EnzymeHLOPatternOp<
    "binop_const_simplify"> {
  let patterns = [
    "MulDivConst", "MulMulConst", "DivMulConst", "DivDivConst",
    "AddSubConst", "AddAddConst", "SubAddConst", "SubSubConst"
  ];
}

def ApplyBitcastConvertCancellation : EnzymeHLOPatternOp<
    "bitcast_convert_cancellation"> {
  let patterns = [
    "BitcastConvertCancellation",
    "BitcastConvertUnsignedOpSimplify<stablehlo::DivOp>",
    "BitcastConvertUnsignedOpSimplify<stablehlo::RemOp>",
    "BitcastConvertUnsignedOpSimplify<stablehlo::MaxOp>",
    "BitcastConvertUnsignedOpSimplify<stablehlo::MinOp>"
  ];
}
def ApplyBitcastConvertSimplify : EnzymeHLOPatternOp<
    "bitcast_convert_simplify"> {
  let patterns = ["BitcastConvertSimplify"];
}
def ApplyBitcastConvertConstProp : EnzymeHLOOptionalParameterPatternOp<
    "bitcast_convert_const_prop"> {
  let patterns = ["BitcastConvertConstProp"];
}
def ApplyUnaryPadPushConvertPatterns : EnzymeHLOPatternOp<
    "unary_pad_push_convert"> {
  let patterns = ["UnaryPadPush<stablehlo::ConvertOp>"];
}
def ApplyUnaryPadPushTanhPatterns : EnzymeHLOPatternOp<
    "unary_pad_push_tanh"> {
  let patterns = ["UnaryPadPush<stablehlo::TanhOp>"];
}
def ApplyUnaryPadPushExpPatterns : EnzymeHLOPatternOp<
    "unary_pad_push_exp"> {
  let patterns = ["UnaryPadPush<stablehlo::ExpOp>"];
}
def ApplyUnaryPadPushExp2Patterns : EnzymeHLOPatternOp<
    "unary_pad_push_exp2"> {
  let patterns = ["UnaryPadPush<stablehlo::Exp2Op>"];
}
def ApplyCSEIotaPatterns : EnzymeHLOPatternOp<
    "cse_iota"> {
  let patterns = ["CSEIota"];
}
def ApplyCSEBroadcastInDimPatterns : EnzymeHLOPatternOp<
    "cse_broadcast_in_dim"> {
  let patterns = ["CSE<stablehlo::BroadcastInDimOp>"];
}
def ApplyCSESlicePatterns : EnzymeHLOPatternOp<
    "cse_slice"> {
  let patterns = ["CSE<stablehlo::SliceOp>"];
}
def ApplyCSETransposePatterns : EnzymeHLOPatternOp<
    "cse_transpose"> {
  let patterns = ["CSE<stablehlo::TransposeOp>"];
}
def ApplyCSEConvertPatterns : EnzymeHLOPatternOp<
    "cse_convert"> {
  let patterns = ["CSE<stablehlo::ConvertOp>"];
}
def ApplyCSEPadPatterns : EnzymeHLOPatternOp<
    "cse_pad"> {
  let patterns = ["CSE<stablehlo::PadOp>"];
}
def ApplyCSEDotGeneralPatterns : EnzymeHLOPatternOp<
    "cse_dot_general"> {
  let patterns = ["CSE<stablehlo::DotGeneralOp>"];
}
def ApplyCSEReshapePatterns : EnzymeHLOPatternOp<
    "cse_reshape"> {
  let patterns = ["CSE<stablehlo::ReshapeOp>"];
}
def ApplyCSEMulPatterns : EnzymeHLOPatternOp<
    "cse_mul"> {
  let patterns = ["CSE<stablehlo::MulOp>"];
}
def ApplyCSEDivPatterns : EnzymeHLOPatternOp<
    "cse_div"> {
  let patterns = ["CSE<stablehlo::DivOp>"];
}
def ApplyCSEAddPatterns : EnzymeHLOPatternOp<
    "cse_add"> {
  let patterns = ["CSE<stablehlo::AddOp>"];
}
def ApplyCSESubtractPatterns : EnzymeHLOPatternOp<
    "cse_subtract"> {
  let patterns = ["CSE<stablehlo::SubtractOp>"];
}
def ApplyCSEPowPatterns : EnzymeHLOPatternOp<
    "cse_pow"> {
  let patterns = ["CSE<stablehlo::PowOp>"];
}
def ApplyCSEMinPatterns : EnzymeHLOPatternOp<
    "cse_min"> {
  let patterns = ["CSE<stablehlo::MinOp>"];
}
def ApplyCSEMaxPatterns : EnzymeHLOPatternOp<
    "cse_max"> {
  let patterns = ["CSE<stablehlo::MaxOp>"];
}
def ApplyCSENegPatterns : EnzymeHLOPatternOp<
    "cse_neg"> {
  let patterns = ["CSE<stablehlo::NegOp>"];
}
def ApplyCSEAbsPatterns : EnzymeHLOPatternOp<
    "cse_abs"> {
  let patterns = ["CSE<stablehlo::AbsOp>"];
}
def ApplyCseBatchNormTrainingPatterns : EnzymeHLOPatternOp<
    "cse_batch_norm_training"> {
  let patterns = ["CSE<stablehlo::BatchNormTrainingOp>"];
}
def ApplyCseBatchNormInferencePatterns : EnzymeHLOPatternOp<
    "cse_batch_norm_inference"> {
  let patterns = ["CSE<stablehlo::BatchNormInferenceOp>"];
}
def ApplyCseBatchNormGradPatterns : EnzymeHLOPatternOp<
    "cse_batch_norm_grad"> {
  let patterns = ["CSE<stablehlo::BatchNormGradOp>"];
}
def ApplyCseExpPatterns : EnzymeHLOPatternOp<
    "cse_exp"> {
  let patterns = ["CSE<stablehlo::ExpOp>"];
}
def ApplyCseExpm1Patterns : EnzymeHLOPatternOp<
    "cse_expm1"> {
  let patterns = ["CSE<stablehlo::Expm1Op>"];
}
def ApplyCseExp2Patterns : EnzymeHLOPatternOp<
    "cse_exp2"> {
  let patterns = ["CSE<stablehlo::Exp2Op>"];
}
def ApplyCseLogPatterns : EnzymeHLOPatternOp<
    "cse_log"> {
  let patterns = ["CSE<stablehlo::LogOp>"];
}
def ApplyCseLog1pPatterns : EnzymeHLOPatternOp<
    "cse_log1p"> {
  let patterns = ["CSE<stablehlo::Log1pOp>"];
}
def ApplyCseLog2Patterns : EnzymeHLOPatternOp<
    "cse_log2"> {
  let patterns = ["CSE<stablehlo::Log2Op>"];
}
def ApplyCseTanhPatterns : EnzymeHLOPatternOp<
    "cse_tanh"> {
  let patterns = ["CSE<stablehlo::TanhOp>"];
}
def ApplyCseLogisticPatterns : EnzymeHLOPatternOp<
    "cse_logistic"> {
  let patterns = ["CSE<stablehlo::LogisticOp>"];
}
def ApplyCseSqrtPatterns : EnzymeHLOPatternOp<
    "cse_sqrt"> {
  let patterns = ["CSE<stablehlo::SqrtOp>"];
}
def ApplyCseRsqrtPatterns : EnzymeHLOPatternOp<
    "cse_rsqrt"> {
  let patterns = ["CSE<stablehlo::RsqrtOp>"];
}
def ApplyCseCbrtPatterns : EnzymeHLOPatternOp<
    "cse_cbrt"> {
  let patterns = ["CSE<stablehlo::CbrtOp>"];
}
def ApplyCseSinePatterns : EnzymeHLOPatternOp<
    "cse_sine"> {
  let patterns = ["CSE<stablehlo::SineOp>"];
}
def ApplyCseCosinePatterns : EnzymeHLOPatternOp<
    "cse_cosine"> {
  let patterns = ["CSE<stablehlo::CosineOp>"];
}
def ApplyCseAtan2Patterns : EnzymeHLOPatternOp<
    "cse_atan2"> {
  let patterns = ["CSE<stablehlo::Atan2Op>"];
}
def ApplyCseFloorPatterns : EnzymeHLOPatternOp<
    "cse_floor"> {
  let patterns = ["CSE<stablehlo::FloorOp>"];
}
def ApplyCseCeilPatterns : EnzymeHLOPatternOp<
    "cse_ceil"> {
  let patterns = ["CSE<stablehlo::CeilOp>"];
}
def ApplyCseRoundPatterns : EnzymeHLOPatternOp<
    "cse_round"> {
  let patterns = ["CSE<stablehlo::RoundOp>"];
}
def ApplyCseSignPatterns : EnzymeHLOPatternOp<
    "cse_sign"> {
  let patterns = ["CSE<stablehlo::SignOp>"];
}
def ApplyCseIsFinitePatterns : EnzymeHLOPatternOp<
    "cse_is_finite"> {
  let patterns = ["CSE<stablehlo::IsFiniteOp>"];
}
def ApplyCseClampPatterns : EnzymeHLOPatternOp<
    "cse_clamp"> {
  let patterns = ["CSE<stablehlo::ClampOp>"];
}
def ApplyCseRemainderPatterns : EnzymeHLOPatternOp<
    "cse_remainder"> {
  let patterns = ["CSE<stablehlo::RemOp>"];
}
def ApplyCseAndPatterns : EnzymeHLOPatternOp<
    "cse_and"> {
  let patterns = ["CSE<stablehlo::AndOp>"];
}
def ApplyCseOrPatterns : EnzymeHLOPatternOp<
    "cse_or"> {
  let patterns = ["CSE<stablehlo::OrOp>"];
}
def ApplyCseXorPatterns : EnzymeHLOPatternOp<
    "cse_xor"> {
  let patterns = ["CSE<stablehlo::XorOp>"];
}
def ApplyCseConvolutionPatterns : EnzymeHLOPatternOp<
    "cse_convolution"> {
  let patterns = ["CSE<stablehlo::ConvolutionOp>"];
}
def ApplyCseFftPatterns : EnzymeHLOPatternOp<
    "cse_fft"> {
  let patterns = ["CSE<stablehlo::FftOp>"];
}
def ApplyCseDynamicSlicePatterns : EnzymeHLOPatternOp<
    "cse_dynamic_slice"> {
  let patterns = ["CSE<stablehlo::DynamicSliceOp>"];
}
def ApplyCseDynamicUpdateSlicePatterns : EnzymeHLOPatternOp<
    "cse_dynamic_update_slice"> {
  let patterns = ["CSE<stablehlo::DynamicUpdateSliceOp>"];
}
def ApplyCseReversePatterns : EnzymeHLOPatternOp<
    "cse_reverse"> {
  let patterns = ["CSE<stablehlo::ReverseOp>"];
}

def ApplyCSEUpdateWithoutCornersPatterns : EnzymeHLOPatternOp<
    "cse_updatewithoutcorners"> {
  let patterns = ["CSE<enzymexla::UpdateWithoutCornersOp>"];
}

def ApplyCSEWrapPatterns : EnzymeHLOPatternOp<
    "cse_wrap"> {
  let patterns = ["CSE<enzymexla::WrapOp>"];
}
def ApplyCSERotatePatterns : EnzymeHLOPatternOp<
    "cse_rotate"> {
  let patterns = ["CSE<enzymexla::RotateOp>"];
}
def ApplyCSEExtendPatterns : EnzymeHLOPatternOp<
    "cse_extend"> {
  let patterns = ["CSE<enzymexla::ExtendOp>"];
}

def ApplyCSEGatherPatterns : EnzymeHLOPatternOp<
    "cse_gather"> {
  let patterns = ["CSE<stablehlo::GatherOp>"];
}
def ApplyCSEScatterPatterns : EnzymeHLOPatternOp<
    "cse_scatter"> {
  let patterns = ["CSE<stablehlo::ScatterOp>"];
}
def ApplyCSEReducePatterns : EnzymeHLOPatternOp<
    "cse_reduce"> {
  let patterns = ["CSE<stablehlo::ReduceOp>"];
}
def ApplyCSEReduceTransposedPatterns : EnzymeHLOPatternOp<
    "cse_reduce_transposed"> {
  let patterns = ["CSEReduceTransposed"];
}
def ApplyConcatViewCSEPatterns : EnzymeHLOPatternOp<
    "concat_view_cse"> {
  let patterns = ["ConcatViewCSE"];
}
def ApplyCSEDotGeneralTransposedPatterns : EnzymeHLOPatternOp<
    "cse_dot_general_transposed"> {
  let patterns = ["CSEDotGeneralTransposed"];
}
def ApplyCSEComparePatterns : EnzymeHLOPatternOp<
    "cse_compare"> {
  let patterns = ["CSE<stablehlo::CompareOp>"];
}
def ApplyCSESelectPatterns : EnzymeHLOPatternOp<
    "cse_select"> {
  let patterns = ["CSE<stablehlo::SelectOp>"];
}

def ApplyCSERealPatterns : EnzymeHLOPatternOp<
    "cse_real"> {
  let patterns = ["CSE<stablehlo::RealOp>"];
}

def ApplyCSEImagPatterns : EnzymeHLOPatternOp<
    "cse_imag"> {
  let patterns = ["CSE<stablehlo::ImagOp>"];
}

def ApplyCSEConjPatterns : EnzymeHLOPatternOp<
    "cse_conj"> {
  let patterns = ["CSE<chlo::ConjOp>"];
}

def ApplyNoNanCompareAbs : EnzymeHLOParameterizedPatternOp<
    "no_nan_compare_abs"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyAbsOfExpSimplify : EnzymeHLOParameterizedPatternOp<
    "abs_of_exp_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def CompareMul : EnzymeHLOPatternOp<
    "compare_mul"> {
  let patterns = ["CompareMul"];
}

def CompareConvert : EnzymeHLOPatternOp<
    "compare_convert"> {
  let patterns = ["CompareConvert"];
}

def AddSelects : EnzymeHLOPatternOp<
    "add_selects"> {
  let patterns = ["AddSelects"];
}

def CompareOpCanonPatterns : EnzymeHLOPatternOp<
    "compare_op_canon"> {
  let patterns = ["CompareOpCanon"];
}

def CompareBoolConstPatterns : EnzymeHLOPatternOp<
    "compare_bool_const"> {
  let patterns = ["CompareBoolConst"];
}

def CompareExtPatterns : EnzymeHLOPatternOp<
    "compare_ext"> {
  let patterns = ["CompareExt"];
}

def BroadcastInDimOpCanonPatterns : EnzymeHLOPatternOp<
    "broadcast_in_dim_op_canon"> {
  let patterns = ["BroadcastInDimOpCanon"];
}

def ConvertOpCanonPatterns : EnzymeHLOPatternOp<
    "convert_op_canon"> {
  let patterns = ["ConvertOpCanon"];
}

def DynamicBroadcastInDimOpNotActuallyDunamicPatterns : EnzymeHLOPatternOp<
    "dynamic_broadcast_in_dim_op_not_actually_dynamic"> {
  let patterns = ["DynamicBroadcastInDimOpNotActuallyDynamic"];
}

def ChainedDynamicBroadcastInDimCanonicalizationPatterns : EnzymeHLOPatternOp<
    "chained_dynamic_broadcast_in_dim_canonicalization"> {
  let patterns = ["ChainedDynamicBroadcastInDimCanonicalization"];
}

def DynamicBroadcastInDimAlDimsNonExpandingPatterns : EnzymeHLOPatternOp<
    "dynamic_broadcast_in_dim_all_dims_non_expanding"> {
  let patterns = ["DynamicBroadcastInDimAllDimsNonExpanding"];
}

def NoopReduceOpCanonPatterns : EnzymeHLOPatternOp<
    "noop_reduce_op_canon"> {
  let patterns = ["NoopReduceOpCanon"];
}

def ReduceConstPropPatterns : EnzymeHLOPatternOp<
    "reduce_const_prop"> {
  let patterns = ["ReduceConstProp"];
}

def NoopReduceWindowOpCanonPatterns : EnzymeHLOPatternOp<
    "noop_reduce_window_op_canon"> {
  let patterns = ["NoopReduceWindowOpCanon"];
}

def EmptyReduceOpCanonPatterns : EnzymeHLOPatternOp<
    "empty_reduce_op_canon"> {
  let patterns = ["EmptyReduceOpCanon"];
}

def DynamicReshapeOpCanonPatterns : EnzymeHLOPatternOp<
    "dynamic_reshape_op_canon"> {
  let patterns = ["DynamicReshapeOpCanon"];
}

def GetTupleElementOpCanonPatterns : EnzymeHLOPatternOp<
    "get_tuple_element_op_canon"> {
  let patterns = ["GetTupleElementOpCanon"];
}

def RealOpCanonPatterns : EnzymeHLOPatternOp<
    "real_op_canon"> {
  let patterns = ["RealOpCanon"];
}

def ImagOpCanonPatterns : EnzymeHLOPatternOp<
    "imag_op_canon"> {
  let patterns = ["ImagOpCanon"];
}

def RealOfExpSimplifyPatterns : EnzymeHLOPatternOp<
    "real_of_exp_simplify"> {
  let patterns = ["RealOfExpSimplify"];
}

def ImagOfExpSimplifyPatterns : EnzymeHLOPatternOp<
    "imag_of_exp_simplify"> {
  let patterns = ["ImagOfExpSimplify"];
}

def ConjComplexNegatePatterns : EnzymeHLOPatternOp<
    "conj_complex_negate"> {
  let patterns = ["ConjComplexNegate"];
}

def NegateImagConjPatterns : EnzymeHLOPatternOp<
    "negate_imag_conj"> {
  let patterns = ["NegateImagConj"];
}

def ParitySimplifyPatterns : EnzymeHLOPatternOp<
    "parity_simplify"> {
  let patterns = [
    "ParitySimplify<stablehlo::AbsOp, Parity::Even>",
    "ParitySimplify<stablehlo::CosineOp, Parity::Even>",
    "ParitySimplify<stablehlo::SineOp, Parity::Odd>",
    "ParitySimplify<stablehlo::TanOp, Parity::Odd>",
    "ParitySimplify<stablehlo::TanhOp, Parity::Odd>",
    "ParitySimplify<stablehlo::CbrtOp, Parity::Odd>",
    "ParitySimplify<stablehlo::SignOp, Parity::Odd>",
    "ParitySimplify<stablehlo::RealOp, Parity::Odd>",
    "ParitySimplify<stablehlo::ImagOp, Parity::Odd, ParityComplexImagGuard>",
    "ParitySimplify<chlo::CoshOp, Parity::Even>",
    "ParitySimplify<chlo::SinhOp, Parity::Odd>",
    "ParitySimplify<chlo::AsinOp, Parity::Odd>",
    "ParitySimplify<chlo::AsinhOp, Parity::Odd>",
    "ParitySimplify<chlo::AtanOp, Parity::Odd>",
    "ParitySimplify<chlo::AtanhOp, Parity::Odd>",
    "ParitySimplify<chlo::ConjOp, Parity::Odd>",
    "ParitySimplify<chlo::ErfOp, Parity::Odd>",
    "ParitySimplify<chlo::ErfInvOp, Parity::Odd>"
  ];
}

def GetDimensionSizeOpCanonPatterns : EnzymeHLOPatternOp<
    "get_dimension_size_op_canon"> {
  let patterns = ["GetDimensionSizeOpCanon"];
}

def GatherOpCanonPatterns : EnzymeHLOPatternOp<
    "gather_op_canon"> {
  let patterns = ["GatherOpCanon"];
}

def ApplyGatherIndexRunsToSlicesPatterns : EnzymeHLOPatternOp<
    "gather_index_runs_to_slices"> {
  let patterns = ["GatherIndexRunsToSlices"];
}

def ApplyScatterIndexRunsToDynamicUpdateSlicesPatterns : EnzymeHLOPatternOp<
    "scatter_index_runs_to_dynamic_update_slices"> {
  let patterns = ["ScatterIndexRunsToDynamicUpdateSlices"];
}

def ScatterOpCanonPatterns : EnzymeHLOPatternOp<
    "scatter_op_canon"> {
  let patterns = ["ScatterOpCanon"];
}

def ReshapeOpCanonPatterns : EnzymeHLOPatternOp<
    "reshape_op_canon"> {
  let patterns = ["ReshapeOpCanon"];
}

def MergeConsecutiveReshapesPatterns : EnzymeHLOPatternOp<
    "merge_consecutive_reshapes"> {
  let patterns = ["MergeConsecutiveReshapes"];
}

def TransposeIsReshapePatterns : EnzymeHLOPatternOp<
    "transpose_is_reshape"> {
  let patterns = ["TransposeIsReshape"];
}

def IfRemoveUnused : EnzymeHLOPatternOp<
    "if_remove_unused"> {
  let patterns = ["IfRemoveUnused"];
}

def CaseRemoveUnused : EnzymeHLOPatternOp<
    "case_remove_unused"> {
  let patterns = ["CaseRemoveUnused"];
}

def IfInline : EnzymeHLOPatternOp<
    "if_inline"> {
  let patterns = ["IfInline"];
}

def IfToSelect : EnzymeHLOPatternOp<
    "if_to_select"> {
  let patterns = ["IfToSelect"];
}

def IfPredPropagation : EnzymeHLOPatternOp<
    "if_pred_propagation"> {
  let patterns = ["IfPredPropagation"];
}

def ApplyTransposeReversePatterns : EnzymeHLOPatternOp<
    "transpose_reverse"> {
  let patterns = ["TransposeReverse"];
}

def ApplyReverseTransposePatterns : EnzymeHLOPatternOp<
    "reverse_transpose"> {
  let patterns = ["ReverseTranspose"];
}

// benefit 65k + max_constant_expansion flag
def ApplyWhileSimplifyPatterns : EnzymeHLOParameterizedPatternOp<
    "while_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(false)))};
    }
  }];
}

def ApplyWhileLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "while_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(false)))};
    }
  }];
}

def ApplyLoopUnswitchPatterns : EnzymeHLOParameterizedPatternOp<
    "loop_unswitch"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(10)))};
    }
  }];
}

def ApplySliceLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "slice_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyDotGeneralLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "dot_general_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyReverseLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "reverse_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyReduceLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "reduce_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyReduceWindowLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "reduce_window_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyDUSLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "dus_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyPadLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "pad_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyElementwiseLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "elementwise_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyConcatenateLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "concatenate_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyBroadcastInDimLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "broadcastindim_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyReshapeLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "reshape_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyTransposeLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "transpose_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyConvolutionLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "convolution_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyDynamicSliceLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "dynamic_slice_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyGatherLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "gather_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyScatterLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "scatter_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyIotaLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "iota_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyRotateLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "rotate_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyWrapLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "wrap_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyExtendLICMPatterns : EnzymeHLOParameterizedPatternOp<
    "extend_licm"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def SelectCompIotaConstSimplify : EnzymeHLOPatternOp<
    "select_comp_iota_const_simplify"> {
  let patterns = ["SelectCompIotaConstSimplify"];
}

def SelectCompIotaConstToDUS : EnzymeHLOPatternOp<
    "select_comp_iota_to_dus"> {
  let patterns = ["SelectCompIotaConstToDUS"];
}

def SelectPadToDUS : EnzymeHLOPatternOp<
    "select_pad_to_dus"> {
  let patterns = ["SelectPadToDUS"];
}

def SelectToLogical : EnzymeHLOPatternOp<
    "select_to_logical"> {
  let patterns = ["SelectToLogical"];
}

def SelectCompareToMinMax : EnzymeHLOPatternOp<
    "select_compare_to_minmax"> {
  let patterns = ["SelectCompareToMinMax"];
}

def SelectSelectSameCond : EnzymeHLOPatternOp<
    "select_select_same_cond"> {
  let patterns = ["SelectSelectSameCond"];
}

def SelectSelectNegCond : EnzymeHLOPatternOp<
    "select_select_neg_cond"> {
  let patterns = ["SelectSelectNegCond"];
}

def AndPadPad : EnzymeHLOPatternOp<
    "and_pad_pad"> {
  let patterns = ["AndPadPad"];
}

def SelectOpUsedWithinIf : EnzymeHLOPatternOp<
    "select_op_used_within_if"> {
  let patterns = ["SelectOpUsedWithinIf"];
}

def ZeroExtentTensorCanonPatterns : EnzymeHLOPatternOp<
    "zero_extent_tensor_canon"> {
  let patterns = ["ZeroExtentTensorCanon"];
}

def ReorderElementwiseAndShapeOpPatterns : EnzymeHLOPatternOp<
    "reorder_elementwise_and_shape_op"> {
  let patterns = ["ReorderElementwiseAndShapeOp"];
}

def ReorderElementwiseAndTransposePatterns : EnzymeHLOPatternOp<
    "reorder_elementwise_and_transpose"> {
  let patterns = ["ReorderElementwiseAndTranspose"];
}

def TransposeSimplifyPatterns : EnzymeHLOPatternOp<
    "transpose_simplify"> {
  let patterns = ["TransposeSimplify"];
}

def ApplyDotGeneralSimplify : EnzymeHLOParameterizedPatternOp<
    "dot_general_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def BroadcastReshapePatterns : EnzymeHLOPatternOp<
    "broadcast_reshape"> {
  let patterns = ["BroadcastReshape"];
}

def ConcatPadPatterns : EnzymeHLOPatternOp<
    "concat_pad"> {
  let patterns = ["ConcatPad"];
}

def ApplyCSEConcatenatePatterns : EnzymeHLOPatternOp<
    "cse_concatenate"> {
  let patterns = ["CSE<stablehlo::ConcatenateOp>"];
}
def ApplySliceReshapeConcatPatterns : EnzymeHLOPatternOp<
    "slice_reshape_concat"> {
  let patterns = ["SliceReshapeConcat"];
}
def ApplySliceReshapeConcatWindowPatterns : EnzymeHLOPatternOp<
    "slice_reshape_concat_window"> {
  let patterns = ["SliceReshapeConcatWindow"];
}
def ApplySliceReshapeElementwisePatterns : EnzymeHLOPatternOp<
    "slice_reshape_elementwise"> {
  let patterns = ["SliceReshapeElementwise"];
}
def ApplySliceReshapeTransposePatterns : EnzymeHLOPatternOp<
    "slice_reshape_transpose"> {
  let patterns = ["SliceReshapeTranspose"];
}
def ApplySliceReshapeDotGeneralPatterns : EnzymeHLOPatternOp<
    "slice_reshape_dot_general"> {
  let patterns = ["SliceReshapeDotGeneral"];
}
def ApplySliceReshapeSlicePatterns : EnzymeHLOPatternOp<
    "slice_reshape_slice"> {
  let patterns = ["SliceReshapeSlice"];
}
def ApplyDynamicSliceReshapeDynamicSlicePatterns : EnzymeHLOPatternOp<
    "dynamic_slice_reshape_dynamic_slice"> {
  let patterns = ["DynamicSliceReshapeDynamicSlice"];
}
def ApplySliceReshapeDynamicSlicePatterns : EnzymeHLOPatternOp<
    "slice_reshape_dynamic_slice"> {
  let patterns = ["SliceReshapeDynamicSlice"];
}
def ApplyDynamicSliceReshapeSlicePatterns : EnzymeHLOPatternOp<
    "dynamic_slice_reshape_slice"> {
  let patterns = ["DynamicSliceReshapeSlice"];
}
def ApplyDynamicSliceDynamicSlicePatterns : EnzymeHLOPatternOp<
    "dynamic_slice_dynamic_slice"> {
  let patterns = ["DynamicSliceDynamicSlice"];
}
def ApplyDynamicSliceSlicePatterns : EnzymeHLOPatternOp<
    "dynamic_slice_slice"> {
  let patterns = ["DynamicSliceSlice"];
}
def ApplySliceDynamicSlicePatterns : EnzymeHLOPatternOp<
    "slice_dynamic_slice"> {
  let patterns = ["SliceDynamicSlice"];
}
def ConcatToBroadcastPatterns : EnzymeHLOPatternOp<
    "concat_to_broadcast"> {
  let patterns = ["ConcatToBroadcast"];
}
def ApplyConcatPeriodicPatterns : EnzymeHLOPatternOp<
    "concat_periodic"> {
  let patterns = ["ConcatPeriodic"];
}
def ConcatSlicesToReversePatterns : EnzymeHLOPatternOp<
    "concat_slices_to_reverse"> {
  let patterns = ["ConcatSlicesToReverse"];
}
def DotReshapePadPatterns : EnzymeHLOPatternOp<
    "dot_reshape_pad"> {
  let patterns = ["DotReshapePad"];
}
def ZeroProductReshapePadPatterns : EnzymeHLOPatternOp<
    "zero_product_reshape_pad"> {
  let patterns = ["ZeroProductReshapePad"];
}
def PadReshapePadPatterns : EnzymeHLOPatternOp<
    "pad_reshape_pad"> {
  let patterns = ["PadReshapePad"];
}
def BinopConstReshapePadPatterns : EnzymeHLOPatternOp<
    "binop_const_reshape_pad"> {
  let patterns = ["BinopConstReshapePad"];
}
def ApplyShiftRightLogicalSimplifyPatterns : EnzymeHLOPatternOp<
    "shift_right_logical_simplify"> {
  let patterns = ["ShiftRightLogicalSimplify"];
}
def WhileDeadResultPatterns : EnzymeHLOPatternOp<
    "while_deadresult"> {
  let patterns = ["WhileDeadResults"];
}
def WhileDuplicateCarriedPatterns : EnzymeHLOPatternOp<
    "while_duplicate_carried"> {
  let patterns = ["WhileDuplicateCarried"];
}
def ApplyRemSimplifyPatterns : EnzymeHLOPatternOp<
    "rem_simplify"> {
  let patterns = ["RemSimplify"];
}
def ApplyConstPropThroughBarrierPatterns : EnzymeHLOPatternOp<
    "const_prop_through_barrier"> {
  let patterns = ["ConstPropThroughBarrier"];
}
def DynamicGatherOpIsNotDynamicPatterns : EnzymeHLOPatternOp<
    "dynamic_gather_op_is_not_dynamic"> {
  let patterns = ["DynamicGatherOpIsNotDynamic"];
}

def DivideSqrtToMultiplyRsqrtPatterns : EnzymeHLOPatternOp<
    "divide_sqrt_to_multiply_rsqrt"> {
  let patterns = ["DivideSqrtToMultiplyRsqrt"];
}

def CompareSelectSimplifyPatterns : EnzymeHLOPatternOp<
    "compare_select_simplify"> {
  let patterns = ["CompareSelectSimplify"];
}

def NotSelectSimplifyPatterns : EnzymeHLOPatternOp<
    "not_select_simplify"> {
  let patterns = ["NotSelectSimplify"];
}

def ApplyCommonCompareExpressionRewrite : EnzymeHLOParameterizedPatternOp<
    "common_compare_expression_rewrite",
    [DeclareOpInterfaceMethods<BlockOrderPatternDescriptorOpInterface>]> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyScatterUpdateComputationConstPropPatterns : EnzymeHLOPatternOp<
    "scatter_update_computation_const_prop"> {
  let patterns = ["ScatterUpdateComputationConstProp"];
}

def ApplyScatterMaskedIndexSlicePatterns : EnzymeHLOPatternOp<
    "scatter_masked_index_slice"> {
  let patterns = ["ScatterMaskedIndexSlice"];
}

def ApplyScatterMaskedIndexSimplifyPatterns : EnzymeHLOPatternOp<
    "scatter_masked_index_simplify"> {
  let patterns = ["ScatterMaskedIndexSimplify"];
}

def ApplyScatterIndicesAreUniquePatterns : EnzymeHLOPatternOp<
    "scatter_indices_are_unique"> {
  let patterns = ["ScatterIndicesAreUnique"];
}

def ApplyScatterOutOfBoundsNoopPatterns : EnzymeHLOPatternOp<
    "scatter_out_of_bounds_noop"> {
  let patterns = ["ScatterOutOfBoundsNoop"];
}

def ApplyGatherOfMaskedScatterPatterns : EnzymeHLOPatternOp<
    "gather_of_masked_scatter"> {
  let patterns = ["GatherOfMaskedScatter"];
}

def ApplyGatherOfBroadcastBatchingDimsPatterns : EnzymeHLOPatternOp<
    "gather_of_broadcast_batching_dims"> {
  let patterns = ["GatherOfBroadcastBatchingDims"];
}

def ApplyGatherOfBroadcastIndexedDimsPatterns : EnzymeHLOPatternOp<
    "gather_of_broadcast_indexed_dims"> {
  let patterns = ["GatherOfBroadcastIndexedDims"];
}

def ApplyReduceTransposeSimplifyPatterns : EnzymeHLOPatternOp<
    "reduce_transpose_simplify"> {
  let patterns = ["ReduceTransposeSimplify"];
}

def ApplyWhileScatterAccumulatorNoAddPatterns : EnzymeHLOPatternOp<
    "while_scatter_accumulator_no_add"> {
  let patterns = ["WhileScatterAccumulatorNoAdd"];
}

def CompareIotaConstSimplifyPatterns : EnzymeHLOPatternOp<
  "compare_iota_const_simplify"
> {
  let patterns = ["CompareIotaConstSimplify"];
}

def ConvertIotaSimplifyPatterns : EnzymeHLOPatternOp<"convert_iota_simplify"> {
  let patterns = ["ConvertIotaSimplify"];
}

def MinMaxIotaConstSimplifyPatterns : EnzymeHLOPatternOp<
  "min_max_iota_const_simplify"
> {
  let patterns = ["MinMaxIotaConstSimplify<stablehlo::MaxOp>", "MinMaxIotaConstSimplify<stablehlo::MinOp>"];
}

def ClampIotaConstSimplifyPatterns : EnzymeHLOPatternOp<
  "clamp_iota_const_simplify"
> {
  let patterns = ["ClampIotaConstSimplify"];
}

def ReduceMinMaxIotaLikePatterns : EnzymeHLOPatternOp<
  "reduce_min_max_iota_like"
> {
  let patterns = ["ReduceMinMaxIotaLike"];
}

def SelectSelectCommonBranchPatterns : EnzymeHLOPatternOp<
  "select_select_common_branch"
> {
  let patterns = ["SelectSelectCommonBranch"];
}

def SelectKnownPredicateOperandPatterns : EnzymeHLOPatternOp<
  "select_known_predicate_operand"
> {
  let patterns = ["SelectKnownPredicateOperand"];
}

def CompareNegateConstSimplifyPatterns : EnzymeHLOPatternOp<
  "compare_negate_const_simplify"
> {
  let patterns = ["CompareNegateConstSimplify"];
}

def CompareSubtractConstSimplifyPatterns : EnzymeHLOPatternOp<
  "compare_subtract_const_simplify"
> {
  let patterns = ["CompareSubtractConstSimplify"];
}

def BroadcastIotaSimplifyPatterns : EnzymeHLOPatternOp<
  "broadcast_iota_simplify"
> {
  let patterns = ["BroadcastIotaSimplify"];
}

def BroadcastIotaPatterns : EnzymeHLOPatternOp<
  "broadcast_iota"
> {
  let patterns = ["BroadcastIota"];
}

def DUSDUSPatterns : EnzymeHLOPatternOp<
  "dus_dus"
> {
  let patterns = ["DUSDUS"];
}

def DUSDUSConcatPatterns : EnzymeHLOPatternOp<
  "dus_dus_concat"
> {
  let patterns = ["DUSDUSConcat"];
}

def TransposeDUSPatterns : EnzymeHLOPatternOp<
  "transpose_dus"
> {
  let patterns = ["TransposeDUS"];
}

def WhileOpInductionReplacementPatterns : EnzymeHLOPatternOp<
  "while_op_induction_replacement"
> {
  let patterns = ["WhileOpInductionReplacement"];
}

def ParallelWhileToBatchedScatterPatterns : EnzymeHLOPatternOp<
  "parallel_while_to_batched_scatter"
> {
  let patterns = ["ParallelWhileToBatchedScatter"];
}

def TransposeWhilePatterns : EnzymeHLOPatternOp<
  "transpose_while"
> {
  let patterns = ["TransposeWhile"];
}

def TransposeSlicePatterns : EnzymeHLOPatternOp<
  "transpose_slice"
> {
  let patterns = ["TransposeSliceBase<stablehlo::SliceOp>"];
}

def TransposeDynamicSlicePatterns : EnzymeHLOPatternOp<
  "transpose_dynamic_slice"
> {
  let patterns = ["TransposeSliceBase<stablehlo::DynamicSliceOp>"];
}

def TransposeLikeBroadcastSlicePatterns : EnzymeHLOPatternOp<
  "transpose_like_broadcast_slice"
> {
  let patterns = ["TransposeLikeBroadcastSliceBase<stablehlo::SliceOp>"];
}

def TransposeLikeBroadcastDynamicSlicePatterns : EnzymeHLOPatternOp<
  "transpose_like_broadcast_dynamic_slice"
> {
  let patterns = ["TransposeLikeBroadcastSliceBase<stablehlo::DynamicSliceOp>"];
}

def TransposeReshapeToBroadcastPatterns : EnzymeHLOPatternOp<
  "transpose_reshape_to_broadcast"
> {
  let patterns = ["TransposeReshapeToBroadcast"];
}

def ReshapeTransposeToBroadcastPatterns : EnzymeHLOPatternOp<
  "reshape_transpose_to_broadcast"
> {
  let patterns = ["ReshapeTransposeToBroadcast"];
}

def ReshapeTransposeToTransposePatterns : EnzymeHLOPatternOp<
  "reshape_transpose_to_transpose"
> {
  let patterns = ["ReshapeTransposeToTranspose"];
}

def TransposeConcatPatterns : EnzymeHLOPatternOp<
  "transpose_concat"
> {
  let patterns = ["TransposeConcat"];
}

def TransposeLikeBroadcastConcatPatterns
    : EnzymeHLOPatternOp<"transpose_like_broadcast_concat"> {
  let patterns = ["TransposeLikeBroadcastConcat"];
}

def TransposeIotaPatterns : EnzymeHLOPatternOp<
  "transpose_iota"
> {
  let patterns = ["TransposeIota"];
}

def TransposeReduceWindowPatterns : EnzymeHLOPatternOp<
  "transpose_reduce_window"
> {
  let patterns = ["TransposeReduceWindow"];
}

def SliceReduceWindowPatterns : EnzymeHLOPatternOp<
  "slice_reduce_window"
> {
  let patterns = ["SliceReduceWindow"];
}

def TransposeReducePatterns : EnzymeHLOPatternOp<
  "transpose_reduce"
> {
  let patterns = ["TransposeReduce"];
}

def SliceReducePatterns : EnzymeHLOPatternOp<"slice_reduce"> {
  let patterns = ["SliceReduce"];
}

def ConcatReducePatterns : EnzymeHLOPatternOp<"concat_reduce"> {
  let patterns = ["ConcatReduce"];
}

def ConcatDotGeneralPatterns : EnzymeHLOPatternOp<"concat_dot_general"> {
  let patterns = ["ConcatDotGeneral"];
}

def BroadcastInDimIsReshapePatterns : EnzymeHLOPatternOp<
  "broadcastindim_is_reshape"
> {
  let patterns = ["BroadcastInDimIsReshape"];
}

def ApplyReshapeDUSPatterns : EnzymeHLOPatternOp<
    "reshape_dus"> {
  let patterns = ["ReshapeDUS"];
}

def ApplyDUSReshapePatterns : EnzymeHLOPatternOp<
    "dus_reshape"> {
  let patterns = ["DUSReshape"];
}

def ApplyReshapeSlicePatterns : EnzymeHLOParameterizedPatternOp<
    "reshape_slice"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyReshapeDynamicSlicePatterns : EnzymeHLOParameterizedPatternOp<
    "reshape_dynamic_slice"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyReshapeElementwisePatterns : EnzymeHLOParameterizedPatternOp<
    "reshape_elementwise"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyReshapeElementwiseOnlyFusiblePatterns : EnzymeHLOParameterizedPatternOp<
    "reshape_elementwise_only_fusible"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ReshapeOfConcatPatterns : EnzymeHLOPatternOp<
  "reshape_concat"
> {
  let patterns = ["ReshapeOfConcatToConcatOfReshape"];
}

def ReshapeReduceWindowPatterns : EnzymeHLOPatternOp<
  "reshape_reduce_window"
> {
  let patterns = ["ReshapeReduceWindow"];
}

def WhileDUS : EnzymeHLOPatternOp<
    "while_dus"> {
  let patterns = ["WhileDUS"];
}

def WhileUpdateWithoutCorners : EnzymeHLOPatternOp<
    "while_updatewithoutcorners"> {
  let patterns = ["WhileUpdateWithoutCorners"];
}

def DUSSliceSimplify : EnzymeHLOPatternOp<
    "dus_slice_simplify"> {
  let patterns = ["DUSSliceSimplify"];
}

def WhileConcat : EnzymeHLOPatternOp<
    "while_concat"> {
  let patterns = ["WhileConcat"];
}

def WhileWrap : EnzymeHLOPatternOp<
    "while_wrap"> {
  let patterns = ["WhileWrap<enzymexla::WrapOp>"];
}

def WhileExtend : EnzymeHLOPatternOp<
    "while_extend"> {
  let patterns = ["WhileWrap<enzymexla::ExtendOp>"];
}

def DUSToI32 : EnzymeHLOPatternOp<
    "dus_to_i32"> {
  let patterns = ["DUSToI32"];
}

def DUSToConcat : EnzymeHLOPatternOp<
    "dus_to_concat"> {
  let patterns = ["DUSToConcat"];
}

def DUSDUSToDUSExtend : EnzymeHLOPatternOp<
    "dusdus_to_dusextend"> {
  let patterns = ["DUSDUSToDUSExtend"];
}

def DUSDUSToDUSPad : EnzymeHLOPatternOp<
    "dusdus_to_duspad"> {
  let patterns = ["DUSDUSToDUSPad"];
}

def DUSConcat : EnzymeHLOPatternOp<
    "dus_concat"> {
  let patterns = ["DUSConcat"];
}

def DUSPad : EnzymeHLOPatternOp<
    "dus_pad"> {
  let patterns = ["DUSPad"];
}

def SliceDUSToConcat : EnzymeHLOPatternOp<
    "slice_dus_to_concat"> {
  let patterns = ["SliceDUSToConcat"];
}

def ConcatConcatToDUS : EnzymeHLOPatternOp<
    "concat_concat_to_dus"> {
  let patterns = ["ConcatConcatToDUS"];
}

def WhileInductionReduction : EnzymeHLOPatternOp<
    "while_induction_reduction"> {
  let patterns = ["WhileInductionReduction"];
}

def WhileSliceElementwiseCarry : EnzymeHLOPatternOp<
    "while_slice_elementwise_carry"> {
  let patterns = ["WhileSliceElementwiseCarry"];
}

def SinkDUS : EnzymeHLOPatternOp<
    "sink_dus"> {
  let patterns = ["SinkDUS"];
}

def HoistSlice : EnzymeHLOPatternOp<
    "hoist_slice"> {
  let patterns = ["HoistSlice"];
}

def WhileRepeatedInductionReduction : EnzymeHLOPatternOp<
    "while_repeated_induction_reduction"> {
  let patterns = ["WhileRepeatedInductionReduction"];
}

def WhilePadInductionReduction : EnzymeHLOPatternOp<
    "while_pad_induction_reduction"> {
  let patterns = ["WhilePadInductionReduction"];
}

def SliceIf : EnzymeHLOPatternOp<
    "slice_if"> {
  let patterns = ["SliceIf"];
}

def ConstPadConcatToConcat : EnzymeHLOPatternOp<
    "const_pad_concat_to_concat"> {
  let patterns = ["ConstPadConcatToConcat"];
}

def PadConcatToConcatPad : EnzymeHLOPatternOp<
    "pad_concat_to_concat_pad"> {
  let patterns = ["PadConcatToConcatPad"];
}

def SliceSelectToSelectSlice : EnzymeHLOPatternOp<
    "slice_select_to_select_slice"> {
  let patterns = ["SliceSelect"];
}

def TransposeSelect : EnzymeHLOPatternOp<
    "transpose_select"> {
  let patterns = ["TransposeSelect"];
}

def ApplySumToConvPatterns : EnzymeHLOParameterizedPatternOp<
    "sum_to_conv"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter,
                       OptionalAttr<I64Attr>:$precision);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(false)))};
    }
  }];
}

def ApplyXOrSimplifyPatterns : EnzymeHLOPatternOp<
    "xor_simplify"> {
  let patterns = ["XorSimplify"];
}

def SumToReduceWindow : EnzymeHLOPatternOp<
    "sum_to_reducewindow"> {
  let patterns = ["SumToReduceWindow<stablehlo::AddOp>", "SumToReduceWindow<stablehlo::SubtractOp>"];
}

// TODO: better naming for parameters requires a static interface for
// constructing them in search.

// benefit 65k + max_constant_expansion flag
def ApplyIotaSimplifyPatterns : EnzymeHLOParameterizedPatternOp<
    "iota_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(1024)))};
    }
  }];
}
def ApplyRecognizeFromConstantPatterns : EnzymeHLOParameterizedPatternOp<
    "recognize_from_constant"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(1024)))};
    }
  }];
}
def ApplyBroadcastInDimSimplifyPatterns : EnzymeHLOParameterizedPatternOp<
    "broadcast_in_dim_simplify"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(1024)))};
    }
  }];
}
def SelectOpCanonPatterns : EnzymeHLOParameterizedPatternOp<
    "select_op_canon"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(1024)))};
    }
  }];
}
def ConcatenateOpCanonPatterns : EnzymeHLOParameterizedPatternOp<
    "concatenate_op_canon"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(1024)))};
    }
  }];
}

def ApplyPadDotGeneralPatterns : EnzymeHLOParameterizedPatternOp<
    "pad_dot_general"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "`postPad` `=` $parameter prop-dict attr-dict";
  // TODO: the following can be automated by tablegen or some sort of
  // lighter-weight introspection of searchable attributes.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter", builder.getI64IntegerAttr(0))),
              builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter", builder.getI64IntegerAttr(1)))};
    }
  }];
}

def GroupCommsConcat : EnzymeHLOPatternOp<
    "group_comms_concat"> {
  let patterns = ["GroupComms<stablehlo::ConcatenateOp>"];
}

def GroupCommsDUS : EnzymeHLOPatternOp<
    "group_comms_dus"> {
  let patterns = ["GroupComms<stablehlo::DynamicUpdateSliceOp>"];
}

def GroupCommsSlice : EnzymeHLOPatternOp<
    "group_comms_slice"> {
  let patterns = ["GroupComms<stablehlo::SliceOp>"];
}

def GroupCommsReshape : EnzymeHLOPatternOp<
    "group_comms_reshape"> {
  let patterns = ["GroupComms<stablehlo::ReshapeOp>"];
}

def GroupCommsRotate : EnzymeHLOPatternOp<
    "group_comms_rotate"> {
  let patterns = ["GroupComms<enzymexla::RotateOp>"];
}

def GroupCommsWrap : EnzymeHLOPatternOp<
    "group_comms_wrap"> {
  let patterns = ["GroupComms<enzymexla::WrapOp>"];
}

def GroupCommsExtend : EnzymeHLOPatternOp<
    "group_comms_extend"> {
  let patterns = ["GroupComms<enzymexla::ExtendOp>"];
}

def GroupCommsTranspose : EnzymeHLOPatternOp<
    "group_comms_transpose"> {
  let patterns = ["GroupComms<stablehlo::TransposeOp>"];
}

def LowerCommRegion : EnzymeHLOPatternOp<
    "lower_comm_region"> {
  let patterns = ["LowerCommRegion"];
}

def RecognizeUpdateWithoutCorners : EnzymeHLOPatternOp<
    "recognize_updatewithoutcorners"> {
  let patterns = ["RecognizeUpdateWithoutCorners"];
}

def RecognizeRotate : EnzymeHLOPatternOp<
    "recognize_rotate"> {
  let patterns = ["RecognizeRotate"];
}

def LowerUpdateWithoutCorners : EnzymeHLOPatternOp<
    "lower_updatewithoutcorners"> {
  let patterns = ["LowerUpdateWithoutCorners"];
}

def LowerRotate : EnzymeHLOPatternOp<
    "lower_rotate"> {
  let patterns = ["LowerRotate"];
}

def LowerPiecewiseSelect : EnzymeHLOPatternOp<
    "lower_piecewise_select"> {
  let patterns = ["LowerPiecewiseSelect"];
}

def RecognizeWrap : EnzymeHLOPatternOp<
    "recognize_wrap"> {
  let patterns = ["RecognizeWrap"];
}

def LowerWrap : EnzymeHLOPatternOp<
    "lower_wrap"> {
  let patterns = ["LowerWrap"];
}

def RecognizeExtend : EnzymeHLOPatternOp<
    "recognize_extend"> {
  let patterns = ["RecognizeExtend"];
}

def ExtendSplat : EnzymeHLOPatternOp<
  "extend_splat"> {
  let patterns = ["ExtendSplat"];
}

def ExtendUnaryElementwise : EnzymeHLOParameterizedPatternOp<
  "extend_unary_elementwise"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ExtendElementwise : EnzymeHLOPatternOp<
  "extend_elementwise"> {
  let patterns = ["ExtendElementwise<stablehlo::AddOp>",
                  "ExtendElementwise<stablehlo::SubtractOp>",
                  "ExtendElementwise<stablehlo::MulOp>",
                  "ExtendElementwise<stablehlo::DivOp>"];
}

def WrapUnaryElementwise : EnzymeHLOParameterizedPatternOp<
  "wrap_unary_elementwise"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def WrapElementwise : EnzymeHLOPatternOp<
  "wrap_elementwise"> {
  let patterns = ["WrapElementwise<stablehlo::AddOp>",
                  "WrapElementwise<stablehlo::SubtractOp>",
                  "WrapElementwise<stablehlo::MulOp>",
                  "WrapElementwise<stablehlo::DivOp>"];
}

def SliceInternal : EnzymeHLOPatternOp<
  "slice_internal"> {
  let patterns = ["SliceInternal"];
}

def SimplifyExtend : EnzymeHLOPatternOp<
  "simplify_extend"> {
  let patterns = ["SimplifyBoundary<enzymexla::ExtendOp>"];
}

def SimplifyWrap : EnzymeHLOPatternOp<
  "simplify_wrap"> {
  let patterns = ["SimplifyBoundary<enzymexla::WrapOp>"];
}

def SimplifyRotate : EnzymeHLOPatternOp<
  "simplify_rotate"> {
  let patterns = ["SimplifyBoundary<enzymexla::RotateOp>"];
}

def ApplySimplifyUpdateWithoutCornersPatterns : EnzymeHLOPatternOp<
  "simplify_updatewithoutcorners"> {
  let patterns = ["SimplifyUpdateWithoutCorners"];
}

def ExtendPad : EnzymeHLOPatternOp<
  "extend_pad"> {
  let patterns = ["ExtendPad"];
}

def ExtendToBroadcast : EnzymeHLOPatternOp<
  "extend_to_broadcast"> {
  let patterns = ["ExtendToBroadcast"];
}

def WrapToBroadcast : EnzymeHLOPatternOp<
  "wrap_to_broadcast"> {
  let patterns = ["WrapToBroadcast"];
}

def SliceExtend : EnzymeHLOPatternOp<
  "slice_extend"> {
  let patterns = ["SliceExtend"];
}

def SliceRotate : EnzymeHLOPatternOp<
  "slice_rotate"> {
  let patterns = ["SliceRotate"];
}

def SliceWrap : EnzymeHLOPatternOp<
  "slice_wrap"> {
  let patterns = ["SliceWrap"];
}

def ReuseWrap : EnzymeHLOPatternOp<
  "reuse_wrap"> {
  let patterns = ["ReuseWrap"];
}

def ShrinkWrap : EnzymeHLOPatternOp<
  "shrink_wrap"> {
  let patterns = ["ShrinkWrap"];
}

def ShrinkExtend : EnzymeHLOPatternOp<
  "shrink_extend"> {
  let patterns = ["ShrinkExtend"];
}

def WrapSlicesToRotate : EnzymeHLOPatternOp<
  "wrap_slices_to_rotate"> {
  let patterns = ["WrapSlicesToRotate"];
}

def ReshapeWrap : EnzymeHLOPatternOp<
    "reshape_wrap"> {
  let patterns = ["ReshapeWrap"];
}

def ReshapeExtend : EnzymeHLOPatternOp<
    "reshape_extend"> {
  let patterns = ["ReshapeExtend"];
}

def ReshapeRotate : EnzymeHLOPatternOp<
    "reshape_rotate"> {
  let patterns = ["ReshapeRotate"];
}

def TransposeWrap : EnzymeHLOPatternOp<
    "transpose_wrap"> {
  let patterns = ["TransposeWrap"];
}

def TransposeExtend : EnzymeHLOPatternOp<
    "transpose_extend"> {
  let patterns = ["TransposeExtend"];
}

def TransposeRotate : EnzymeHLOPatternOp<
    "transpose_rotate"> {
  let patterns = ["TransposeRotate"];
}

def RecognizeMultiSlice : EnzymeHLOPatternOp<
    "recognize_multislice"> {
  let patterns = ["RecognizeMultiSlice"];
}

def RecognizeMultiPad : EnzymeHLOPatternOp<
    "recognize_multipad"> {
  let patterns = ["RecognizeMultiPad"];
}

def ReduceUnusedMultiSlice : EnzymeHLOPatternOp<
    "reduce_unused_multislice"> {
  let patterns = ["ReduceUnusedMultiSlice"];
}

def LowerMultiSlice : EnzymeHLOPatternOp<
    "lower_multislice"> {
  let patterns = ["LowerMultiSlice"];
}

def LowerMultiPad : EnzymeHLOPatternOp<
    "lower_multipad"> {
  let patterns = ["LowerMultiPad"];
}

def RecognizeMultiRotate : EnzymeHLOPatternOp<
    "recognize_multirotate"> {
  let patterns = ["RecognizeMultiRotate"];
}

def LowerMultiRotate : EnzymeHLOPatternOp<
    "lower_multirotate"> {
  let patterns = ["LowerMultiRotate"];
}

def ReduceUnusedMultiRotate : EnzymeHLOPatternOp<
    "reduce_unused_multirotate"> {
  let patterns = ["ReduceUnusedMultiRotate"];
}

def UseMultiRotateNeutralResult : EnzymeHLOPatternOp<
    "use_multirotate_neutral_result"> {
  let patterns = ["UseMultiRotateNeutralResult"];
}

def SelectPad : EnzymeHLOPatternOp<
    "select_pad"> {
  let patterns = ["SelectPad"];
}

def LowerExtend : EnzymeHLOPatternOp<
    "lower_extend"> {
  let patterns = ["LowerExtend"];
}

def ConcatMultiPad : EnzymeHLOPatternOp<
    "concat_multipad"> {
  let patterns = ["ConcatMultiPad"];
}

def ConcatWrap : EnzymeHLOPatternOp<
    "concat_wrap"> {
  let patterns = ["ConcatWrap"];
}

def ConcatRotate : EnzymeHLOPatternOp<"concat_rotate"> {
  let patterns = ["ConcatRotate"];
}

def WidenWrap : EnzymeHLOPatternOp<
    "widen_wrap"> {
  let patterns = ["WidenWrap"];
}

def WidenExtend : EnzymeHLOPatternOp<
    "widen_extend"> {
  let patterns = ["WidenExtend"];
}

def ConcatConcatAxisSwap : EnzymeHLOPatternOp<
    "concat_concat_axis_swap"> {
  let patterns = ["ConcatConcatAxisSwap"];
}

def RotatePad : EnzymeHLOPatternOp<
    "rotate_pad"> {
  let patterns = ["RotatePad"];
}

def RotateRotate : EnzymeHLOPatternOp<"rotate_rotate"> {
  let patterns = ["RotateRotate"];
}

def ConcatToOneDimDUS : EnzymeHLOPatternOp<
    "concat_to_onedim_dus"> {
  let patterns = ["ConcatToOneDimDUS"];
}

def ConcatToOneDimDUSSlice : EnzymeHLOPatternOp<
    "concat_to_onedim_dusslice"> {
  let patterns = ["ConcatToOneDimDUSSlice"];
}

def ConcatReshapeToOneDimDUS : EnzymeHLOPatternOp<
    "concatreshape_to_onedim_dus"> {
  let patterns = ["ConcatReshapeToOneDimDUS"];
}

def ReshapeToBroadcast : EnzymeHLOPatternOp<
    "reshape_to_broadcast"> {
  let patterns = ["ReshapeToBroadcast"];
}

def SpeculateIfPadToSelect : EnzymeHLOPatternOp<
    "speculate_if_pad_to_select"> {
  let patterns = ["SpeculateIfPadToSelect"];
}

def CompareCleanup : EnzymeHLOPatternOp<
    "compare_cleanup"> {
  let patterns = ["CompareCleanup"];
}

def BroadcastCompare : EnzymeHLOPatternOp<
    "broadcast_compare"> {
  let patterns = ["BroadcastCompare"];
}

def ApplyNotCompare : EnzymeHLOParameterizedPatternOp<
    "not_compare"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ReshuffleAndsCompares : EnzymeHLOPatternOp<
    "reshuffle_ands_compares"> {
  let patterns = ["ReshuffleAndsCompares"];
}

def ElementwiseReshapeLike : EnzymeHLOPatternOp<
    "elementwise_reshape_like"> {
  let patterns = ["ElementwiseReshapeLike"];
}

def TransposeAllUsersSlice : EnzymeHLOPatternOp<
    "transpose_all_users_slice"> {
  let patterns = ["TransposeAllUsersSlice"];
}

def ConcatTranspose : EnzymeHLOPatternOp<
  "concat_transpose"> {
  let patterns = ["ConcatTranspose"];
}

def ReduceReduce : EnzymeHLOPatternOp<
  "reduce_reduce"> {
  let patterns = ["ReduceReduce"];
}

def ReduceHalvingReduceWindow : EnzymeHLOPatternOp<
  "reduce_halving_reduce_window"> {
  let patterns = ["ReduceHalvingReduceWindow"];
}

def ConjReal : EnzymeHLOPatternOp<
  "conj_real"> {
  let patterns = ["ConjReal"];
}

def ApplyTransposeBatchNormTrainingPatterns : EnzymeHLOPatternOp<
    "transpose_batch_norm_training"> {
  let patterns = ["TransposeBatchNormTraining"];
}

def ApplyTransposeBatchNormInferencePatterns : EnzymeHLOPatternOp<
    "transpose_batch_norm_inference"> {
  let patterns = ["TransposeBatchNormInference"];
}

def ApplyTransposeBatchNormGradPatterns : EnzymeHLOPatternOp<
    "transpose_batch_norm_grad"> {
  let patterns = ["TransposeBatchNormGrad"];
}

def ApplySelectBroadcastInDimPatterns : EnzymeHLOPatternOp<
    "select_broadcast_in_dim"> {
  let patterns = ["SelectBroadcastInDim"];
}

def ApplyTransposeIfPatterns : EnzymeHLOPatternOp<
    "transpose_if"> {
  let patterns = ["TransposeIf"];
}

def ApplyIfOpLiftCommonOpsPatterns : EnzymeHLOPatternOp<
    "if_op_lift_common_ops"> {
  let patterns = ["IfOpLiftCommonOps"];
}

def ApplyInvolutionNegSimplifyPatterns : EnzymeHLOPatternOp<
    "involution_neg_simplify"> {
  let patterns = ["InvolutionSimplify<stablehlo::NegOp>"];
}

def ApplyInvolutionConjSimplifyPatterns : EnzymeHLOPatternOp<
    "involution_conj_simplify"> {
  let patterns = ["InvolutionSimplify<chlo::ConjOp>"];
}

def ApplyInvolutionNotSimplifyPatterns : EnzymeHLOPatternOp<
    "involution_not_simplify"> {
  let patterns = ["InvolutionSimplify<stablehlo::NotOp>"];
}

def ApplyRealConjSimplifyPatterns : EnzymeHLOPatternOp<
    "real_conj_simplify"> {
  let patterns = ["RealConjSimplify"];
}

def ApplyRealConvertSimplifyPatterns : EnzymeHLOPatternOp<
    "real_convert_simplify"> {
  let patterns = ["RealConvertSimplify"];
}

def ApplyConjComplexSimplifyPatterns : EnzymeHLOPatternOp<
    "conj_complex_simplify"> {
  let patterns = ["ConjComplexSimplify"];
}

// TODO: remove this pattern once we have deleted it from Reactant.
//       ConjReal now performs a detailed analysis that covers this case.
def ApplyConjConvertSimplifyPatterns : EnzymeHLOPatternOp<
    "conj_convert_simplify"> {
  let patterns = ["ConjReal"];
}

def ApplyElementwiseComplexSimplifyPatterns : EnzymeHLOPatternOp<
    "elementwise_complex_simplify"> {
  let patterns = ["ElementwiseComplexSimplify"];
}

def ApplyAddConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "add_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::AddOp, stablehlo::addOp>"];
}
def ApplyAndConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "and_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::AndOp, stablehlo::andOp>"];
}
def ApplyAtan2ConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "atan2_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::Atan2Op, stablehlo::atan2Op>"];
}
def ApplyComplexConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "complex_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::ComplexOp, stablehlo::complexOp>"];
}
def ApplyDivConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "div_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::DivOp, stablehlo::divideOp>"];
}
def ApplyMaxConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "max_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::MaxOp, stablehlo::maxOp>"];
}
def ApplyMinConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "min_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::MinOp, stablehlo::minOp>"];
}
def ApplyMulConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "mul_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::MulOp, stablehlo::multiplyOp>"];
}
def ApplyOrConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "or_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::OrOp, stablehlo::orOp>"];
}
def ApplyPowConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "pow_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::PowOp, stablehlo::powerOp>"];
}
def ApplyRemConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "rem_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::RemOp, stablehlo::remOp>"];
}
def ApplySubConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "sub_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::SubtractOp, stablehlo::subtractOp>"];
}
def ApplyXorConstPropPatterns : EnzymeHLOOptionalParameterPatternOp<
    "xor_const_prop"> {
  let patterns = ["BinaryConstProp<stablehlo::XorOp, stablehlo::xorOp>"];
}

def ApplySplitConvolutionIntoReverseConvolution : EnzymeHLOPatternOp<
  "split_convolution_into_reverse_convolution"> {
  let patterns = [
    "SplitConvolutionIntoReverseConvolution"
  ];
}

def ApplyConvolutionLhsDilationSwap : EnzymeHLOPatternOp<
  "convolution_lhs_dilation_swap"> {
  let patterns = [
    "ConvolutionLhsDilationSwap"
  ];
}

def ApplyScatterMultiplySimplify : EnzymeHLOPatternOp<"scatter_multiply_simplify"> {
  let patterns = [
    "ScatterMultiplySimplify"
  ];
}

def ApplyScatterAddSimplify : EnzymeHLOPatternOp<"scatter_add_simplify"> {
  let patterns = [
    "ScatterAddSimplify"
  ];
}

def ApplyScatterSubSimplify : EnzymeHLOPatternOp<"scatter_sub_simplify"> {
  let patterns = [
    "ScatterSubSimplify"
  ];
}

def ApplyScatterDivSimplify : EnzymeHLOPatternOp<"scatter_div_simplify"> {
  let patterns = [
    "ScatterDivSimplify"
  ];
}

def ApplyGatherConstProp : EnzymeHLOPatternOp<"gather_const_prop"> {
  let patterns = [
    "GatherConstProp"
  ];
}

def ApplyUnaryElementwiseScatterSimplify : EnzymeHLOPatternOp<"unary_elementwise_scatter_simplify"> {
  let patterns = [
    "UnaryElementwiseScatterSimplify"
  ];
}

def ApplyGatherElementwise : EnzymeHLOPatternOp<"gather_elementwise"> {
  let patterns = ["GatherElementwise"];
}
def ApplyElementwiseGather : EnzymeHLOPatternOp<"elementwise_gather"> {
  let patterns = ["ElementwiseGather"];
}

def ApplyChainedMultiplyToPower : EnzymeHLOPatternOp<"chained_multiply_to_power"> {
  let patterns = ["ChainedMultiplyToPower"];
}

def ApplyPowerMultiplyToPower : EnzymeHLOPatternOp<"power_multiply_to_power"> {
  let patterns = ["PowerMultiplyToPower"];
}

def ApplyLogSimplify : EnzymeHLOPatternOp<"log_simplify"> {
  let patterns = ["LogSimplify"];
}

def ApplyLog2Simplify : EnzymeHLOPatternOp<"log2_simplify"> {
  let patterns = ["Log2Simplify"];
}

def ApplyExponentialMinusOneFuse : EnzymeHLOPatternOp<"exponential_minus_one_fuse"> {
  let patterns = ["ExponentialMinusOneFuse", "ExponentialMinusOneAddFuse"];
}

def ApplyNegMulConstSimplify : EnzymeHLOPatternOp<"neg_mul_const_simplify"> {
  let patterns = ["NegMulConstSimplify"];
}

def ApplyNegDivConstSimplify : EnzymeHLOPatternOp<"neg_div_const_simplify"> {
  let patterns = ["NegDivConstSimplify"];
}

def ApplyNegatedConstantMulFactoring : EnzymeHLOPatternOp<"negated_constant_mul_factoring"> {
  let patterns = ["NegatedConstantMulFactoring<stablehlo::AddOp>",
                  "NegatedConstantMulFactoring<stablehlo::SubtractOp>"];
}

def ApplyReshapeDeletionsBroadcastInDimSimplify : EnzymeHLOPatternOp<"reshape_deletions_broadcast_in_dim_simplify"> {
  let patterns = ["ReshapeDeletionsBroadcastInDimSimplify"];
}

def ApplyReshapeInsertionsBroadcastInDimSimplify : EnzymeHLOPatternOp<"reshape_insertions_broadcast_in_dim_simplify"> {
  let patterns = ["ReshapeInsertionsBroadcastInDimSimplify"];
}

def ApplyFftSimplify : EnzymeHLOPatternOp<"fft_simplify"> {
  let patterns = ["FftSimplify"];
}

def ApplyTransposeFFT : EnzymeHLOPatternOp<"transpose_fft"> {
  let patterns = ["TransposeFFT"];
}

def ApplyTransposeReshapePatterns : EnzymeHLOPatternOp<"transpose_reshape"> {
  let patterns = ["TransposeReshape"];
}

def ApplyDotGeneralReshapePatterns : EnzymeHLOPatternOp<"dot_general_reshape"> {
  let patterns = ["DotGeneralReshape"];
}

def ApplyDiagonalTensorDotGeneralRewritePatterns : EnzymeHLOPatternOp<"diagonal_tensor_dot_general_rewrite"> {
  let patterns = ["DiagonalTensorDotGeneralRewrite"];
}

def ApplySelectSimplifyPatterns : EnzymeHLOPatternOp<"select_simplify"> {
  let patterns = ["SelectSimplify"];
}

def ApplyElementwisePadPatterns : EnzymeHLOPatternOp<"elementwise_pad"> {
  let patterns = ["ElementwisePad"];
}

def ApplyConcatenateSubtractToSubtractPadPatterns : EnzymeHLOPatternOp<"concatenate_subtract_to_subtract_pad"> {
  let patterns = ["ConcatenateSubtractToSubtractPad"];
}

def ApplyConcatenateAddToAddPadPatterns : EnzymeHLOPatternOp<"concatenate_add_to_add_pad"> {
  let patterns = ["ConcatenateAddToAddPad"];
}

def ApplyConcatenateBroadcastInDimPatterns : EnzymeHLOPatternOp<"concatenate_broadcast_in_dim"> {
  let patterns = ["ConcatenateBroadcastInDim"];
}

def ApplyElementwiseRotatePatterns : EnzymeHLOPatternOp<"elementwise_rotate"> {
  let patterns = ["ElementwiseRotate"];
}

def ApplyElementwiseWrapPatterns : EnzymeHLOPatternOp<"elementwise_wrap"> {
  let patterns = ["ElementwiseWrap"];
}

def ApplyElementwiseExtendPatterns : EnzymeHLOPatternOp<"elementwise_extend"> {
  let patterns = ["ElementwiseExtend"];
}

def ApplySubtractMultiplyConstToAddMulConstPatterns : EnzymeHLOPatternOp<"subtract_multiply_const_to_add_mul_const"> {
  let patterns = ["SubtractMultiplyConstToAddMulConst"];
}

def ApplyDotGeneralAddDistributiveSimplifyPatterns : EnzymeHLOPatternOp<
    "dot_general_add_distributive_simplify"> {
  let patterns = ["DotGeneralDistributiveSimplify<stablehlo::AddOp>"];
}

def ApplyDotGeneralSubtractDistributiveSimplifyPatterns : EnzymeHLOPatternOp<
    "dot_general_subtract_distributive_simplify"> {
  let patterns = ["DotGeneralDistributiveSimplify<stablehlo::SubtractOp>"];
}

def ApplyTrivialReduceWindowToReduceOpPatterns : EnzymeHLOPatternOp<
    "trivial_reduce_window_to_reduce_op"> {
  let patterns = ["TrivialReduceWindowToReduceOp"];
}

def ApplySelfSubtractToConvolutionLikePatterns : EnzymeHLOParameterizedPatternOp<"self_subtract_to_convolution_like"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter,
                       OptionalAttr<I64Attr>:$precision);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplySelfAddToConvolutionLikePatterns : EnzymeHLOParameterizedPatternOp<"self_add_to_convolution_like"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter,
                       OptionalAttr<I64Attr>:$precision);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplySelfMulToConvolutionLikePatterns : EnzymeHLOParameterizedPatternOp<"self_mul_to_convolution_like"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, BoolAttr:$parameter,
                       OptionalAttr<I64Attr>:$precision);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getBoolAttr(true)))};
    }
  }];
}

def ApplyAddReduceSliceFusionPatterns : EnzymeHLOPatternOp<
    "add_reduce_slice_fusion"> {
  let patterns = ["AddReduceSliceFusion"];
}
def ApplyMulReduceSliceFusionPatterns : EnzymeHLOPatternOp<
    "mul_reduce_slice_fusion"> {
  let patterns = ["MulReduceSliceFusion"];
}
def ApplyMinReduceSliceFusionPatterns : EnzymeHLOPatternOp<
    "min_reduce_slice_fusion"> {
  let patterns = ["MinReduceSliceFusion"];
}
def ApplyMaxReduceSliceFusionPatterns : EnzymeHLOPatternOp<
    "max_reduce_slice_fusion"> {
  let patterns = ["MaxReduceSliceFusion"];
}
def ApplyAndReduceSliceFusionPatterns : EnzymeHLOPatternOp<
    "and_reduce_slice_fusion"> {
  let patterns = ["AndReduceSliceFusion"];
}
def ApplyOrReduceSliceFusionPatterns : EnzymeHLOPatternOp<
    "or_reduce_slice_fusion"> {
  let patterns = ["OrReduceSliceFusion"];
}
def ApplyXorReduceSliceFusionPatterns : EnzymeHLOPatternOp<
    "xor_reduce_slice_fusion"> {
  let patterns = ["XorReduceSliceFusion"];
}

def ApplyConcatInsertDimDotGeneralPatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_dot_general"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::DotGeneralOp>"];
}
def ApplyConcatInsertDimGatherPatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_gather"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::GatherOp>"];
}
def ApplyConcatInsertDimIotaPatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_iota"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::IotaOp>"];
}
def ApplyConcatInsertDimReducePatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_reduce"> {
  let patterns = ["ConcatInsertDimToBatchReduceLike<stablehlo::ReduceOp>"];
}
def ApplyConcatInsertDimSortPatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_sort"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::SortOp>"];
}
def ApplyConcatInsertDimConcatenatePatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_concatenate"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::ConcatenateOp>"];
}
def ApplyConcatInsertDimGetDimensionSizePatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_get_dimension_size"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::GetDimensionSizeOp>"];
}
def ApplyConcatInsertDimReversePatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_reverse"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::ReverseOp>"];
}
def ApplyConcatInsertDimReduceWindowPatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_reduce_window"> {
  let patterns = ["ConcatInsertDimToBatchReduceLike<stablehlo::ReduceWindowOp>"];
}
def ApplyConcatInsertDimConvolutionPatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_convolution"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::ConvolutionOp>"];
}

def ApplyConcatInsertDimScatterPatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_scatter"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::ScatterOp>"];
}

def ApplyConcatInsertDimTriangularSolvePatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_triangular_solve"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::TriangularSolveOp>"];
}
def ApplyConcatInsertDimCholeskyPatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_cholesky"> {
  let patterns = ["ConcatInsertDimToBatch<stablehlo::CholeskyOp>"];
}
def ApplyConcatInsertDimLUPatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_lu"> {
  let patterns = ["ConcatInsertDimToBatch<enzymexla::LUFactorizationOp>"];
}

def ApplyConcatInsertDimElementwisePatterns : EnzymeHLOPatternOp<
    "concat_insert_dim_elementwise"> {
  let patterns = ["ConcatInsertDimElementwiseToBatch"];
}

def ApplyDotGeneralSliceToBatchPatterns : EnzymeHLOPatternOp<
    "dot_general_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::DotGeneralOp>"];
}
def ApplyGatherSliceToBatchPatterns : EnzymeHLOPatternOp<
    "gather_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::GatherOp>"];
}
def ApplyIotaSliceToBatchPatterns : EnzymeHLOPatternOp<
    "iota_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::IotaOp>"];
}
def ApplyReduceSliceToBatchPatterns : EnzymeHLOPatternOp<
    "reduce_slice_to_batch"> {
  let patterns = ["SliceToBatchReduceLike<stablehlo::ReduceOp>"];
}
def ApplySortSliceToBatchPatterns : EnzymeHLOPatternOp<
    "sort_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::SortOp>"];
}
def ApplyScatterSliceToBatchPatterns : EnzymeHLOPatternOp<
    "scatter_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::ScatterOp>"];
}
def ApplyTransposeSliceToBatchPatterns : EnzymeHLOPatternOp<
    "transpose_slice_to_batch"> {
  let patterns = ["SliceToBatchWithReshapeLikeCheck<stablehlo::TransposeOp>"];
}
def ApplyBroadcastInDimSliceToBatchPatterns : EnzymeHLOPatternOp<
    "broadcastindim_slice_to_batch"> {
  let patterns = ["SliceToBatchWithReshapeLikeCheck<stablehlo::BroadcastInDimOp>"];
}
def ApplyConcatenateSliceToBatchPatterns : EnzymeHLOPatternOp<
    "concatenate_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::ConcatenateOp>"];
}
def ApplyGetDimensionSizeSliceToBatchPatterns : EnzymeHLOPatternOp<
    "get_dimension_size_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::GetDimensionSizeOp>"];
}
def ApplyReverseSliceToBatchPatterns : EnzymeHLOPatternOp<
    "reverse_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::ReverseOp>"];
}
def ApplyReduceWindowSliceToBatchPatterns : EnzymeHLOPatternOp<
    "reducewindow_slice_to_batch"> {
  let patterns = ["SliceToBatchReduceLike<stablehlo::ReduceWindowOp>"];
}
def ApplyConvolutionSliceToBatchPatterns : EnzymeHLOPatternOp<
    "convolution_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::ConvolutionOp>"];
}

def ApplyTriangularSolveSliceToBatchPatterns : EnzymeHLOPatternOp<
    "triangular_solve_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::TriangularSolveOp>"];
}
def ApplyCholeskySliceToBatchPatterns : EnzymeHLOPatternOp<
    "cholesky_slice_to_batch"> {
  let patterns = ["SliceToBatch<stablehlo::CholeskyOp>"];
}
def ApplyLUSliceToBatchPatterns : EnzymeHLOPatternOp<
    "lu_slice_to_batch"> {
  let patterns = ["SliceToBatch<enzymexla::LUFactorizationOp>"];
}

def ApplyElementwiseSliceToBatchPatterns : EnzymeHLOPatternOp<
    "elementwise_slice_to_batch"> {
  let patterns = ["SliceToBatchElementwise"];
}

def ApplyCaseToIfPatterns : EnzymeHLOPatternOp<"case_to_if"> {
  let patterns = ["CaseToIf"];
}

def DUSToDynamicPad : EnzymeHLOPatternOp<"dus_to_dynamic_pad"> {
  let patterns = ["DUSToDynamicPad"];
}
def DynamicPadToPad : EnzymeHLOPatternOp<"dynamic_pad_to_pad"> {
  let patterns = ["DynamicPadToPad"];
}

def ApplyClampConstPropPatterns : EnzymeHLOPatternOp<"clamp_const_prop"> {
  let patterns = ["ClampConstProp"];
}

def ApplyFmaConstPropPatterns : EnzymeHLOPatternOp<"fma_const_prop"> {
  let patterns = ["FmaConstProp"];
}

def ApplyRemoveNoOpsFromWhileLoopPatterns : EnzymeHLOPatternOp<
    "remove_no_ops_from_while_loop"> {
  let patterns = ["RemoveNoOpsFromWhileLoop"];
}

def ApplyWhileIsCopySimplifyPatterns : EnzymeHLOPatternOp<
    "while_is_copy_simplify"> {
  let patterns = ["WhileIsCopySimplify"];
}

def ApplySplitVariadicScatterOpPatterns : EnzymeHLOPatternOp<
    "split_variadic_scatter_op"> {
  let patterns = ["SplitVariadicScatterOp"];
}

def ApplyDynamicSliceSimplifyPatterns : EnzymeHLOPatternOp<
    "dynamic_slice_simplify"> {
  let patterns = ["DynamicSliceSimplify"];
}

def ApplyGreedyWhileLoopBatchFissionPatterns : EnzymeHLOPatternOp<
    "greedy_while_loop_batch_fission"> {
  let patterns = ["GreedyWhileLoopBatchFission"];
}

def ApplyRemoveLoopCarriedDependenciesFromWhileLoadOperationsPatterns : EnzymeHLOPatternOp<
    "remove_loop_carried_dependencies_from_while_load_operations"> {
  let patterns = ["RemoveLoopCarriedDependenciesFromWhileLoadOperations"];
}

def EnzymeHLOUnroll : EnzymeHLOParameterizedPatternOp<
    "enzyme_hlo_unroll"> {
  let arguments = (ins OptionalAttr<I64Attr>:$benefit, I64Attr:$parameter);
  let assemblyFormat = "prop-dict attr-dict";
  // TODO: this should be made better searchable.
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::DictionaryAttr>
    static getPossibleAttrCombinations(::mlir::Builder &builder) {
      return {builder.getDictionaryAttr(
                  builder.getNamedAttr("parameter",
                                       builder.getI64IntegerAttr(1024)))};
    }
  }];
}

def ApplyReduceMulToDotGeneralPatterns : EnzymeHLOOptionalParameterPatternOp<
    "reduce_mul_to_dot_general"> {
  let patterns = ["ReduceMulToDotGeneral"];
}
def ApplyAddTermsToReducePatterns : EnzymeHLOPatternOp<
    "add_terms_to_reduce"> {
  let patterns = ["AddTermsToReduce"];
}
def ApplyDotGeneralNoContractionToMulPatterns : EnzymeHLOPatternOp<
    "dot_general_no_contraction_to_mul"> {
  let patterns = ["DotGeneralNoContractionToMul"];
}
def ApplySplitReduceAddMulToAddDotGeneralPatterns : EnzymeHLOOptionalParameterPatternOp<
    "split_reduce_add_mul_to_add_dot_general"> {
  let patterns = ["SplitReduceAddMulToAddDotGeneral"];
}

def ApplyDotGeneralOnlyDiagonalAccessPatterns : EnzymeHLOPatternOp<
    "dot_general_only_diagonal_access"> {
  let patterns = ["DotGeneralOnlyDiagonalAccess"];
}

def ApplyDivideNegatedOperandsSimplifyPatterns : EnzymeHLOPatternOp<
    "divide_negated_operands_simplify"> {
  let patterns = ["BinaryNegatedOperandsSimplify<stablehlo::DivOp>"];
}

def ApplyMultiplyNegatedOperandsSimplifyPatterns : EnzymeHLOPatternOp<
    "multiply_negated_operands_simplify"> {
  let patterns = ["BinaryNegatedOperandsSimplify<stablehlo::MulOp>"];
}

def ApplyDotGeneralToSyrkPatterns : EnzymeHLOPatternOp<
    "dot_general_to_syrk"> {
  let patterns = ["DotGeneralToSyrk"];
}


def ApplyDotGeneralToSymmPatterns : EnzymeHLOPatternOp<
    "dot_general_to_symm"> {
  let patterns = ["DotGeneralToSymm"];
}
def ApplyTransposeSyrkToSyrkPatterns : EnzymeHLOPatternOp<
    "transpose_syrk_to_syrk"> {
  let patterns = ["TransposeSyrkToSyrk"];
}

def ApplyFuseMulIntoSyrkPatterns : EnzymeHLOPatternOp<
    "fuse_mul_into_syrk"> {
  let patterns = ["FuseMulIntoSyrk"];
}

def ApplyFuseAddIntoSyrkPatterns : EnzymeHLOPatternOp<
    "fuse_add_into_syrk"> {
  let patterns = ["FuseAddIntoSyrk"];
}

def ApplyFuseMulIntoSymmPatterns : EnzymeHLOPatternOp<
    "fuse_mul_into_symm"> {
  let patterns = ["FuseMulIntoSymm"];
}

def ApplyFuseAddIntoSymmPatterns : EnzymeHLOPatternOp<
    "fuse_add_into_symm"> {
  let patterns = ["FuseAddIntoSymm"];
}

def ApplyDotGeneralBroadcastInDimPatterns : EnzymeHLOPatternOp<
    "dot_general_broadcast_in_dim"> {
  let patterns = ["DotGeneralBroadcastInDim"];
}

def ApplyDotGeneralUnbatchBroadcastPatterns : EnzymeHLOPatternOp<
    "dot_general_unbatch_broadcast"> {
  let patterns = ["DotGeneralUnbatchBroadcast"];
}

def ApplyDotGeneralBroadcastInDimSortDimsPatterns : EnzymeHLOPatternOp<
    "dot_general_broadcast_in_dim_sort_dims"> {
  let patterns = ["DotGeneralBroadcastInDimSortDims"];
}

def ApplyDUSDynamicSliceSimplifyPatterns : EnzymeHLOPatternOp<
    "dus_dynamic_slice_simplify"> {
  let patterns = ["DUSDynamicSliceSimplify"];
}

def ApplyDUSDUSSubsumingPatterns : EnzymeHLOPatternOp<
    "dus_dus_subsuming"> {
  let patterns = ["DUSDUSSubsuming"];
}

def ApplyWhileIdempotentDUSPatterns : EnzymeHLOPatternOp<
    "while_idempotent_dus"> {
  let patterns = ["WhileIdempotentDUS"];
}

def ApplyWhileDUSDSSimplifyPatterns : EnzymeHLOPatternOp<
    "while_dus_ds_simplify"> {
  let patterns = ["WhileDUSDSSimplify"];
}

def ApplyWhileDUSDUSSimplifyPatterns : EnzymeHLOPatternOp<
    "while_dus_dus_simplify"> {
  let patterns = ["WhileDUSDUSSimplify"];
}

def ApplyReshapeSliceReshapePatterns : EnzymeHLOPatternOp<
    "reshape_slice_reshape"> {
  let patterns = ["ReshapeSliceReshape"];
}

def ApplySyrkSimplifyOutputUploPatterns : EnzymeHLOPatternOp<
    "syrk_simplify_output_uplo"> {
  let patterns = ["SyrkSimplifyOutputUplo"];
}

def ApplyDotGeneralRemoveBatchDimensionsPatterns : EnzymeHLOPatternOp<
    "dot_general_remove_batch_dimensions"> {
  let patterns = ["DotGeneralRemoveBatchDimensions"];
}

def ApplyDeleteDimsReducePatterns : EnzymeHLOPatternOp<
    "delete_dims_reduce"> {
  let patterns = ["DeleteDimsReduce"];
}

def ApplyReduceDeleteDimsPatterns : EnzymeHLOPatternOp<
    "reduce_delete_dims"> {
  let patterns = ["ReduceDeleteDims"];
}

def ApplyDotGeneralInsertDimContractionSimplificationPatterns : EnzymeHLOPatternOp<
    "dot_general_insert_dim_contraction_simplification"> {
  let patterns = ["DotGeneralInsertDimContractionSimplification"];
}

def ApplyFuseReshapeCollapseOrExpandDimsIntoReducePatterns : EnzymeHLOPatternOp<
    "fuse_reshape_collapse_or_expand_dims_into_reduce"> {
  let patterns = ["FuseReshapeCollapseOrExpandDimsIntoReduce"];
}

def ApplyWhileElementwiseReductionToReducePatterns : EnzymeHLOPatternOp<
    "while_elementwise_reduction_to_reduce"> {
  let patterns = ["WhileElementwiseReductionToReduce"];
}

def ApplyGatherOfScatterSimplifyPatterns : EnzymeHLOPatternOp<
    "gather_of_scatter_simplify"> {
  let patterns = ["GatherOfScatterSimplify"];
}

def ApplyScatterOfGatherIdentityPatterns : EnzymeHLOPatternOp<
    "scatter_of_gather_identity"> {
  let patterns = ["ScatterOfGatherIdentity"];
}

def ApplyDeleteDimsBroadcastPatterns : EnzymeHLOPatternOp<
    "delete_dims_broadcast"> {
  let patterns = ["DeleteDimsBroadcast"];
}

def ApplySplitComplexScatterPatterns: EnzymeHLOPatternOp<
    "split_complex_scatter"> {
  let patterns = ["SplitComplexScatter"];
}

def ApplySplitComplexGatherPatterns: EnzymeHLOPatternOp<
    "split_complex_gather"> {
  let patterns = ["SplitComplexGather"];
}

def ApplyReduceMaxMinMulPositiveScalarPatterns: EnzymeHLOPatternOp<
    "reduce_max_min_mul_positive_scalar"> {
  let patterns = ["ReduceMaxMinMulPositiveScalar"];
}

def ApplyAddComplexSimplifyPatterns: EnzymeHLOPatternOp<
    "add_complex_simplify"> {
  let patterns = ["BinaryOpComplexSimplifyBase<stablehlo::AddOp>"];
}

def ApplySubComplexSimplifyPatterns: EnzymeHLOPatternOp<
    "sub_complex_simplify"> {
  let patterns = ["BinaryOpComplexSimplifyBase<stablehlo::SubtractOp>"];
}

def ApplyScatterOfScatterSimplifyPatterns : EnzymeHLOPatternOp<
    "scatter_of_scatter_simplify"> {
  let patterns = ["ScatterOfScatterSimplify"];
}
