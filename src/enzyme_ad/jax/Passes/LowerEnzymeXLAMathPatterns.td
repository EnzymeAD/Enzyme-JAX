//===- LowerEnzymeXLAMathPatterns.td - EnzymeXLA pass tablegen macros ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "mlir/IR/OpBase.td"
include "mlir/IR/PatternBase.td"
include "stablehlo/dialect/StablehloOps.td"
include "stablehlo/dialect/ChloOps.td"
include "src/enzyme_ad/jax/Dialect/EnzymeXLAOps.td"

def CreateConstOp0 : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), 0.0)">;
def CreateConstOp1 : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), 1.0)">;
def CreatePiOp : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), M_PI)">;
def CreateConstFloatType : NativeCodeCall<"stablehlo::ComparisonTypeAttr::get($_builder.getContext(), stablehlo::ComparisonType::FLOAT)">;
def CreateNanOp : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), std::numeric_limits<double>::quiet_NaN())">;
def CreateInfOp : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), std::numeric_limits<double>::infinity())">;
def CreateHalfOp : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), 0.5)">;
def CreateInvSqrt2Op : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), 1.0 / sqrt(2.0))">;
def CreateSqrt2OverPiOp : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), sqrt(2.0 / M_PI))">;
def CreateSqrt8OverPiOp : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), sqrt(8.0 / M_PI))">;
def CreateGeluCoeffOp : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), 0.044715)">;
// Splat constant of $0's type holding the float attribute $1.
def CreateAttrConstOp : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), $1.getValueAsDouble())">;
def CreateSeluLambdaOp : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), 1.0507009873554805)">;
def CreateSeluAlphaOp : NativeCodeCall<"createConstantOpFromScalar($_builder, $_loc, $0.getType(), 1.6732632423543772)">;

class StableHLO_ComparisonDirectionValue<string enumStr> :
  ConstantAttr<StableHLO_ComparisonDirectionAttr, "::mlir::stablehlo::ComparisonDirection::" # enumStr>;

def ConstDefaultResultAccuracyAttr :
  ConstantAttr<StableHLO_ResultAccuracyAttr, "::mlir::stablehlo::ResultAccuracyMode::DEFAULT">;

def GeluApproximationNONE : ConstantAttr<EnzymeXLA_GeluApproximationAttr, "::mlir::enzymexla::GeluApproximation::NONE">;
def GeluApproximationTANH : ConstantAttr<EnzymeXLA_GeluApproximationAttr, "::mlir::enzymexla::GeluApproximation::TANH">;
def GeluApproximationSIGMOID : ConstantAttr<EnzymeXLA_GeluApproximationAttr, "::mlir::enzymexla::GeluApproximation::SIGMOID">;

def : Pat<(ReluOp:$op $input),
          (StableHLO_MaxOp $input, (CreateConstOp0 $input))>;

// Gelu Approximation: NONE
def : Pat<(GeluOp:$op $x, GeluApproximationNONE),
  (StableHLO_MulOp $x,
    (StableHLO_MulOp
      (CreateHalfOp $op),
      (StableHLO_AddOp
        (CreateConstOp1 $op),
        (CHLO_ErfOp (StableHLO_MulOp $x, (CreateInvSqrt2Op $op)))
      )
    )
  )
>;

// Gelu Approximation: TANH
def : Pat<(GeluOp:$op $x, GeluApproximationTANH),
  (StableHLO_MulOp $x,
    (StableHLO_MulOp
      (CreateHalfOp $op),
      (StableHLO_AddOp
        (CreateConstOp1 $op),
        (StableHLO_TanhOp
          (StableHLO_MulOp
            (CreateSqrt2OverPiOp $op),
            (StableHLO_AddOp
              $x,
              (StableHLO_MulOp
                (CreateGeluCoeffOp $op),
                (StableHLO_MulOp $x, (StableHLO_MulOp $x, $x))
              )
            )
          ),
          ConstDefaultResultAccuracyAttr
        )
      )
    )
  )
>;

// Gelu Approximation: SIGMOID
def : Pat<(GeluOp:$op $x, GeluApproximationSIGMOID),
  (StableHLO_MulOp $x,
    (StableHLO_LogisticOp
      (StableHLO_MulOp
        (CreateSqrt8OverPiOp $op),
        (StableHLO_MulOp
          $x,
          (StableHLO_AddOp
            (CreateConstOp1 $op),
            (StableHLO_MulOp
              (CreateGeluCoeffOp $op),
              (StableHLO_MulOp $x, $x)
            )
          )
        )
      ),
      ConstDefaultResultAccuracyAttr
    )
  )
>;

// Softplus
def : Pat<(SoftplusOp:$op $x),
  (StableHLO_SelectOp
    (StableHLO_CompareOp
      $x, $x,
      StableHLO_ComparisonDirectionValue<"NE">,
      (CreateConstFloatType)
    ),
    $x,
    (StableHLO_AddOp
      (StableHLO_MaxOp $x, (CreateConstOp0 $op)),
      (StableHLO_Log1pOp
        (StableHLO_ExpOp (StableHLO_NegOp (StableHLO_AbsOp $x)), ConstDefaultResultAccuracyAttr),
        ConstDefaultResultAccuracyAttr
      )
    )
  )
>;

def : Pat<(LGammaOp $x), (CHLO_LgammaOp $x)>;

// The scalar form, found in kernel bodies, is lowered to LLVM instead.
def : Pat<(NextAfterOp AnyRankedTensor:$x, $y), (CHLO_NextAfterOp $x, $y)>;

// ELU / SELU / CELU
//
// The exponential branch is evaluated on min(x, 0): the select discards it for
// x > 0 anyway, and clamping keeps exp from overflowing there (which would
// otherwise turn into 0 * inf = NaN once the select is differentiated).
def : Pat<(EluOp:$op $x, $alpha),
  (StableHLO_SelectOp
    (StableHLO_CompareOp
      $x, (CreateConstOp0 $op),
      StableHLO_ComparisonDirectionValue<"GT">,
      (CreateConstFloatType)
    ),
    $x,
    (StableHLO_MulOp
      (CreateAttrConstOp $op, $alpha),
      (StableHLO_Expm1Op
        (StableHLO_MinOp $x, (CreateConstOp0 $op)),
        ConstDefaultResultAccuracyAttr
      )
    )
  )
>;

def : Pat<(SeluOp:$op $x),
  (StableHLO_MulOp
    (CreateSeluLambdaOp $op),
    (StableHLO_SelectOp
      (StableHLO_CompareOp
        $x, (CreateConstOp0 $op),
        StableHLO_ComparisonDirectionValue<"GT">,
        (CreateConstFloatType)
      ),
      $x,
      (StableHLO_MulOp
        (CreateSeluAlphaOp $op),
        (StableHLO_Expm1Op
          (StableHLO_MinOp $x, (CreateConstOp0 $op)),
          ConstDefaultResultAccuracyAttr
        )
      )
    )
  )
>;

def : Pat<(CeluOp:$op $x, $alpha),
  (StableHLO_SelectOp
    (StableHLO_CompareOp
      $x, (CreateConstOp0 $op),
      StableHLO_ComparisonDirectionValue<"GT">,
      (CreateConstFloatType)
    ),
    $x,
    (StableHLO_MulOp
      (CreateAttrConstOp $op, $alpha),
      (StableHLO_Expm1Op
        (StableHLO_DivOp
          (StableHLO_MinOp $x, (CreateConstOp0 $op)),
          (CreateAttrConstOp $op, $alpha)
        ),
        ConstDefaultResultAccuracyAttr
      )
    )
  )
>;

def : Pat<(TGammaOp:$op $x),
  (StableHLO_SelectOp
    (StableHLO_CompareOp
      $x,
      (CreateConstOp0 $op),
      StableHLO_ComparisonDirectionValue<"LT">,
      (CreateConstFloatType)
    ),
    (CreateNanOp $op),
    (StableHLO_ExpOp (CHLO_LgammaOp $x), ConstDefaultResultAccuracyAttr)
  )
>;

// Hypot. It is +inf when either argument is infinite, even if the other is NaN.
def : Pat<(HypotOp:$op $x, $y),
  (StableHLO_SelectOp
    (StableHLO_OrOp
      (StableHLO_CompareOp
        (StableHLO_AbsOp $x),
        (CreateInfOp $op),
        StableHLO_ComparisonDirectionValue<"EQ">,
        (CreateConstFloatType)
      ),
      (StableHLO_CompareOp
        (StableHLO_AbsOp $y),
        (CreateInfOp $op),
        StableHLO_ComparisonDirectionValue<"EQ">,
        (CreateConstFloatType)
      )
    ),
    (CreateInfOp $op),
    (StableHLO_SelectOp
      (StableHLO_CompareOp
        (StableHLO_MaxOp (StableHLO_AbsOp $x), (StableHLO_AbsOp $y)),
        (CreateConstOp0 $op),
        StableHLO_ComparisonDirectionValue<"EQ">,
        (CreateConstFloatType)
      ),
      (CreateConstOp0 $op),
      (StableHLO_MulOp
        (StableHLO_MaxOp (StableHLO_AbsOp $x), (StableHLO_AbsOp $y)),
        (StableHLO_SqrtOp
          (StableHLO_AddOp
            (CreateConstOp1 $op),
            (StableHLO_MulOp
              (StableHLO_DivOp
                (StableHLO_MinOp (StableHLO_AbsOp $x), (StableHLO_AbsOp $y)),
                (StableHLO_MaxOp (StableHLO_AbsOp $x), (StableHLO_AbsOp $y))
              ),
              (StableHLO_DivOp
                (StableHLO_MinOp (StableHLO_AbsOp $x), (StableHLO_AbsOp $y)),
                (StableHLO_MaxOp (StableHLO_AbsOp $x), (StableHLO_AbsOp $y))
              )
            )
          ),
          ConstDefaultResultAccuracyAttr
        )
      )
    )
  )
>;

// Sinc
def : Pat<(SincOp:$op $x),
  (StableHLO_SelectOp
    (StableHLO_CompareOp
      $x,
      (CreateConstOp0 $op),
      StableHLO_ComparisonDirectionValue<"EQ">,
      (CreateConstFloatType)
    ),
    (CreateConstOp1 $op),
    (StableHLO_DivOp
      (StableHLO_SineOp (StableHLO_MulOp (CreatePiOp $op), $x), ConstDefaultResultAccuracyAttr),
      (StableHLO_MulOp (CreatePiOp $op), $x)
    )
  )
>;

// Cosc
def : Pat<(CoscOp:$op $x),
  (StableHLO_SelectOp
    (StableHLO_CompareOp
      $x,
      (CreateConstOp0 $op),
      StableHLO_ComparisonDirectionValue<"EQ">,
      (CreateConstFloatType)
    ),
    (CreateConstOp0 $op),
    (StableHLO_SubtractOp
      (StableHLO_DivOp
        (StableHLO_CosineOp (StableHLO_MulOp (CreatePiOp $op), $x), ConstDefaultResultAccuracyAttr),
        $x
      ),
      (StableHLO_DivOp
        (StableHLO_SineOp (StableHLO_MulOp (CreatePiOp $op), $x), ConstDefaultResultAccuracyAttr),
        (StableHLO_MulOp (StableHLO_MulOp (CreatePiOp $op), $x), $x)
      )
    )
  )
>;
