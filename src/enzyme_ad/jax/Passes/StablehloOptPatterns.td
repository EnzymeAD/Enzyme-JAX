//===- Passes.td - EnzymeXLA pass tablegen macros  ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "mlir/IR/OpBase.td"
include "stablehlo/dialect/StablehloOps.td"

////////
// Mul/Div || Add/Sub - constant computation lifting

// For ops with same precedence, we can leverage op relationships (commutative,
// associative, inverse properties) to lift constant computations.
// Note: These patterns assume a `CanonicalizeConstantToRhs` run prior, and op
// folding applied after.

// Pattern: op(op(X, cstA), cstB) -> op(X, op(cstA, cstB))
class BinOpLiftConstantComputation<Op OpTypeA, Op OpTypeB,
                                   Op ResOpTypeA = OpTypeA, Op ResOpTypeB = OpTypeB,
                                   list<dag> constraints = []>
  : Pat<(OpTypeA:$opA
          (OpTypeB:$opB $lhsB, (StableHLO_ConstantOp:$rhsB $valueB)),
          (StableHLO_ConstantOp:$rhsA $valueA)),
        (ResOpTypeA $lhsB, (ResOpTypeB $rhsB, $rhsA)),
        constraints>;

// Flip the order of the constants, useful for divide and subtract.
// Pattern: op(op(X, cstA), cstB) -> op(X, op(cstB, cstA))
class BinOpLiftConstantComputationFlip<Op OpTypeA, Op OpTypeB,
                                       Op ResOpTypeA = OpTypeA, Op ResOpTypeB = OpTypeB,
                                       list<dag> constraints = []>
  : Pat<(OpTypeA:$opA
          (OpTypeB:$opB $lhsB, (StableHLO_ConstantOp:$rhsB $valueB)),
          (StableHLO_ConstantOp:$rhsA $valueA)),
        (ResOpTypeA $lhsB, (ResOpTypeB $rhsA, $rhsB)),
        constraints>;

// Naming convention: `<RootOp><ChildOp>Const`:

def IsFloatTensor : Constraint<CPred<
  "isa<mlir::FloatType>(cast<mlir::ShapedType>($0.getType()).getElementType())">,
  "tensor has a floating point element type">;

// Pattern: (x * a) / b -> x * (a / b)
// Valid for floats, and for integers when `b` divides `a` exactly and `x * a`
// cannot overflow (or `a == 0` or `b == 1`).
def DivMulReassociable : Constraint<CPred<
  "::mlir::enzyme::divMulReassociable($0, $1, $2, $3)">,
  "reassociating (x * a) / b is value-preserving">;

// Pattern: (x / a) / b -> x / (a * b)
// Valid for floats/complex, and for integers when neither divisor is zero and
// `a * b` does not overflow.
def DivDivReassociable : Constraint<CPred<
  "::mlir::enzyme::divDivReassociable($0, $1, $2)">,
  "reassociating (x / a) / b is value-preserving">;

// Pattern: (x / cst_1) * cst_2 -> x * (cst_2 / cst_1)   (float only)
def MulDivConst : BinOpLiftConstantComputationFlip<StableHLO_MulOp, StableHLO_DivOp,
    StableHLO_MulOp, StableHLO_DivOp, [(IsFloatTensor $opA)]>;

// Pattern: (x * cst_1) * cst_2 -> x * (cst_1 * cst_2)
def MulMulConst : BinOpLiftConstantComputation<StableHLO_MulOp, StableHLO_MulOp>;

// Pattern: (x * cst_1) / cst_2 -> x * (cst_1 / cst_2)
def DivMulConst : BinOpLiftConstantComputation<StableHLO_DivOp, StableHLO_MulOp,
    StableHLO_MulOp, StableHLO_DivOp, [(DivMulReassociable $opA, $lhsB, $valueB, $valueA)]>;

// Pattern: (x / cst_1) / cst_2 -> x / (cst_1 * cst_2)
def DivDivConst : BinOpLiftConstantComputation<StableHLO_DivOp, StableHLO_DivOp,
    StableHLO_DivOp, StableHLO_MulOp, [(DivDivReassociable $opA, $valueB, $valueA)]>;

// Pattern: (x + cst_1) + cst_2 -> x + (cst_1 + cst_2)
def AddAddConst : BinOpLiftConstantComputation<StableHLO_AddOp, StableHLO_AddOp>;

// Pattern: (x - cst_1) + cst_2 -> x + (cst_2 - cst_1)
def AddSubConst : BinOpLiftConstantComputationFlip<StableHLO_AddOp, StableHLO_SubtractOp, StableHLO_AddOp, StableHLO_SubtractOp>;

// Pattern: (x - cst_1) - cst_2 -> x - (cst_1 + cst_2)
def SubSubConst : BinOpLiftConstantComputation<StableHLO_SubtractOp, StableHLO_SubtractOp, StableHLO_SubtractOp, StableHLO_AddOp>;

// Pattern: (x + cst_1) - cst_2 -> x + (cst_1 - cst_2)
def SubAddConst : BinOpLiftConstantComputation<StableHLO_SubtractOp, StableHLO_AddOp, StableHLO_AddOp, StableHLO_SubtractOp>;

def HasSameType : Constraint<CPred<"$0.getType() == $1.getType()">>;
def HasCompatibleSharding : Constraint<CPred<"::mlir::enzyme::hasCompatibleSharding($0, $1)">>;
def UseOperand : NativeCodeCall<"$0">;

def BitcastConvertCancellation : Pat<
  (StableHLO_BitcastConvertOp:$outer (StableHLO_BitcastConvertOp:$inner $x)),
  (UseOperand $x),
  [(HasSameType $outer, $x), (HasCompatibleSharding $outer, $x),
   (HasCompatibleSharding $inner, $x)]
>;
