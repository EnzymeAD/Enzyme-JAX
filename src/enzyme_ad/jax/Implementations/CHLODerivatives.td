include "src/enzyme_ad/jax/Implementations/Common.td"

class HLODerivative<string opName_, dag patternToMatch, list<dag> resultOps, dag forwardOps=(ForwardFromSummedReverse)> : MLIRDerivative<"chlo", opName_, patternToMatch, resultOps, forwardOps>;

class HLOInst<string m, string postopt="", string preopt=""> : Inst<m, "chlo", postopt, preopt>;

class HLOMemoryIdentityOp<string opName_, list<int> ptrargs_, list<int> storedargs_ = [], dag patternToMatch=(Unimplemented), list<dag> reverse_ = []>  : MemoryIdentityOp<"chlo", opName_, ptrargs_, storedargs_, patternToMatch, reverse_>;

class HLOReadOnlyIdentityOp<string opName_, list<int> ptrargs_ = [0], dag patternToMatch=(Unimplemented), list<dag> reverse_ = []> : ReadOnlyIdentityOp<"chlo", opName_, ptrargs_, patternToMatch, reverse_>;

class HLOControlFlowOp<string opName_, string impl_> : ControlFlowOp<"chlo", opName_, impl_>;

class HLOConstantFP<string m> : ConstantFP<m, "chlo", "ConstantOp", "mlir::ElementsAttr">;

class HLORegionTerminatorOp<string m> : RegionTerminatorOp<"chlo", m>;

class HLOInactiveOp<string m> : InactiveOp<"chlo", m>;

// Required operations from the StableHLO dialect
def Add : Inst<"AddOp", "stablehlo">;
def Sub : Inst<"SubtractOp", "stablehlo">;
def Mul : Inst<"MulOp", "stablehlo">;
def Div : Inst<"DivOp", "stablehlo">;
def Neg : Inst<"NegOp", "stablehlo">;
def Sqrt : Inst<"SqrtOp", "stablehlo">;
def Exp : Inst<"ExpOp", "stablehlo">;
def Pow : Inst<"PowOp", "stablehlo">;
def Cos : Inst<"CosineOp", "stablehlo">;
def Sin : Inst<"SineOp", "stablehlo">;
def Compare : Inst<"CompareOp", "stablehlo">;
def Select : Inst<"SelectOp", "stablehlo">;

def EQ : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, "stablehlo::ComparisonDirection::EQ">;

// Multiplies the adjoint by a factor, yielding exact zero for a zero adjoint
// even when the factor is inf/nan (when strong zero propagation is enabled).
def CheckedMul : SubRoutine<(Op $diffret, $x),
                  (
                    SelectIfStrongZero
                    (Select (Compare $diffret, (HLOConstantFP<"0">):$zero, (EQ)), $zero, (Mul $diffret, $x)),
                    (Mul $diffret, $x)
                  )>;

// CHLO ops from https://openxla.org/stablehlo/generated/chlo
def AsinAcosKernel : HLOInst<"AsinAcosKernelOp">;
def Acos : HLOInst<"AcosOp">;
def Acosh : HLOInst<"AcoshOp">;
def Asin : HLOInst<"AsinOp">;
def Asinh : HLOInst<"AsinhOp">;
def Atan : HLOInst<"AtanOp">;
def Atanh : HLOInst<"AtanhOp">;
def BesselI1e : HLOInst<"BesselI1eOp">;
def BroadcastAdd : HLOInst<"BroadcastAddOp">;
def BroadcastAnd : HLOInst<"BroadcastAndOp">;
def BroadcastAtan2 : HLOInst<"BroadcastAtan2Op">;
def BroadcastCompare : HLOInst<"BroadcastCompareOp">;
def BroadcastComplex : HLOInst<"BroadcastComplexOp">;
def BroadcastDiv : HLOInst<"BroadcastDivOp">;
def BroadcastMax : HLOInst<"BroadcastMaxOp">;
def BroadcastMin : HLOInst<"BroadcastMinOp">;
def BroadcastMul : HLOInst<"BroadcastMulOp">;
def BroadcastNextAfter : HLOInst<"BroadcastNextAfterOp">;
def BroadcastOr : HLOInst<"BroadcastOrOp">;
def BroadcastPolygamma : HLOInst<"BroadcastPolygammaOp">;
def BroadcastPow : HLOInst<"BroadcastPowOp">;
def BroadcastRem : HLOInst<"BroadcastRemOp">;
def BroadcastSelect : HLOInst<"BroadcastSelectOp">;
def BroadcastShiftLeft : HLOInst<"BroadcastShiftLeftOp">;
def BroadcastShiftRightArithmetic : HLOInst<"BroadcastShiftRightArithmeticOp">;
def BroadcastShiftRightLogical : HLOInst<"BroadcastShiftRightLogicalOp">;
def BroadcastSub : HLOInst<"BroadcastSubOp">;
def BroadcastXor : HLOInst<"BroadcastXorOp">;
def BroadcastZeta : HLOInst<"BroadcastZetaOp">;
def Conj : HLOInst<"ConjOp">;
def Constant : HLOInst<"ConstantOp">;
def ConstantLike : HLOInst<"ConstantLikeOp">;
def Cosh : HLOInst<"CoshOp">;
def Digamma : HLOInst<"DigammaOp">;
def Erf : HLOInst<"ErfOp">;
def ErfInv : HLOInst<"ErfInvOp">;
def Erfc : HLOInst<"ErfcOp">;
def IsInf : HLOInst<"IsInfOp">;
def IsNegInf : HLOInst<"IsNegInfOp">;
def IsPosInf : HLOInst<"IsPosInfOp">;
def Lgamma : HLOInst<"LgammaOp">;
def NextAfter : HLOInst<"NextAfterOp">;
def Polygamma : HLOInst<"PolygammaOp">;
def RaggedDot : HLOInst<"RaggedDotOp">;
def Scan : HLOInst<"ScanOp">;
def Sinh : HLOInst<"SinhOp">;
def Square : HLOInst<"SquareOp">;
def Tan : HLOInst<"TanOp">;
def TopK : HLOInst<"TopKOp">;
def Zeta : HLOInst<"ZetaOp">;

// Derivative rules
def : HLODerivative<"AcosOp", (Op $x), [
  (Neg (Div (DiffeRet), (Sqrt (Sub (HLOConstantFP<"1"> $x), (Mul $x, $x)))))
]>;

def : HLODerivative<"AcoshOp", (Op $x), [
  (Div (DiffeRet), (Mul (Sqrt (Sub (Mul $x, $x), (HLOConstantFP<"1"> $x))), (Sqrt (Add (Mul $x, $x), (HLOConstantFP<"1"> $x)))))
]>;

def : HLODerivative<"AsinOp", (Op $x), [
  (Div (DiffeRet), (Sqrt (Sub (HLOConstantFP<"1"> $x), (Mul $x, $x))))
]>;

def : HLODerivative<"AsinhOp", (Op $x), [
  (Div (DiffeRet), (Sqrt (Add (HLOConstantFP<"1"> $x), (Mul $x, $x))))
]>;

def : HLODerivative<"AtanOp", (Op $x), [
  (Div (DiffeRet), (Add (Mul $x, $x), (HLOConstantFP<"1"> $x)))
]>;

def : HLODerivative<"AtanhOp", (Op $x), [
  (Div (DiffeRet), (Sub (Mul $x, $x), (HLOConstantFP<"1"> $x)))
]>;

def : HLODerivative<"ConjOp", (Op $z), [(Conj (DiffeRet))], (Conj (Shadow $z))>;

def : HLODerivative<"CoshOp", (Op $x), [(CheckedMul (DiffeRet), (Sinh $x))]>;

// chlo.polygamma takes the order n first: polygamma(n, x).
def : HLODerivative<"DigammaOp", (Op $x),
                    [(CheckedMul (DiffeRet), (Polygamma (HLOConstantFP<"1"> $x), $x))],
                    (Mul (Shadow $x), (Polygamma (HLOConstantFP<"1"> $x), $x))
>;

def : HLODerivative<"ErfOp", (Op $x), [
  (CheckedMul (DiffeRet), (Mul (HLOConstantFP<"1.1283791670955126"> $x), (Exp (Neg (Mul $x, $x)))))
]>;

def : HLOInactiveOp<"IsInfOp">;

def : HLOInactiveOp<"IsNegInfOp">;

def : HLOInactiveOp<"IsPosInfOp">;

def ZeroTangent : GlobalExpr</*needsprimal*/0, /*needsshadow*/0, [{
  auto shadowType = cast<AutoDiffTypeInterface>(
      cast<AutoDiffTypeInterface>(op.getType()).getShadowType(gutils->width));
  shadowType.createNullValue(builder, op.getLoc());
}]>;

// The result is within one ulp of x, and y only gives the direction.
def : HLODerivative<"NextAfterOp", (Op $x, $y), [(DiffeRet), (InactiveArg)],
  (SelectIfActive $x, (Shadow $x), (ZeroTangent))
>;

def : HLODerivative<"PolygammaOp", (Op $n, $x),
                    [
                      (AssertingInactiveArg),
                      (CheckedMul (DiffeRet), (Polygamma (Add $n, (HLOConstantFP<"1"> $n)), $x))
                    ]
                    >;

def : HLODerivative<"LgammaOp", (Op $x),
                    [(CheckedMul (DiffeRet), (Digamma $x))]
>;

def : HLODerivative<"SinhOp", (Op $x), [(CheckedMul (DiffeRet), (Cosh $x))]>;

// check that the conj-conj is correct for complex inputs
def : HLODerivative<"SquareOp", (Op $x), [
  (CheckedMul (DiffeRet), (Mul $x, (HLOConstantFP<"2"> $x)))
]>;

def : HLODerivative<"TanOp", (Op $x), [
  (Div (DiffeRet), (Mul (Cos $x), (Cos $x)))
]>;

// erfc(x):   d/dx = -(2/sqrt(pi)) * exp(-x^2)
def : HLODerivative<"ErfcOp", (Op $x), [
  (Neg (CheckedMul (DiffeRet), (Mul (HLOConstantFP<"1.1283791670955126"> $x), (Exp (Neg (Mul $x, $x))))))
],
  (Neg (Mul (Shadow $x), (Mul (HLOConstantFP<"1.1283791670955126"> $x), (Exp (Neg (Mul $x, $x))))))
>;

// erfinv(x): d/dx = (sqrt(pi)/2) * exp(erfinv(x)^2)
def : HLODerivative<"ErfInvOp", (Op $x), [
  (CheckedMul (DiffeRet), (Mul (HLOConstantFP<"0.8862269254527580"> $x), (Exp (Mul (ErfInv $x), (ErfInv $x)))))
],
  (Mul (Shadow $x), (Mul (HLOConstantFP<"0.8862269254527580"> $x), (Exp (Mul (ErfInv $x), (ErfInv $x)))))
>;
