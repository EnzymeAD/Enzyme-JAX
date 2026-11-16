include "src/enzyme_ad/jax/Implementations/Common.td"

class TritonDerivative<string opName_, dag patternToMatch, list<dag> resultOps,
                       dag forwardOps = (ForwardFromSummedReverse)>
    : MLIRDerivative<"triton", opName_, patternToMatch, resultOps, forwardOps>;

class TritonInst<string m, string postopt = "", string preopt = "">
    : Inst<m, "triton", postopt, preopt>;

class TritonMemoryIdentityOp<
    string opName_, list<int> ptrargs_, list<int> storedargs_ = [],
    dag patternToMatch = (Unimplemented), list<dag> reverse_ = []>
    : MemoryIdentityOp<"triton", opName_, ptrargs_, storedargs_, patternToMatch,
                       reverse_>;

class TritonReadOnlyIdentityOp<string opName_, list<int> ptrargs_ = [0],
                               dag patternToMatch = (Unimplemented),
                               list<dag> reverse_ = []>
    : ReadOnlyIdentityOp<"triton", opName_, ptrargs_, patternToMatch, reverse_>;

class ArithConstantFP<string m>
    : ConstantFP<m, "arith", "ConstantOp", "mlir::ElementsAttr">;

class TritonInactiveOp<string m> : InactiveOp<"triton", m>;

class TritonReturnOp<string m> : ReturnOp<"triton", m>;

def FpToFp : TritonInst<"FpToFpOp">;
def PreciseDivF : TritonInst<"PreciseDivFOp">;
def MakeRange : TritonInst<"MakeRangeOp">;
def Dot : TritonInst<"DotOp", "->getResult(0)">;
def Trans : TritonInst<"TransOp", "->getResult(0)">;

def : TritonReturnOp<"ReturnOp">;

def : TritonInactiveOp<"AssertOp">;
def : TritonInactiveOp<"GetProgramIdOp">;
def : TritonInactiveOp<"GetNumProgramsOp">;
def : TritonInactiveOp<"MulhiUIOp">;
def : TritonInactiveOp<"MakeRangeOp">;
def : TritonInactiveOp<"PrintOp">;

def : ReadOnlyIdentityOp<"triton", "AddPtrOp", [0]>;
def : ReadOnlyIdentityOp<"triton", "BroadcastOp", [0]>;
def : ReadOnlyIdentityOp<"triton", "ExpandDimsOp", [0]>;
def : MemoryIdentityOp<"triton", "JoinOp", [0, 1], [0, 1]>;
// Load activity and tangents are handled in C++ for active masked fallbacks.
def : ReadOnlyIdentityOp<"triton", "MakeTensorDescOp", [0]>;
def : ReadOnlyIdentityOp<"triton", "DescriptorLoadOp", [0]>;
def : ReadOnlyIdentityOp<"triton", "ReshapeOp", [0]>;
def : ReadOnlyIdentityOp<"triton", "SplatOp", [0]>;
def : ReadOnlyIdentityOp<"triton", "SplitOp", [0]>;
def : ReadOnlyIdentityOp<"triton", "TransOp", [0]>;
def : MemoryIdentityOp<"triton", "StoreOp", [0], [1]>;
def : MemoryIdentityOp<"triton", "DescriptorStoreOp", [0], [1]>;

def FpToFpResultType : GlobalExpr<0, 0, [{ op.getType(); }]>;

def FpToFpRoundingMode : GlobalExpr < /*needsprimal*/ 0, /*needsshadow*/ 0,
    [{ op.getRoundingAttr(); }]>;

def ReverseFpToFpRoundingMode : GlobalExpr<0, 0,
    [{ reverseFpToFpRounding(op); }]>;

def DotInputPrecision : GlobalExpr</*needsprimal*/ 0, /*needsshadow*/ 0,
                                   [{ op.getInputPrecisionAttr(); }]>;

def DotMaxNumImpreciseAcc : GlobalExpr</*needsprimal*/ 0, /*needsshadow*/ 0,
                                       [{ op.getMaxNumImpreciseAccAttr(); }]>;

def DotTransposeOrder
    : GlobalExpr</*needsprimal*/ 0, /*needsshadow*/ 0, [{
                   gutils->width == 1 ? builder.getDenseI32ArrayAttr({1, 0})
                                      : builder.getDenseI32ArrayAttr({0, 2, 1});
                 }]>;

def : TritonDerivative<"FpToFpOp", (Op $x),
                       [(FpToFp(TypeOf $x), (DiffeRet),
                         (ReverseFpToFpRoundingMode))],
                       (FpToFp (FpToFpResultType), (Shadow $x),
                        (FpToFpRoundingMode))>;

// tt.dot computes a @ b + c, so its tangent is da @ b + a @ db + dc.
// Chain both products through the accumulator to avoid a separate add.
def : TritonDerivative<
          "DotOp", (Op $a, $b, $c),
          [
            (Dot(DiffeRet), (Trans $b, (DotTransposeOrder)),
             (ArithConstantFP<"0"> $a), (DotInputPrecision),
             (DotMaxNumImpreciseAcc)),
            (Dot(Trans $a, (DotTransposeOrder)), (DiffeRet),
             (ArithConstantFP<"0"> $b), (DotInputPrecision),
             (DotMaxNumImpreciseAcc)),
            (DiffeRet)
          ],
          (SelectIfActive $b,
           (Dot $a, (Shadow $b),
            (SelectIfActive $a,
             (Dot(Shadow $a), $b,
              (SelectIfActive $c, (Shadow $c), (ArithConstantFP<"0"> $c)),
              (DotInputPrecision), (DotMaxNumImpreciseAcc)),
             (SelectIfActive $c, (Shadow $c), (ArithConstantFP<"0"> $c))),
            (DotInputPrecision), (DotMaxNumImpreciseAcc)),
           (SelectIfActive $a,
            (Dot(Shadow $a), $b,
             (SelectIfActive $c, (Shadow $c), (ArithConstantFP<"0"> $c)),
             (DotInputPrecision), (DotMaxNumImpreciseAcc)),
            (SelectIfActive $c, (Shadow $c), (ArithConstantFP<"0"> $c))))>;

// Note: ReduceOp is handled via custom C++ AutoDiffOpInterface in
// TritonAutoDiffOpInterfaceImpl.cpp because Triton's ReduceOp doesn't
// implement RegionBranchOpInterface required by ControlFlowOp.

def : RegionTerminatorOp<"triton", "ReduceReturnOp">;
def : RegionTerminatorOp<"triton", "ScanReturnOp">;

// These operations differ from arith/math in their lowering accuracy, not in
// their mathematical derivatives.
def PreciseSqrt : TritonInst<"PreciseSqrtOp">;
def : TritonDerivative<"PreciseDivFOp", (Op $x, $y),
    [(CheckedDivF (DiffeRet), $y),
     (NegF (CheckedMulF (CheckedDivF (DiffeRet), $y), (PreciseDivF $x, $y)))]>;
def : TritonDerivative<"PreciseSqrtOp", (Op $x),
    [(CheckedDivF (DiffeRet),
       (MulF (ConstantFP<"2.0", "arith", "ConstantOp"> $x), (PreciseSqrt $x)))]>;
