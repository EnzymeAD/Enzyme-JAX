// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=f outfn= argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" --canonicalize --cse | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=f outfn= argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --cse | FileCheck %s --check-prefix=REVERSE

// d(rcp(x)) = -rcp(x)^2 dx, with the reciprocal recomputed through the op so
// that the adjoint flushes subnormals as the primal does.

func.func @f(%x: f32) -> f32 {
  %r = enzymexla.math.rcp_approx_ftz %x : f32
  return %r : f32
}

// FORWARD:  func.func @f(%arg0: f32, %arg1: f32) -> (f32, f32) {
// FORWARD-NEXT:    %0 = enzymexla.math.rcp_approx_ftz %arg0 : f32
// FORWARD-NEXT:    %1 = arith.mulf %arg1, %0 fastmath<fast> : f32
// FORWARD-NEXT:    %2 = arith.mulf %1, %0 fastmath<fast> : f32
// FORWARD-NEXT:    %3 = arith.negf %2 fastmath<fast> : f32
// FORWARD-NEXT:    return %0, %3 : f32, f32
// FORWARD-NEXT:  }

// REVERSE:  func.func @f(%arg0: f32, %arg1: f32) -> f32 {
// REVERSE-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// REVERSE-NEXT:    %0 = enzymexla.math.rcp_approx_ftz %arg0 : f32
// REVERSE-NEXT:    %1 = arith.mulf %arg1, %0 fastmath<fast> : f32
// REVERSE-NEXT:    %2 = arith.mulf %1, %0 fastmath<fast> : f32
// REVERSE-NEXT:    %3 = arith.subf %cst, %2 fastmath<fast> : f32
// REVERSE-NEXT:    return %3 : f32
// REVERSE-NEXT:  }
