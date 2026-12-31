// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=f outfn= argTys=enzyme_dup,enzyme_dup retTys=enzyme_dup mode=ForwardMode" --canonicalize --cse | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=f outfn= argTys=enzyme_active,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --cse | FileCheck %s --check-prefix=REVERSE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=f outfn= argTys=enzyme_const,enzyme_dup retTys=enzyme_dup mode=ForwardMode" --canonicalize --cse | FileCheck %s --check-prefix=DIRECTION

// The derivative is 1 with respect to %x and 0 with respect to %y.
func.func @f(%x: f32, %y: f32) -> f32 {
  %n = enzymexla.math.next_after %x, %y : f32
  %r = arith.mulf %n, %x : f32
  return %r : f32
}

// FORWARD:  func.func @f(%arg0: f32, %arg1: f32, %arg2: f32, %arg3: f32) -> (f32, f32) {
// FORWARD-NEXT:    %[[N:.+]] = enzymexla.math.next_after %arg0, %arg2 : f32
// FORWARD-NEXT:    %[[D0:.+]] = arith.mulf %arg1, %arg0 fastmath<fast> : f32
// FORWARD-NEXT:    %[[D1:.+]] = arith.mulf %arg1, %[[N]] fastmath<fast> : f32
// FORWARD-NEXT:    %[[DR:.+]] = arith.addf %[[D0]], %[[D1]] fastmath<fast> : f32
// FORWARD-NEXT:    %[[R:.+]] = arith.mulf %[[N]], %arg0 : f32
// FORWARD-NEXT:    return %[[R]], %[[DR]] : f32, f32

// REVERSE:  func.func @f(%arg0: f32, %arg1: f32, %arg2: f32) -> (f32, f32) {
// REVERSE-NEXT:    %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
// REVERSE-NEXT:    %[[N:.+]] = enzymexla.math.next_after %arg0, %arg1 : f32
// REVERSE-NEXT:    %[[D0:.+]] = arith.mulf %arg2, %arg0 fastmath<fast> : f32
// REVERSE-NEXT:    %[[D1:.+]] = arith.mulf %arg2, %[[N]] fastmath<fast> : f32
// REVERSE-NEXT:    %[[DX:.+]] = arith.addf %[[D1]], %[[D0]] fastmath<fast> : f32
// REVERSE-NEXT:    return %[[DX]], %[[ZERO]] : f32, f32

// DIRECTION-LABEL:  func.func @f(
// DIRECTION-NEXT:    %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
// DIRECTION-NEXT:    %[[N:.+]] = enzymexla.math.next_after %arg0, %arg1 : f32
// DIRECTION-NEXT:    %[[R:.+]] = arith.mulf %[[N]], %arg0 : f32
// DIRECTION-NEXT:    return %[[R]], %[[ZERO]] : f32, f32
