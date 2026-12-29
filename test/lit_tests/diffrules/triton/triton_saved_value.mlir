// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt --enzyme-wrap="infn=loss outfn=rev argTys=enzyme_active,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev lower-saved-values=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=BEFORE
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=library outfn=wrong argTys=enzyme_active,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=LIB
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="lower-saved-values=true" 2>&1 | FileCheck %s --check-prefix=NAME

// The saved sum is also active. It contributes no second gradient.
tt.func @loss(%x: tensor<8xf32>, %available: f32) -> f32 {
  %s = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %ab = arith.addf %a, %b : f32
    tt.reduce.return %ab : f32
  }) : (tensor<8xf32>) -> f32
  %y = tt.extern_elementwise %s, %available {libname = "", libpath = "", pure = true, symbol = "__enzyme_triton_saved_value"} : (f32, f32) -> f32
  %z = arith.mulf %y, %y : f32
  tt.return %z : f32
}
// BEFORE-LABEL: tt.func @loss(
// BEFORE: tt.reduce
// BEFORE: tt.extern_elementwise
// CHECK-LABEL: tt.func private @rev(
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NOT: tt.reduce
// CHECK-NOT: tt.extern_elementwise
// CHECK: arith.mulf %arg2, %arg1
// CHECK: %[[DX:.*]] = tt.splat
// CHECK: tt.return %[[DX]], %[[ZERO]]

tt.func @library(%x: f32, %y: f32) -> f32 {
  %r = tt.extern_elementwise %x, %y {libname = "custom", libpath = "", pure = true, symbol = "__enzyme_triton_saved_value"} : (f32, f32) -> f32
  tt.return %r : f32
}
// LIB: no reverse derivative for external function __enzyme_triton_saved_value
// NAME: lower-saved-values requires a function name
