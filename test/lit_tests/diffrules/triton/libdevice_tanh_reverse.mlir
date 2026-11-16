// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=tanh_rev outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=tanh_rev outfn=strong argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined strongZero=true" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=STRONG
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=custom outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=other outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=OTHER

tt.func @tanh_rev(%x: tensor<8xf32>) -> tensor<8xf32> {
  %y = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "__nv_tanhf"} : (tensor<8xf32>) -> tensor<8xf32>
  tt.return %y : tensor<8xf32>
}

// CHECK-LABEL: tt.func private @rev(
// CHECK: %[[ONE:.*]] = arith.constant dense<1.000000e+00>
// CHECK: %[[Y:.*]] = tt.extern_elementwise %arg0
// CHECK-SAME: symbol = "__nv_tanhf"
// CHECK-NOT: tt.extern_elementwise
// CHECK: %[[SQUARE:.*]] = arith.mulf %[[Y]], %[[Y]]
// CHECK: %[[SLOPE:.*]] = arith.subf %[[ONE]], %[[SQUARE]]
// CHECK: %[[DX:.*]] = arith.mulf %arg1, %[[SLOPE]]
// CHECK: tt.return %[[DX]]

// STRONG-LABEL: tt.func private @strong(
// STRONG: %[[Z:.*]] = arith.constant dense<0.000000e+00>
// STRONG: %[[PROD:.*]] = arith.mulf %arg1,
// STRONG: %[[OFF:.*]] = arith.cmpf oeq, %arg1, %[[Z]]
// STRONG: arith.select %[[OFF]], %[[Z]], %[[PROD]]

tt.func @custom(%x: f32) -> f32 {
  %y = tt.extern_elementwise %x {libname = "custom", libpath = "", pure = true, symbol = "__nv_tanhf"} : (f32) -> f32
  tt.return %y : f32
}
// UNKNOWN: no reverse derivative for external function __nv_tanhf

tt.func @other(%x: f32) -> f32 {
  %y = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "other_tanh"} : (f32) -> f32
  tt.return %y : f32
}
// OTHER: no reverse derivative for external function other_tanh
