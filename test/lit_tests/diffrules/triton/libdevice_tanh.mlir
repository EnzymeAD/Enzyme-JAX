// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=tanh outfn=fwd argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=tanh outfn=fwd_strong argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode strongZero=true" --canonicalize | FileCheck %s --check-prefix=STRONG
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=custom_path outfn=fwd argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=custom_name outfn=fwd argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=effectful outfn=fwd argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=two_inputs outfn=fwd argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=wrong_type outfn=fwd argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=other_symbol outfn=fwd argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" 2>&1 | FileCheck %s --check-prefix=OTHER

tt.func @tanh(%x: tensor<8xf32>) -> tensor<8xf32> {
  %y = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "__nv_tanhf"} : (tensor<8xf32>) -> tensor<8xf32>
  tt.return %y : tensor<8xf32>
}

// CHECK-LABEL: tt.func private @fwd(
// CHECK: %[[ONE:.*]] = arith.constant dense<1.000000e+00>
// CHECK: %[[Y:.*]] = tt.extern_elementwise %arg0
// CHECK: %[[SQUARE:.*]] = arith.mulf %[[Y]], %[[Y]]
// CHECK: %[[SLOPE:.*]] = arith.subf %[[ONE]], %[[SQUARE]]
// CHECK: %[[DY:.*]] = arith.mulf %arg1, %[[SLOPE]]
// CHECK: tt.return %[[Y]], %[[DY]]

// STRONG-LABEL: tt.func private @fwd_strong(
// STRONG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// STRONG: %[[PROD:.*]] = arith.mulf %arg1,
// STRONG: %[[ISZERO:.*]] = arith.cmpf oeq, %arg1, %[[ZERO]]
// STRONG: arith.select %[[ISZERO]], %[[ZERO]], %[[PROD]]

// UNKNOWN: no forward derivative for external function __nv_tanhf
// OTHER: no forward derivative for external function another_tanh

tt.func @custom_path(%x: f32) -> f32 {
  %y = tt.extern_elementwise %x {libname = "", libpath = "/custom/device.bc", pure = true, symbol = "__nv_tanhf"} : (f32) -> f32
  tt.return %y : f32
}
tt.func @custom_name(%x: f32) -> f32 {
  %y = tt.extern_elementwise %x {libname = "custom", libpath = "", pure = true, symbol = "__nv_tanhf"} : (f32) -> f32
  tt.return %y : f32
}
tt.func @effectful(%x: f32) -> f32 {
  %y = tt.extern_elementwise %x {libname = "", libpath = "", pure = false, symbol = "__nv_tanhf"} : (f32) -> f32
  tt.return %y : f32
}
tt.func @two_inputs(%x: f32) -> f32 {
  %y = tt.extern_elementwise %x, %x {libname = "", libpath = "", pure = true, symbol = "__nv_tanhf"} : (f32, f32) -> f32
  tt.return %y : f32
}
tt.func @wrong_type(%x: f64) -> f64 {
  %y = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "__nv_tanhf"} : (f64) -> f64
  tt.return %y : f64
}
tt.func @other_symbol(%x: f32) -> f32 {
  %y = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "another_tanh"} : (f32) -> f32
  tt.return %y : f32
}
