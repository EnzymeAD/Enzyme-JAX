// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt --enzyme-wrap="infn=scale outfn=fwd argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=JVP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt --enzyme-wrap="infn=scale outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=VJP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=LIB

tt.func @scale(%x: tensor<8xf32>) -> tensor<8xf32> {
  %weight = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "__enzyme_triton_stop_gradient"} : (tensor<8xf32>) -> tensor<8xf32>
  %y = arith.mulf %x, %weight : tensor<8xf32>
  tt.return %y : tensor<8xf32>
}

// JVP-LABEL: tt.func private @fwd(
// JVP-NOT: tt.extern_elementwise
// JVP-DAG: %[[Y:.*]] = arith.mulf %arg0, %arg0
// JVP-DAG: %[[DY:.*]] = arith.mulf %arg1, %arg0
// JVP: tt.return %[[Y]], %[[DY]]
// VJP-LABEL: tt.func private @rev(
// VJP-NOT: tt.extern_elementwise
// VJP: %[[DX:.*]] = arith.mulf %arg1, %arg0
// VJP-NOT: arith.addf
// VJP: tt.return %[[DX]]

tt.func @external(%x: f32) -> f32 {
  %a = tt.extern_elementwise %x {libname = "custom", libpath = "", pure = true, symbol = "__enzyme_triton_stop_gradient"} : (f32) -> f32
  %b = tt.extern_elementwise %a {libname = "", libpath = "", pure = false, symbol = "__enzyme_triton_stop_gradient"} : (f32) -> f32
  tt.return %b : f32
}
// LIB-LABEL: tt.func @external(
// LIB-COUNT-2: tt.extern_elementwise
