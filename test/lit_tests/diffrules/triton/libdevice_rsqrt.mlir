// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=rsqrt outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=rsqrt outfn=fwd argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" --canonicalize | FileCheck %s --check-prefix=FWD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=rsqrt outfn=strong argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined strongZero=true" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=STRONG
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=custom outfn=bad argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=saved gradient-args=1 gradient-grid=8,1,1 noalias-args=2 saved-output-args=2" | FileCheck %s --check-prefix=SAVED

tt.func @rsqrt(%x: tensor<8xf32>) -> tensor<8xf32> {
  %y = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "__nv_rsqrtf"} : (tensor<8xf32>) -> tensor<8xf32>
  tt.return %y : tensor<8xf32>
}

// CHECK-LABEL: tt.func private @rev(
// CHECK: %[[H:.*]] = arith.constant dense<-5.000000e-01>
// CHECK: %[[Y:.*]] = tt.extern_elementwise %arg0
// CHECK-SAME: symbol = "__nv_rsqrtf"
// CHECK-NOT: tt.extern_elementwise
// CHECK: %[[D:.*]] = arith.mulf %arg1, %[[Y]]
// CHECK: %[[A:.*]] = arith.mulf %[[D]], %[[H]]
// CHECK: %[[B:.*]] = arith.mulf %[[A]], %[[Y]]
// CHECK: %[[P:.*]] = arith.mulf %[[B]], %[[Y]]
// CHECK: tt.return %[[P]]

// FWD-LABEL: tt.func private @fwd(
// FWD: %[[Y:.*]] = tt.extern_elementwise %arg0
// FWD-SAME: symbol = "__nv_rsqrtf"
// FWD-NOT: tt.extern_elementwise
// FWD: arith.mulf %arg1, %[[Y]]
// FWD: tt.return %[[Y]],

// STRONG-LABEL: tt.func private @strong(
// STRONG: %[[Z:.*]] = arith.constant dense<0.000000e+00>
// STRONG: %[[OFF:.*]] = arith.cmpf oeq, %arg1, %[[Z]]
// STRONG: arith.select %[[OFF]], %[[Z]],

tt.func @custom(%x: f32) -> f32 {
  %y = tt.extern_elementwise %x {libname = "other", libpath = "", pure = true, symbol = "__nv_rsqrtf"} : (f32) -> f32
  tt.return %y : f32
}
// UNKNOWN: no reverse derivative for external function __nv_rsqrtf

// SAVED-LABEL: tt.func @saved(
// SAVED-NOT: tt.extern_elementwise
// SAVED: %[[R:.*]] = tt.load
// SAVED-NOT: tt.store
// SAVED: arith.mulf %arg3, %[[R]]
tt.func @saved(%x: f32, %dx: !tt.ptr<f32>, %rstd: !tt.ptr<f32>, %dy: f32) -> f32 {
  %i = tt.get_program_id x : i32
  %p = tt.addptr %rstd, %i : !tt.ptr<f32>, i32
  %y = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "__nv_rsqrtf"} : (f32) -> f32
  tt.store %p, %y : !tt.ptr<f32>
  %r = arith.mulf %dy, %y : f32
  tt.return %r : f32
}
