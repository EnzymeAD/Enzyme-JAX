// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=scalar outfn=rev argTys=enzyme_dup,enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=SCALAR
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=masked outfn=rev argTys=enzyme_dup,enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=MASK
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=scalar outfn=rev argTys=enzyme_dup,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=CONST
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=observed outfn=rev argTys=enzyme_dup,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=OBSERVED
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=exchange outfn=rev argTys=enzyme_dup,enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=EXCHANGE

// Both additions contribute the same seed, which also belongs to the old y.
tt.func @scalar(%y: !tt.ptr<f32>, %x: f32) {
  %a = tt.atomic_rmw fadd, acq_rel, gpu, %y, %x : (!tt.ptr<f32>, f32) -> f32
  %b = tt.atomic_rmw fadd, acq_rel, gpu, %y, %x : (!tt.ptr<f32>, f32) -> f32
  tt.return
}
// SCALAR-LABEL: tt.func private @rev(
// SCALAR-COUNT-2: tt.atomic_rmw fadd, acq_rel, gpu, %arg0, %arg2
// SCALAR: %[[A:.*]] = tt.load %arg1 : !tt.ptr<f32>
// SCALAR-NOT: tt.store
// SCALAR: %[[B:.*]] = tt.load %arg1 : !tt.ptr<f32>
// SCALAR-NOT: tt.store
// SCALAR: %[[SUM:.*]] = arith.addf %[[A]], %[[B]]
// SCALAR-NOT: tt.store
// SCALAR: tt.return %[[SUM]] : f32

// CONST-LABEL: tt.func private @rev(
// CONST-COUNT-2: tt.atomic_rmw fadd
// CONST-NOT: tt.load
// CONST-NOT: tt.store
// CONST: tt.return

// All lanes alias the same output. Inactive lanes get zero.
tt.func @masked(%y: !tt.ptr<f32>, %x: tensor<8xf32>, %mask: tensor<8xi1>) {
  %ptrs = tt.splat %y : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %old = tt.atomic_rmw fadd, relaxed, gpu, %ptrs, %x, %mask : (tensor<8x!tt.ptr<f32>>, tensor<8xf32>, tensor<8xi1>) -> tensor<8xf32>
  tt.return
}
// MASK-LABEL: tt.func private @rev(
// MASK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf32>
// MASK: %[[PTR:.*]] = tt.splat %arg1
// MASK: tt.atomic_rmw fadd, relaxed, gpu,
// MASK: %[[DX:.*]] = tt.load %[[PTR]], %arg3, %[[ZERO]]
// MASK-NOT: tt.store
// MASK: tt.return %[[DX]] : tensor<8xf32>

tt.func @observed(%y: !tt.ptr<f32>, %x: f32) -> f32 {
  %old = tt.atomic_rmw fadd, relaxed, gpu, %y, %x : (!tt.ptr<f32>, f32) -> f32
  tt.return %old : f32
}
// OBSERVED: cannot differentiate an active atomic add return value

tt.func @exchange(%y: !tt.ptr<f32>, %x: f32) {
  %old = tt.atomic_rmw exch, relaxed, gpu, %y, %x : (!tt.ptr<f32>, f32) -> f32
  tt.return
}
// EXCHANGE: reverse mode only supports floating-point atomic add
