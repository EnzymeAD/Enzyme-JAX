// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=fold outfn=rev argTys=enzyme_dupnoneed,enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=fold outfn=rev argTys=enzyme_dup,enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/fadd, relaxed, gpu, %%y/fadd, acq_rel, gpu, %%y/' %s | enzymexlamlir-opt --enzyme-wrap="infn=fold outfn=rev argTys=enzyme_dupnoneed,enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=readback outfn=rev argTys=enzyme_dupnoneed,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=READ

// Two programs or lanes can add to the same address. Their reverse
// contributions read the same seed. Neither consumes it.
tt.func @fold(%y: !tt.ptr<f32>, %x: tensor<16xf32>, %mask: tensor<16xi1>) {
  %ptr = tt.splat %y : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %sum = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %add = arith.addf %l, %r : f32
    tt.reduce.return %add : f32
  }) : (tensor<16xf32>) -> f32
  %a = tt.atomic_rmw fadd, relaxed, gpu, %y, %sum : (!tt.ptr<f32>, f32) -> f32
  %b = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %x, %mask : (tensor<16x!tt.ptr<f32>>, tensor<16xf32>, tensor<16xi1>) -> tensor<16xf32>
  tt.return
}
// CHECK-LABEL: tt.func private @rev(
// CHECK-NOT: tt.atomic_rmw
// CHECK-NOT: tt.reduce
// CHECK: %[[PTR:.*]] = tt.splat %arg1
// CHECK: tt.load %[[PTR]], %arg3,
// CHECK-NOT: tt.store
// CHECK: tt.load %arg1
// CHECK-NOT: tt.store
// CHECK: arith.addf
// CHECK: tt.return
// KEEP-LABEL: tt.func private @rev(
// KEEP-COUNT-2: tt.atomic_rmw fadd
// KEEP: tt.return

tt.func @readback(%y: !tt.ptr<f32>, %x: f32) -> f32 {
  %a = tt.atomic_rmw fadd, relaxed, gpu, %y, %x : (!tt.ptr<f32>, f32) -> f32
  %s = tt.load %y : !tt.ptr<f32>
  %v = arith.mulf %s, %x : f32
  tt.return %v : f32
}
// READ-LABEL: tt.func private @rev(
// READ: tt.atomic_rmw fadd, relaxed, gpu, %arg0
// READ: tt.load %arg0
// READ: tt.return
