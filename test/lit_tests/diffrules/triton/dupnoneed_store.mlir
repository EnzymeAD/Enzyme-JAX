// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=tile outfn=rev argTys=enzyme_dupnoneed,enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=TILE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=tile outfn=rev argTys=enzyme_dup,enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=scalar outfn=rev argTys=enzyme_dupnoneed,enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=SCALAR
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=readback outfn=rev argTys=enzyme_dupnoneed,enzyme_active,enzyme_dup mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=READ
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=atomic outfn=rev argTys=enzyme_dupnoneed,enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=ATOMIC
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=tile outfn=rev argTys=enzyme_dupnoneed,enzyme_active,enzyme_const mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=BORROW
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=scalar outfn=rev argTys=enzyme_dupnoneed,enzyme_active mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=SCALAR-SEED
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=atomic outfn=rev argTys=enzyme_dupnoneed,enzyme_active mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=ATOMIC
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=readback outfn=rev argTys=enzyme_dupnoneed,enzyme_active,enzyme_dup mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=READ
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=twice outfn=rev argTys=enzyme_dupnoneed,enzyme_active mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=TWICE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=repeat outfn=rev argTys=enzyme_dupnoneed,enzyme_active mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=LOOP

// Only the output shadow is addressed. The seed load and clear stay masked.
tt.func @tile(%out: !tt.ptr<f32>, %x: tensor<4xf32>, %mask: tensor<4xi1>) {
  %base = tt.splat %out : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %i = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %p = tt.addptr %base, %i : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  tt.store %p, %x, %mask : tensor<4x!tt.ptr<f32>>
  tt.return
}
// TILE-LABEL: tt.func private @rev(
// TILE-NOT: tt.splat %arg0
// TILE: %[[BASE:.*]] = tt.splat %arg1
// TILE: %[[P:.*]] = tt.addptr %[[BASE]]
// TILE-NOT: tt.store
// TILE: %[[G:.*]] = tt.load %[[P]], %arg3
// TILE: tt.store %[[P]], {{.*}}, %arg3
// TILE-NOT: tt.store
// TILE: tt.return %[[G]]
// BORROW-LABEL: tt.func private @rev(
// BORROW-NOT: tt.store
// BORROW: %[[G:.*]] = tt.load %{{.*}}, %arg3
// BORROW-NOT: gpu.barrier
// BORROW-NOT: tt.store
// BORROW: tt.return %[[G]]
// KEEP-LABEL: tt.func private @rev(
// KEEP: %[[BASE:.*]] = tt.splat %arg0
// KEEP: %[[P:.*]] = tt.addptr %[[BASE]]
// KEEP: tt.store %[[P]], %arg2, %arg3
// KEEP: tt.load
// KEEP: tt.store

tt.func @scalar(%out: !tt.ptr<f32>, %x: f32) {
  tt.store %out, %x : !tt.ptr<f32>
  tt.return
}
// SCALAR-SEED-LABEL: tt.func private @rev(
// SCALAR-SEED: %[[G:.*]] = tt.load %arg1
// SCALAR-SEED-NOT: gpu.barrier
// SCALAR-SEED-NOT: tt.store
// SCALAR-SEED: tt.return %[[G]]
// SCALAR-LABEL: tt.func private @rev(
// SCALAR-NOT: tt.store
// SCALAR: %[[G:.*]] = tt.load %arg1
// SCALAR: tt.store %arg1
// SCALAR: tt.return %[[G]]

// A non-store use through a different pointer path keeps the primal.
tt.func @readback(%out: !tt.ptr<f32>, %x: f32, %other: !tt.ptr<f32>) {
  tt.store %out, %x : !tt.ptr<f32>
  %c1 = arith.constant 1 : i32
  %p = tt.addptr %out, %c1 : !tt.ptr<f32>, i32
  %y = tt.load %p : !tt.ptr<f32>
  tt.store %other, %y : !tt.ptr<f32>
  tt.return
}
// READ-LABEL: tt.func private @rev(
// READ: tt.store %arg0, %arg2
// READ: tt.load
// READ: tt.store %arg4
// READ: tt.store %arg1

tt.func @atomic(%out: !tt.ptr<f32>, %x: f32) {
  tt.store %out, %x : !tt.ptr<f32>
  %a = tt.atomic_rmw fadd, acq_rel, gpu, %out, %x : (!tt.ptr<f32>, f32) -> f32
  tt.return
}
// ATOMIC-LABEL: tt.func private @rev(
// ATOMIC: tt.store %arg0, %arg2
// ATOMIC: tt.atomic_rmw fadd, acq_rel, gpu, %arg0, %arg2
// ATOMIC: tt.store %arg1


// Only the last assignment receives the incoming seed.
tt.func @twice(%out: !tt.ptr<f32>, %x: f32) {
  tt.store %out, %x : !tt.ptr<f32>
  tt.store %out, %x : !tt.ptr<f32>
  tt.return
}
// TWICE-LABEL: tt.func private @rev(
// TWICE: tt.load %arg1
// TWICE: tt.store %arg1
// TWICE: tt.load %arg1

// A single syntactic store may execute multiple times.
tt.func @repeat(%out: !tt.ptr<f32>, %x: f32) {
  %lo = arith.constant 0 : i32
  %hi = arith.constant 2 : i32
  %step = arith.constant 1 : i32
  scf.for %i = %lo to %hi step %step : i32 {
    tt.store %out, %x : !tt.ptr<f32>
  }
  tt.return
}
// LOOP-LABEL: tt.func private @rev(
// LOOP: scf.for
// LOOP: tt.load
// LOOP: tt.store
