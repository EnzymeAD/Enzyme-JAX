// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=sync outfn=rev argTys=enzyme_dup,enzyme_dup mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=sync outfn=fwd argTys=enzyme_dup,enzyme_dup mode=ForwardMode" --canonicalize | FileCheck %s --check-prefix=FWD

// Reverse the boundaries as well as the computation. The adjoint of a
// global read can write and the adjoint of a write can read. A warp-local
// barrier must keep its scope.
// CHECK-LABEL: tt.func private @rev(
// CHECK: ttg.barrier global_read
// CHECK: ttg.barrier warp local
// CHECK: tt.store
// CHECK: ttg.barrier all
// CHECK: ttg.barrier all
// CHECK: tt.load
// CHECK: ttg.barrier warp local
// CHECK: ttg.barrier global_read|global_write
// CHECK: tt.atomic_rmw
// CHECK: tt.return
// FWD-LABEL: tt.func private @fwd(
// FWD: ttg.barrier global_read
// FWD: ttg.barrier warp local
// FWD: ttg.barrier all
// FWD-NOT: ttg.barrier
// FWD: tt.return
tt.func @sync(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
  %x = tt.load %in : !tt.ptr<f32>
  ttg.barrier global_read
  ttg.barrier warp local
  tt.store %out, %x : !tt.ptr<f32>
  ttg.barrier all
  tt.return
}
