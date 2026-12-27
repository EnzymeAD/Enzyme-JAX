// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=update gradient-args=0,1 gradient-grid=2,1,1 cuda-atomic-add=true" | FileCheck %s --implicit-check-not=tt.atomic_rmw
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=update gradient-args=0,1 gradient-grid=2,1,1 zeroed-args=0,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=FRESH --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/arith.addi %%base, %%iv/arith.addi %%base, %%one/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=update gradient-args=0,1 gradient-grid=2,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP

// The two old values are independent of the work which computes the
// increments. The mask follows the first address and precedes the second.
// CHECK-LABEL: tt.func public @update(
// CHECK: scf.for
// CHECK: %[[P:.*]] = tt.addptr
// CHECK: %[[M:.*]] = arith.cmpi slt
// CHECK: %[[A:.*]] = tt.load %[[P]], %[[M]]
// CHECK: %[[Q:.*]] = tt.addptr
// CHECK: %[[B:.*]] = tt.load %[[Q]], %[[M]]
// CHECK: %[[IN:.*]] = tt.load
// CHECK: %[[X:.*]] = arith.mulf %[[IN]], %[[IN]]
// CHECK: tt.elementwise_inline_asm {{.*}} %[[A]], %[[X]]
// CHECK: tt.store %[[P]], {{.*}}, %[[M]]
// CHECK: tt.elementwise_inline_asm {{.*}} %[[B]], %[[IN]]
// CHECK: tt.store %[[Q]], {{.*}}, %[[M]]
// FRESH-LABEL: tt.func public @update(
// FRESH: scf.for
// FRESH: tt.load
// FRESH-NOT: tt.load
// FRESH: tt.return
// KEEP-LABEL: tt.func public @update(
// KEEP: scf.for
// KEEP: tt.load
// KEEP-NOT: tt.load
// KEEP-COUNT-2: tt.atomic_rmw
tt.func public @update(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %x: !tt.ptr<f16>) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %three = arith.constant 3 : i32
  %width = arith.constant 32 : i32
  %limit = arith.constant dense<181> : tensor<32xi32>
  %pad = arith.constant dense<0.000000e+00> : tensor<32xf16>
  %id = tt.get_program_id x : i32
  %base = arith.muli %id, %three : i32
  %pa = tt.splat %a : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
  %pb = tt.splat %b : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
  %px = tt.splat %x : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
  %lane = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  scf.for %iv = %zero to %three step %one : i32 {
    %tile = arith.addi %base, %iv : i32
    %offset = arith.muli %tile, %width : i32
    %start = tt.splat %offset : i32 -> tensor<32xi32>
    %i = arith.addi %start, %lane : tensor<32xi32>
    %p = tt.addptr %pa, %i : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %m = arith.cmpi slt, %i, %limit : tensor<32xi32>
    %q = tt.addptr %pb, %i : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %r = tt.addptr %px, %i : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %in = tt.load %r, %m, %pad : tensor<32x!tt.ptr<f16>>
    %v = arith.mulf %in, %in : tensor<32xf16>
    %va = tt.atomic_rmw fadd, relaxed, gpu, %p, %v, %m : (tensor<32x!tt.ptr<f16>>, tensor<32xf16>, tensor<32xi1>) -> tensor<32xf16>
    %vb = tt.atomic_rmw fadd, relaxed, gpu, %q, %in, %m : (tensor<32x!tt.ptr<f16>>, tensor<32xf16>, tensor<32xi1>) -> tensor<32xf16>
  }
  tt.return
}
