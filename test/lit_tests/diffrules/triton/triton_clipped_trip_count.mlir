// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tail gradient-args=0 gradient-grid=3,1,1 gradient-constants=1,6,2,4 zeroed-args=0" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tail gradient-args=0 gradient-grid=3,1,1 gradient-constants=1,6,2,5 zeroed-args=0" | FileCheck %s --check-prefix=GAP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tail gradient-args=0 gradient-grid=3,1,1 gradient-constants=1,6,2,3 zeroed-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tail gradient-args=0 gradient-grid=3,1,1 gradient-constants=1,6,2,2147483647 zeroed-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tail gradient-args=0 gradient-grid=3,1,1 gradient-constants=2,4 zeroed-args=0" | FileCheck %s --check-prefix=UNKNOWN
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tail gradient-args=0 gradient-grid=3,1,1 gradient-constants=1,12,2,4 zeroed-args=0" | FileCheck %s --check-prefix=FULL
// RUN: sed 's/minsi %remaining, %c4/minsi %c4, %remaining/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tail gradient-args=0 gradient-grid=3,1,1 gradient-constants=1,6,2,4 zeroed-args=0" | FileCheck %s

// The three programs visit 4, 2 and 0 rows. The trip count used to
// reverse the iteration must refer to that program's actual upper bound.
// CHECK-LABEL: tt.func @tail(
// CHECK-SAME: enzyme.written_elements = 24 : i64
// CHECK: scf.for
// CHECK: arith.cmpi slt
// CHECK-NOT: tt.atomic_rmw
// CHECK: tt.store %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} :
// CHECK: tt.return
// FULL-LABEL: tt.func @tail(
// FULL-SAME: enzyme.written_elements = 48 : i64
// FULL-NOT: tt.atomic_rmw
// FULL: tt.store
// GAP-LABEL: tt.func @tail(
// GAP-NOT: enzyme.written_elements
// GAP: tt.store
// KEEP-LABEL: tt.func @tail(
// KEEP-NOT: enzyme.written_elements
// KEEP: tt.atomic_rmw
// UNKNOWN-LABEL: tt.func @tail(
// UNKNOWN-NOT: enzyme.written_elements
// UNKNOWN: arith.cmpi slt
// UNKNOWN: tt.atomic_rmw
tt.func @tail(%p: !tt.ptr<f16>, %n: i32, %pitch: i32, %v: tensor<4xf16>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %id = tt.get_program_id x : i32
  %start = arith.muli %id, %c4 : i32
  %base = arith.muli %id, %pitch : i32
  %remaining = arith.subi %n, %start : i32
  %stop = arith.minsi %remaining, %c4 : i32
  %count = arith.maxsi %stop, %c0 : i32
  %last = arith.subi %count, %c1 : i32
  %end = arith.subi %stop, %c1 : i32
  %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %ptr = tt.splat %p : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
  scf.for %i = %c0 to %stop step %c1 : i32 {
    %rev = arith.subi %last, %i : i32
    %row = arith.subi %end, %rev : i32
    %r = arith.addi %base, %row : i32
    %stride = arith.muli %r, %c4 : i32
    %offset = tt.splat %stride : i32 -> tensor<4xi32>
    %index = arith.addi %offset, %range : tensor<4xi32>
    %a = tt.addptr %ptr, %index : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %valid = arith.cmpi slt, %i, %remaining : i32
    %mask = tt.splat %valid : i1 -> tensor<4xi1>
    %unused = tt.atomic_rmw fadd, relaxed, gpu, %a, %v, %mask : (tensor<4x!tt.ptr<f16>>, tensor<4xf16>, tensor<4xi1>) -> tensor<4xf16>
  }
  tt.return
}
