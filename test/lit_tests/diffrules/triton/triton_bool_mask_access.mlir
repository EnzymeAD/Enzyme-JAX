// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse noalias-args=2 saved-output-args=2 zeroed-args=0 width-args=1 row-width=4 column-tiles=1" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=reverse noalias-args=2" | FileCheck %s --check-prefix=ORDINARY

// Triton reads a boolean mask as a byte. It does not alias the saved
// output or the gradient. Drop the saved store and write the gradient directly.
// CHECK-LABEL: tt.func @reverse(
// CHECK: tt.bitcast
// CHECK: tt.load
// CHECK-NOT: tt.store
// CHECK-NOT: tt.atomic_rmw
// CHECK: tt.store {{.*}}tensor<4x!tt.ptr<bf16>>
// CHECK-NEXT: tt.return
// ORDINARY-LABEL: tt.func @reverse(
// ORDINARY: tt.store
// ORDINARY: tt.atomic_rmw
tt.func @reverse(%dx: !tt.ptr<bf16>, %stride: i32, %y: !tt.ptr<i8>,
                 %mask: !tt.ptr<i1>, %g: tensor<4xbf16>) {
  %pid = tt.get_program_id x : i32
  %flag = tt.addptr %mask, %pid : !tt.ptr<i1>, i32
  %byte = tt.bitcast %flag : !tt.ptr<i1> -> !tt.ptr<i8>
  %v = tt.load %byte : !tt.ptr<i8>
  %out = tt.addptr %y, %pid : !tt.ptr<i8>, i32
  tt.store %out, %v : !tt.ptr<i8>
  %zero = arith.constant 0 : i8
  %keep = arith.cmpi ne, %v, %zero : i8
  %zeros = arith.constant dense<0.0> : tensor<4xbf16>
  %seed = arith.select %keep, %g, %zeros : tensor<4xbf16>
  %r = arith.extsi %pid : i32 to i64
  %s = arith.extsi %stride : i32 to i64
  %off = arith.muli %s, %r : i64
  %row = tt.addptr %dx, %off : !tt.ptr<bf16>, i64
  %base = tt.splat %row : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %ptr = tt.addptr %base, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
  %unused = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %seed : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
  tt.return
}
