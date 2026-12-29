// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles noalias-args=0" | FileCheck %s --implicit-check-not=memref
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%dst, \[/%%src, [/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.descriptor_reduce add,/tt.descriptor_store/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles noalias-args=0" | FileCheck %s --implicit-check-not=memref --check-prefix=STORE
// RUN: sed 's/%%dst, \[/%%src, [/;s/tt.descriptor_reduce add,/tt.descriptor_store/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%out\[/%%host[/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles noalias-args=0" | FileCheck %s --check-prefix=KEEP

// CHECK-LABEL: tt.func @tiles(
// CHECK: %[[INPUT:.*]] = tt.make_tensor_descriptor %arg0
// CHECK: scf.for
// CHECK: %[[REV:.*]] = arith.subi
// CHECK: %[[I:.*]] = arith.muli %[[REV]]
// CHECK: %[[T:.*]] = tt.descriptor_load %[[INPUT]][%[[I]],
// CHECK: %[[V:.*]] = tt.trans %[[T]]
// CHECK: tt.descriptor_reduce add, {{.*}}, %[[V]]
// STORE-LABEL: tt.func @tiles(
// STORE: tt.descriptor_load
// STORE: tt.descriptor_store
// KEEP-LABEL: tt.func @tiles(
// KEEP: memref.alloc
// KEEP: memref.store
// KEEP: memref.load
tt.func @tiles(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %host: !tt.tensordesc<16x16xf32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c16 = arith.constant 16 : i32
  %c48 = arith.constant 48 : i32
  %unit = arith.constant 1 : i64
  %stride = arith.constant 16 : i64
  %input = tt.make_tensor_descriptor %src, [%c48, %c16], [%stride, %unit] : <f32>, <16x16xf32>
  %out = tt.make_tensor_descriptor %dst, [%c48, %c16], [%stride, %unit] : <f32>, <16x16xf32>
  %tape = memref.alloc() : memref<3xtensor<16x16xf32>>
  scf.for %i = %c0 to %c3 step %c1 : i32 {
    %slot = arith.index_castui %i : i32 to index
    %offset = arith.muli %i, %c16 : i32
    %x = tt.descriptor_load %input[%offset, %c0] : !tt.tensordesc<16x16xf32> -> tensor<16x16xf32>
    %v = tt.trans %x {order = array<i32: 1, 0>} : tensor<16x16xf32> -> tensor<16x16xf32>
    memref.store %v, %tape[%slot] : memref<3xtensor<16x16xf32>>
  }
  scf.for %j = %c0 to %c3 step %c1 : i32 {
    %r = arith.subi %c2, %j : i32
    %slot = arith.index_castui %r : i32 to index
    %v = memref.load %tape[%slot] : memref<3xtensor<16x16xf32>>
    %idx = arith.muli %j, %c16 : i32
    tt.descriptor_reduce add, %out[%idx, %c0], %v : !tt.tensordesc<16x16xf32>, tensor<16x16xf32>
  }
  memref.dealloc %tape : memref<3xtensor<16x16xf32>>
  tt.return
}
