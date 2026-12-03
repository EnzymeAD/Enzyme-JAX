// RUN: enzymexlamlir-opt --verify-each --distributed-print-grammar-operators=sharding-types %s 2>&1 >/dev/null | FileCheck %s

// A rotate's rotated dimension's axes are custom-terminal: where a mesh digit
// holds one, the base case moves a strip between neighbouring devices itself.
// CHECK: remark: grammar rotate axes {{.*}} signature [custom-terminal] params {amount = 1 : i64, dimension = 0 : i64}
// CHECK-NEXT: sharding types: [communicate]
func.func @rotate_one_dimension(%a: tensor<16xf32>) -> tensor<16xf32> {
  %0 = distributed.Term "rotate"(%a) roles <([i])->([i]) {i=16}> params {amount = 1, dimension = 0} : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// Its batch dimensions are parallel, for any element type.
// CHECK: remark: grammar rotate axes {{.*}} signature [custom-terminal, parallel, parallel] params {amount = 15 : i64, dimension = 0 : i64}
// CHECK-NEXT: sharding types: [communicate, free, free]
func.func @rotate_batch(%a: tensor<16x8x4xcomplex<f32>>) -> tensor<16x8x4xcomplex<f32>> {
  %0 = distributed.Term "rotate"(%a) roles <([i, j, k])->([i, j, k]) {i=16, j=8, k=4}> params {amount = 15, dimension = 0} : (tensor<16x8x4xcomplex<f32>>) -> tensor<16x8x4xcomplex<f32>>
  return %0 : tensor<16x8x4xcomplex<f32>>
}

// The rotated dimension stays where it is, here between batch dimensions on
// both sides: its axis j alone is custom-terminal.
// CHECK: remark: grammar rotate axes {{.*}} signature [parallel, custom-terminal, parallel] params {amount = 3 : i64, dimension = 1 : i64}
// CHECK-NEXT: sharding types: [free, communicate, free]
func.func @rotate_inner_dimension(%a: tensor<4x16x8xf32>) -> tensor<4x16x8xf32> {
  %0 = distributed.Term "rotate"(%a) roles <([i, j, k])->([i, j, k]) {i=4, j=16, k=8}> params {amount = 3, dimension = 1} : (tensor<4x16x8xf32>) -> tensor<4x16x8xf32>
  return %0 : tensor<4x16x8xf32>
}
