// RUN: enzymexlamlir-opt --verify-each --distributed-print-grammar-operators=sharding-types %s 2>&1 >/dev/null | FileCheck %s

// A stencil's data axes are custom-terminal: where a mesh digit holds one,
// the base case exchanges halos itself. Its kernel's axes are local, since
// every device needs the whole kernel.
// CHECK: remark: grammar stencil axes {{.*}} signature [custom-terminal, custom-terminal, local, local] params {radius = 1 : i64, steps = 4 : i64}
// CHECK-NEXT: sharding types: [communicate, communicate, localize, localize]
func.func @stencil_two_dimensions(%a: tensor<64x32xf32>, %k: tensor<3x3xf32>) -> tensor<64x32xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 4} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  return %0 : tensor<64x32xf32>
}

// A stencil's batch dimensions, after its spatial ones, are parallel.
// CHECK: remark: grammar stencil axes {{.*}} signature [custom-terminal, parallel, local] params {radius = 1 : i64, steps = 1 : i64}
// CHECK-NEXT: sharding types: [communicate, free, localize]
func.func @stencil_batch(%a: tensor<64x4xf32>, %k: tensor<3xf32>) -> tensor<64x4xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k])->([i, j]) {i=64, j=4, k=3}> params {radius = 1, steps = 1} : (tensor<64x4xf32>, tensor<3xf32>) -> tensor<64x4xf32>
  return %0 : tensor<64x4xf32>
}
