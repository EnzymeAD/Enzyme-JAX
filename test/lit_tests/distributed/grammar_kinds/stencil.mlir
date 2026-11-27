// RUN: enzymexlamlir-opt --verify-each --distributed-print-grammar-operators=sharding-types %s 2>&1 >/dev/null | FileCheck %s

// A stencil's axes are all custom-terminal: where a mesh digit holds one, the
// base case exchanges halos itself.
// CHECK: remark: grammar stencil axes {{.*}} signature [custom-terminal, custom-terminal] params {radius = 1 : i64, steps = 4 : i64}
// CHECK-NEXT: sharding types: [communicate, communicate]
func.func @stencil_two_dimensions(%a: tensor<64x32xf32>) -> tensor<64x32xf32> {
  %0 = distributed.Term "stencil"(%a) roles <([i, j])->([i, j]) {i=64, j=32}> params {radius = 1, steps = 4} : (tensor<64x32xf32>) -> tensor<64x32xf32>
  return %0 : tensor<64x32xf32>
}
