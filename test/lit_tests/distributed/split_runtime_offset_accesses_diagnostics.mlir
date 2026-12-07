// RUN: enzymexlamlir-opt %s --distributed-split-runtime-offset-accesses="static-offset-limit=256 summary=true" --verify-diagnostics | FileCheck %s

// A gather over the limit whose only large dimension is one it indexes, which
// is never cut, is left with a warning.
// expected-remark @below {{distributed-split-runtime-offset-accesses: split 0, left 1}}
module {
// CHECK-LABEL: func.func @negative_gather_indexed_dim
// CHECK: "stablehlo.gather"(%{{.*}}) {{.*}} slice_sizes = array<i64: 80, 4>
func.func @negative_gather_indexed_dim(%a: tensor<100x4xf32>, %i: tensor<5x1xi32>) -> tensor<5x80x4xf32> {
  // expected-warning @below {{distributed-split-runtime-offset-accesses: left stablehlo.gather whose static offset span of 1280 bytes is over the limit of 256: no one dimension can be cut to bring it under}}
  %g = "stablehlo.gather"(%a, %i) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 80, 4>}> : (tensor<100x4xf32>, tensor<5x1xi32>) -> tensor<5x80x4xf32>
  return %g : tensor<5x80x4xf32>
}
}
