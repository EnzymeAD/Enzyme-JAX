// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=tpu})" %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=tpu},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=OPT

// TPU's LuDecomposition guards zero pivots against division by zero, so LAPACK
// `info` is the 1-based index of the first zero entry on the min(m, n) diagonal
// of U, or 0 if every diagonal entry is nonzero.

// CHECK-LABEL: func.func @wide
// CHECK:         %[[LU:.+]]:3 = stablehlo.custom_call @LuDecomposition(%arg0) : (tensor<4x6xf32>) -> (tensor<4x6xf32>, tensor<4xi32>, tensor<4xi32>)
// CHECK:         %[[GIDX:.+]] = stablehlo.iota dim = 0 : tensor<4x2xi32>
// CHECK:         %[[DIAG:.+]] = "stablehlo.gather"(%[[LU]]#0, %[[GIDX]]) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = true, slice_sizes = array<i64: 1, 1>}> : (tensor<4x6xf32>, tensor<4x2xi32>) -> tensor<4xf32>
// CHECK:         %[[ISZERO:.+]] = stablehlo.compare EQ, %[[DIAG]], %{{.+}}, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// CHECK:         %[[IDX:.+]] = stablehlo.iota dim = 0 : tensor<4xui32>
// CHECK:         %[[CAND:.+]] = stablehlo.select %[[ISZERO]], %[[IDX]], %{{.+}} : tensor<4xi1>, tensor<4xui32>
// CHECK:         %[[MIN:.+]] = stablehlo.reduce(%[[CAND]] init: %{{.+}}) applies stablehlo.minimum across dimensions = [0] : (tensor<4xui32>, tensor<ui32>) -> tensor<ui32>
// CHECK:         %[[ONEBASED:.+]] = stablehlo.add %[[MIN]], %{{.+}} : tensor<ui32>
// CHECK:         %[[INFO:.+]] = stablehlo.convert %[[ONEBASED]] : (tensor<ui32>) -> tensor<i32>
// CHECK:         return %[[INFO]] : tensor<i32>
func.func @wide(%arg0: tensor<4x6xf32>) -> tensor<i32> {
  %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<4x6xf32>) -> (tensor<4x6xf32>, tensor<4xi32>, tensor<4xi32>, tensor<i32>)
  return %0#3 : tensor<i32>
}

// CHECK-LABEL: func.func @complex_i64
// CHECK:         %[[LU:.+]]:3 = stablehlo.custom_call @LuDecomposition(%arg0) : (tensor<4x4xcomplex<f32>>) -> (tensor<4x4xcomplex<f32>>, tensor<4xi32>, tensor<4xi32>)
// CHECK:         %[[GIDX:.+]] = stablehlo.iota dim = 0 : tensor<4x2xi32>
// CHECK:         %[[RE:.+]] = stablehlo.real %[[LU]]#0 : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xf32>
// CHECK:         %[[RDIAG:.+]] = "stablehlo.gather"(%[[RE]], %[[GIDX]]) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = true, slice_sizes = array<i64: 1, 1>}> : (tensor<4x4xf32>, tensor<4x2xi32>) -> tensor<4xf32>
// CHECK:         %[[RZ:.+]] = stablehlo.compare EQ, %[[RDIAG]], %{{.+}}, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// CHECK:         %[[IM:.+]] = stablehlo.imag %[[LU]]#0 : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xf32>
// CHECK:         %[[IDIAG:.+]] = "stablehlo.gather"(%[[IM]], %[[GIDX]]) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = true, slice_sizes = array<i64: 1, 1>}> : (tensor<4x4xf32>, tensor<4x2xi32>) -> tensor<4xf32>
// CHECK:         %[[IZ:.+]] = stablehlo.compare EQ, %[[IDIAG]], %{{.+}}, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// CHECK:         %[[ISZERO:.+]] = stablehlo.and %[[RZ]], %[[IZ]] : tensor<4xi1>
// CHECK:         %[[MIN:.+]] = stablehlo.reduce(%{{.+}} init: %{{.+}}) applies stablehlo.minimum across dimensions = [0] : (tensor<4xui32>, tensor<ui32>) -> tensor<ui32>
// CHECK:         %[[ONEBASED:.+]] = stablehlo.add %[[MIN]], %{{.+}} : tensor<ui32>
// CHECK:         %[[INFO64:.+]] = stablehlo.convert %[[ONEBASED]] : (tensor<ui32>) -> tensor<i64>
// CHECK:         return %[[INFO64]] : tensor<i64>
//
// OPT-LABEL:   func.func @complex_i64
// OPT-NOT:       stablehlo.concatenate
// OPT:           return %{{.+}} : tensor<i64>
func.func @complex_i64(%arg0: tensor<4x4xcomplex<f32>>) -> tensor<i64> {
  %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<4x4xcomplex<f32>>) -> (tensor<4x4xcomplex<f32>>, tensor<4xi64>, tensor<4xi64>, tensor<i64>)
  return %0#3 : tensor<i64>
}

// CHECK-LABEL: func.func @batched_complex
// CHECK:         %[[LU:.+]]:3 = stablehlo.custom_call @LuDecomposition(%arg0) : (tensor<4x3x64x64xcomplex<f32>>) -> (tensor<4x3x64x64xcomplex<f32>>, tensor<4x3x64xi32>, tensor<4x3x64xi32>)
// CHECK:         %[[GIDX:.+]] = stablehlo.iota dim = 2 : tensor<4x3x64x2xi32>
// CHECK:         %[[RE:.+]] = stablehlo.real %[[LU]]#0 : (tensor<4x3x64x64xcomplex<f32>>) -> tensor<4x3x64x64xf32>
// CHECK:         %[[RDIAG:.+]] = "stablehlo.gather"(%[[RE]], %[[GIDX]]) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [2, 3], operand_batching_dims = [0, 1], start_indices_batching_dims = [0, 1], start_index_map = [2, 3], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1, 1>}> : (tensor<4x3x64x64xf32>, tensor<4x3x64x2xi32>) -> tensor<4x3x64xf32>
// CHECK:         %[[IM:.+]] = stablehlo.imag %[[LU]]#0 : (tensor<4x3x64x64xcomplex<f32>>) -> tensor<4x3x64x64xf32>
// CHECK:         %[[IDIAG:.+]] = "stablehlo.gather"(%[[IM]], %[[GIDX]]) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [2, 3], operand_batching_dims = [0, 1], start_indices_batching_dims = [0, 1], start_index_map = [2, 3], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1, 1>}> : (tensor<4x3x64x64xf32>, tensor<4x3x64x2xi32>) -> tensor<4x3x64xf32>
// CHECK:         %[[MIN:.+]] = stablehlo.reduce(%{{.+}} init: %{{.+}}) applies stablehlo.minimum across dimensions = [2] : (tensor<4x3x64xui32>, tensor<ui32>) -> tensor<4x3xui32>
// CHECK:         %[[ONEBASED:.+]] = stablehlo.add %[[MIN]], %{{.+}} : tensor<4x3xui32>
// CHECK:         %[[INFO:.+]] = stablehlo.convert %[[ONEBASED]] : (tensor<4x3xui32>) -> tensor<4x3xi32>
// CHECK:         return %[[INFO]] : tensor<4x3xi32>
//
// OPT-LABEL:   func.func @batched_complex
// OPT-NOT:       stablehlo.concatenate
// OPT:           "stablehlo.gather"{{.*}}operand_batching_dims = [0, 1], start_indices_batching_dims = [0, 1]
// OPT:           return %{{.+}} : tensor<4x3xi32>
func.func @batched_complex(%arg0: tensor<4x3x64x64xcomplex<f32>>) -> tensor<4x3xi32> {
  %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<4x3x64x64xcomplex<f32>>) -> (tensor<4x3x64x64xcomplex<f32>>, tensor<4x3x64xi32>, tensor<4x3x64xi32>, tensor<4x3xi32>)
  return %0#3 : tensor<4x3xi32>
}

// CHECK-LABEL: func.func @empty_rows
// CHECK:         %[[ZERO:.+]] = stablehlo.constant dense<0> : tensor<2xi32>
// CHECK-NOT:     stablehlo.gather
// CHECK-NOT:     stablehlo.reduce
// CHECK:         return %[[ZERO]] : tensor<2xi32>
func.func @empty_rows(%arg0: tensor<2x0x4xf32>) -> tensor<2xi32> {
  %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<2x0x4xf32>) -> (tensor<2x0x4xf32>, tensor<2x0xi32>, tensor<2x0xi32>, tensor<2xi32>)
  return %0#3 : tensor<2xi32>
}

// CHECK-LABEL: func.func @zero_batch
// CHECK:         %[[ZERO:.+]] = stablehlo.constant dense<0> : tensor<0xi32>
// CHECK-NOT:     stablehlo.gather
// CHECK-NOT:     stablehlo.reduce
// CHECK:         return %[[ZERO]] : tensor<0xi32>
func.func @zero_batch(%arg0: tensor<0x4x4xf32>) -> tensor<0xi32> {
  %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<0x4x4xf32>) -> (tensor<0x4x4xf32>, tensor<0x4xi32>, tensor<0x4xi32>, tensor<0xi32>)
  return %0#3 : tensor<0xi32>
}

// CHECK-LABEL: func.func @unused_info
// CHECK:         %[[LU:.+]]:3 = stablehlo.custom_call @LuDecomposition(%arg0)
// CHECK-NOT:     stablehlo.gather
// CHECK-NOT:     stablehlo.reduce
// CHECK:         return %[[LU]]#0 : tensor<4x4xf32>
func.func @unused_info(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %0:4 = enzymexla.lapack.getrf %arg0 : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4xi32>, tensor<4xi32>, tensor<i32>)
  return %0#0 : tensor<4x4xf32>
}
