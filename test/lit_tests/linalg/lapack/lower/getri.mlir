// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=cuda" %s | FileCheck %s --check-prefixes=CHECK,CUDA
// RUN: enzymexlamlir-opt --lower-enzymexla-lapack="backend=rocm" %s | FileCheck %s --check-prefixes=CHECK,ROCM

func.func @main(%arg0: tensor<4x3x3xf64>, %arg1: tensor<4x3xi32>) -> tensor<4x3x3xf64> {
  %0 = enzymexla.lapack.getri %arg0, %arg1 : (tensor<4x3x3xf64>, tensor<4x3xi32>) -> tensor<4x3x3xf64>
  return %0 : tensor<4x3x3xf64>
}

// inv(A) = inv(U) * inv(L) * P
// CHECK-LABEL: func.func @main(
// CUDA: %[[PERM:.+]] = stablehlo.custom_call @cu_lu_pivots_to_permutation(
// ROCM: %[[PERM:.+]] = stablehlo.custom_call @hip_lu_pivots_to_permutation(
// CHECK: %[[ROWS:.+]] = stablehlo.broadcast_in_dim %[[PERM]], dims = [0, 1] : (tensor<4x3xi32>) -> tensor<4x3x3xi32>
// CHECK: %[[COLUMNS:.+]] = stablehlo.iota dim = 2 : tensor<4x3x3xi32>
// CHECK: %[[EQ:.+]] = stablehlo.compare EQ, %[[ROWS]], %[[COLUMNS]]
// CHECK: %[[P:.+]] = stablehlo.convert %[[EQ]] : (tensor<4x3x3xi1>) -> tensor<4x3x3xf64>
// CHECK: %[[SOLVE:.+]] = "stablehlo.triangular_solve"(%arg0, %[[P]]) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = true}>
// CHECK: %[[INVERSE:.+]] = "stablehlo.triangular_solve"(%arg0, %[[SOLVE]]) <{left_side = true, lower = false, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}>
// CHECK: return %[[INVERSE]] :
