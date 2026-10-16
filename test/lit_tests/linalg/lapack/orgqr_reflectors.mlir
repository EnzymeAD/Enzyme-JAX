// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=CPU

// `k` is the number of elementary reflectors, i.e. the length of `tau`, which
// can be smaller than the number of columns

module {
  func.func @main(%arg0: tensor<64x32xf32>, %arg1: tensor<16xf32>) -> tensor<64x32xf32> {
      %0 = enzymexla.lapack.orgqr %arg0, %arg1 : (tensor<64x32xf32>, tensor<16xf32>) -> tensor<64x32xf32>
      return %0 : tensor<64x32xf32>
  }
}

// CPU-DAG:    %[[LAYOUT:.+]] = stablehlo.constant dense<102> : tensor<i64>
// CPU-DAG:    %[[M:.+]] = stablehlo.constant dense<64> : tensor<i64>
// CPU-DAG:    %[[N:.+]] = stablehlo.constant dense<32> : tensor<i64>
// CPU-DAG:    %[[K:.+]] = stablehlo.constant dense<16> : tensor<i64>
// CPU:    enzymexla.jit_call @enzymexla_wrapper_lapacke_sorgqr_ (%[[LAYOUT]], %[[M]], %[[N]], %[[K]], %arg0, %[[M]], %arg1)
