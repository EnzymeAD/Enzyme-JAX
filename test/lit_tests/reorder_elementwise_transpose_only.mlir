// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reorder_elementwise_and_shape_op<16>(1);reshape_elementwise(1)},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s --check-prefix=ONLYTRANSPOSE
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reorder_elementwise_and_shape_op<16>(0)},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s --check-prefix=ALL

// With reshape_propagate = :up and transpose_propagate = :down,
// reorder_elementwise_and_shape_op<16>(1) only reorders transpose ops so it
// does not ping-pong with reshape_elementwise(1). With parameter 0 (default),
// both reshape and transpose move down past unary elementwise ops.
func.func @reorder_transpose_only(%x: tensor<4x10xcomplex<f64>>) -> (tensor<4x10x1xf64>, tensor<10x4xcomplex<f64>>) {
  %0 = stablehlo.reshape %x : (tensor<4x10xcomplex<f64>>) -> tensor<4x10x1xcomplex<f64>>
  %1 = stablehlo.imag %0 : (tensor<4x10x1xcomplex<f64>>) -> tensor<4x10x1xf64>
  %2 = stablehlo.transpose %x, dims = [1, 0] : (tensor<4x10xcomplex<f64>>) -> tensor<10x4xcomplex<f64>>
  %3 = stablehlo.exponential %2 : tensor<10x4xcomplex<f64>>
  return %1, %3 : tensor<4x10x1xf64>, tensor<10x4xcomplex<f64>>
}

// ONLYTRANSPOSE-LABEL: func.func @reorder_transpose_only(
// ONLYTRANSPOSE-SAME: %[[X:[^ ,:)]+]]: tensor<4x10xcomplex<f64>>)
// ONLYTRANSPOSE-NEXT: %[[R:[^ ,:)]+]] = stablehlo.reshape %[[X]] : (tensor<4x10xcomplex<f64>>) -> tensor<4x10x1xcomplex<f64>>
// ONLYTRANSPOSE-NEXT: %[[I:[^ ,:)]+]] = stablehlo.imag %[[R]] : (tensor<4x10x1xcomplex<f64>>) -> tensor<4x10x1xf64>
// ONLYTRANSPOSE-NEXT: %[[E:[^ ,:)]+]] = stablehlo.exponential %[[X]] : tensor<4x10xcomplex<f64>>
// ONLYTRANSPOSE-NEXT: %[[T:[^ ,:)]+]] = stablehlo.transpose %[[E]], dims = [1, 0] : (tensor<4x10xcomplex<f64>>) -> tensor<10x4xcomplex<f64>>
// ONLYTRANSPOSE-NEXT: return %[[I]], %[[T]]

// ALL-LABEL: func.func @reorder_transpose_only(
// ALL-SAME: %[[X:[^ ,:)]+]]: tensor<4x10xcomplex<f64>>)
// ALL-NEXT: %[[I:[^ ,:)]+]] = stablehlo.imag %[[X]] : (tensor<4x10xcomplex<f64>>) -> tensor<4x10xf64>
// ALL-NEXT: %[[R:[^ ,:)]+]] = stablehlo.reshape %[[I]] : (tensor<4x10xf64>) -> tensor<4x10x1xf64>
// ALL-NEXT: %[[E:[^ ,:)]+]] = stablehlo.exponential %[[X]] : tensor<4x10xcomplex<f64>>
// ALL-NEXT: %[[T:[^ ,:)]+]] = stablehlo.transpose %[[E]], dims = [1, 0] : (tensor<4x10xcomplex<f64>>) -> tensor<10x4xcomplex<f64>>
// ALL-NEXT: return %[[R]], %[[T]]
