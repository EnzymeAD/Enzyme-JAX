// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=elementwise_reshape_like;transpose_like_broadcast_elementwise(1)},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s --check-prefix=DOWNUP
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reorder_elementwise_and_shape_op<16>},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s --check-prefix=TDOWN

// Transpose-like broadcasts are governed by transpose propagation, not
// elementwise_reshape_like:
// - With reshape_propagate = :down and transpose_propagate = :up (DOWNUP),
//   elementwise_reshape_like skips the transpose-like broadcast so it does not
//   cycle with transpose_like_broadcast_elementwise(1), while still moving
//   reshapes down.
// - With transpose_propagate = :down (TDOWN), reorder_elementwise_and_shape_op
//   moves the transpose-like broadcast down past unary elementwise ops.
func.func @transpose_like_broadcast_elementwise(%x: tensor<4x10xcomplex<f64>>) -> (tensor<4x10x1xf64>, tensor<10x4x1xcomplex<f64>>) {
  %0 = stablehlo.reshape %x : (tensor<4x10xcomplex<f64>>) -> tensor<4x10x1xcomplex<f64>>
  %1 = stablehlo.imag %0 : (tensor<4x10x1xcomplex<f64>>) -> tensor<4x10x1xf64>
  %2 = stablehlo.broadcast_in_dim %x, dims = [1, 0] : (tensor<4x10xcomplex<f64>>) -> tensor<10x4x1xcomplex<f64>>
  %3 = stablehlo.exponential %2 : tensor<10x4x1xcomplex<f64>>
  return %1, %3 : tensor<4x10x1xf64>, tensor<10x4x1xcomplex<f64>>
}

// DOWNUP-LABEL: func.func @transpose_like_broadcast_elementwise(
// DOWNUP-SAME: %[[X:[^ ,:)]+]]: tensor<4x10xcomplex<f64>>)
// DOWNUP-NEXT: %[[I:[^ ,:)]+]] = stablehlo.imag %[[X]] : (tensor<4x10xcomplex<f64>>) -> tensor<4x10xf64>
// DOWNUP-NEXT: %[[R:[^ ,:)]+]] = stablehlo.reshape %[[I]] : (tensor<4x10xf64>) -> tensor<4x10x1xf64>
// DOWNUP-NEXT: %[[B:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[X]], dims = [1, 0] : (tensor<4x10xcomplex<f64>>) -> tensor<10x4x1xcomplex<f64>>
// DOWNUP-NEXT: %[[E:[^ ,:)]+]] = stablehlo.exponential %[[B]] : tensor<10x4x1xcomplex<f64>>
// DOWNUP-NEXT: return %[[R]], %[[E]]

// TDOWN-LABEL: func.func @transpose_like_broadcast_elementwise(
// TDOWN-SAME: %[[X:[^ ,:)]+]]: tensor<4x10xcomplex<f64>>)
// TDOWN-NEXT: %[[I:[^ ,:)]+]] = stablehlo.imag %[[X]] : (tensor<4x10xcomplex<f64>>) -> tensor<4x10xf64>
// TDOWN-NEXT: %[[R:[^ ,:)]+]] = stablehlo.reshape %[[I]] : (tensor<4x10xf64>) -> tensor<4x10x1xf64>
// TDOWN-NEXT: %[[E:[^ ,:)]+]] = stablehlo.exponential %[[X]] : tensor<4x10xcomplex<f64>>
// TDOWN-NEXT: %[[B:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[E]], dims = [1, 0] : (tensor<4x10xcomplex<f64>>) -> tensor<10x4x1xcomplex<f64>>
// TDOWN-NEXT: return %[[R]], %[[B]]
