// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=scatter_op_canon" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// A scatter into a flattened buffer along a grid of it: the update goes
// into the buffer it was flattened from, not a reshape back of the
// flattening.
func.func @grid_of_flattened(%x: tensor<3x4xf64>, %u: tensor<3x1xf64>) -> tensor<12xf64> {
  %flat = stablehlo.reshape %x : (tensor<3x4xf64>) -> tensor<12xf64>
  %iota = stablehlo.iota dim = 0 : tensor<3x1xi64>
  %four = stablehlo.constant dense<4> : tensor<3x1xi64>
  %one = stablehlo.constant dense<1> : tensor<3x1xi64>
  %m = stablehlo.multiply %iota, %four : tensor<3x1xi64>
  %idx = stablehlo.add %m, %one : tensor<3x1xi64>
  %0 = "stablehlo.scatter"(%flat, %idx, %u) <{indices_are_sorted = true, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = true}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<12xf64>, tensor<3x1xi64>, tensor<3x1xf64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// CHECK:  func.func @grid_of_flattened(%arg0: tensor<3x4xf64>, %arg1: tensor<3x1xf64>) -> tensor<12xf64> {
// CHECK-NEXT:   %c = stablehlo.constant dense<1> : tensor<i32>
// CHECK-NEXT:   %c_0 = stablehlo.constant dense<0> : tensor<i32>
// CHECK-NEXT:   %0 = stablehlo.transpose %arg1, dims = [0, 1] : (tensor<3x1xf64>) -> tensor<3x1xf64>
// CHECK-NEXT:   %1 = stablehlo.dynamic_update_slice %arg0, %0, %c_0, %c : (tensor<3x4xf64>, tensor<3x1xf64>, tensor<i32>, tensor<i32>) -> tensor<3x4xf64>
// CHECK-NEXT:   %2 = stablehlo.reshape %1 : (tensor<3x4xf64>) -> tensor<12xf64>
// CHECK-NEXT:   return %2 : tensor<12xf64>
// CHECK-NEXT: }

// Stays: single-index scatter with an update window larger than one element
// cannot be reshaped to a 1-element slice.
func.func @single_index_window_gt1(%x: tensor<6xf64>, %u: tensor<1x2xf64>) -> tensor<6xf64> {
  %i = stablehlo.constant dense<[1]> : tensor<1xi64>
  %s = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    %r = stablehlo.add %a, %b : tensor<f64>
    stablehlo.return %r : tensor<f64>
  }) : (tensor<6xf64>, tensor<1xi64>, tensor<1x2xf64>) -> tensor<6xf64>
  return %s : tensor<6xf64>
}

// CHECK-LABEL: func.func @single_index_window_gt1(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<6xf64>, %[[V1:[^ ,:)]+]]: tensor<1x2xf64>) -> tensor<6xf64> {
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.constant dense<1> : tensor<1xi64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = "stablehlo.scatter"(%[[V0]], %[[V2]], %[[V1]]) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
// CHECK-NEXT: ^bb0(%[[V4:[^ ,:)]+]]: tensor<f64>, %[[V5:[^ ,:)]+]]: tensor<f64>):
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.add %[[V4]], %[[V5]] : tensor<f64>
// CHECK-NEXT: stablehlo.return %[[V6]] : tensor<f64>
// CHECK-NEXT: }) : (tensor<6xf64>, tensor<1xi64>, tensor<1x2xf64>) -> tensor<6xf64>
// CHECK-NEXT: return %[[V3]] : tensor<6xf64>
// CHECK-NEXT: }

// Stays: single-index scatter with an empty update window.
func.func @single_index_window_empty(%x: tensor<6xf64>, %u: tensor<1x0xf64>) -> tensor<6xf64> {
  %i = stablehlo.constant dense<[1]> : tensor<1xi64>
  %s = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<6xf64>, tensor<1xi64>, tensor<1x0xf64>) -> tensor<6xf64>
  return %s : tensor<6xf64>
}

// CHECK-LABEL: func.func @single_index_window_empty(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<6xf64>, %[[V1:[^ ,:)]+]]: tensor<1x0xf64>) -> tensor<6xf64> {
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.constant dense<1> : tensor<1xi64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = "stablehlo.scatter"(%[[V0]], %[[V2]], %[[V1]]) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
// CHECK-NEXT: ^bb0(%[[V4:[^ ,:)]+]]: tensor<f64>, %[[V5:[^ ,:)]+]]: tensor<f64>):
// CHECK-NEXT: stablehlo.return %[[V5]] : tensor<f64>
// CHECK-NEXT: }) : (tensor<6xf64>, tensor<1xi64>, tensor<1x0xf64>) -> tensor<6xf64>
// CHECK-NEXT: return %[[V3]] : tensor<6xf64>
// CHECK-NEXT: }

// Stays without looping or leaking dead ops: variadic single-index scatter.
func.func @variadic_single_index(%x0: tensor<6xf64>, %x1: tensor<6xf64>, %u0: tensor<1xf64>, %u1: tensor<1xf64>) -> (tensor<6xf64>, tensor<6xf64>) {
  %i = stablehlo.constant dense<[1]> : tensor<1xi64>
  %s:2 = "stablehlo.scatter"(%x0, %x1, %i, %u0, %u1) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a0: tensor<f64>, %b0: tensor<f64>, %a1: tensor<f64>, %b1: tensor<f64>):
    %r0 = stablehlo.add %a0, %b0 : tensor<f64>
    %r1 = stablehlo.add %a1, %b1 : tensor<f64>
    stablehlo.return %r0, %r1 : tensor<f64>, tensor<f64>
  }) : (tensor<6xf64>, tensor<6xf64>, tensor<1xi64>, tensor<1xf64>, tensor<1xf64>) -> (tensor<6xf64>, tensor<6xf64>)
  return %s#0, %s#1 : tensor<6xf64>, tensor<6xf64>
}

// CHECK-LABEL: func.func @variadic_single_index(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<6xf64>, %[[V1:[^ ,:)]+]]: tensor<6xf64>, %[[V2:[^ ,:)]+]]: tensor<1xf64>, %[[V3:[^ ,:)]+]]: tensor<1xf64>) -> (tensor<6xf64>, tensor<6xf64>) {
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.constant dense<1> : tensor<1xi64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]]:2 = "stablehlo.scatter"(%[[V0]], %[[V1]], %[[V4]], %[[V2]], %[[V3]]) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
// CHECK-NEXT: ^bb0(%[[V6:[^ ,:)]+]]: tensor<f64>, %[[V7:[^ ,:)]+]]: tensor<f64>, %[[V8:[^ ,:)]+]]: tensor<f64>, %[[V9:[^ ,:)]+]]: tensor<f64>):
// CHECK-NEXT: %[[V10:[^ ,:)]+]] = stablehlo.add %[[V6]], %[[V7]] : tensor<f64>
// CHECK-NEXT: %[[V11:[^ ,:)]+]] = stablehlo.add %[[V8]], %[[V9]] : tensor<f64>
// CHECK-NEXT: stablehlo.return %[[V10]], %[[V11]] : tensor<f64>, tensor<f64>
// CHECK-NEXT: }) : (tensor<6xf64>, tensor<6xf64>, tensor<1xi64>, tensor<1xf64>, tensor<1xf64>) -> (tensor<6xf64>, tensor<6xf64>)
// CHECK-NEXT: return %[[V5]]#0, %[[V5]]#1 : tensor<6xf64>, tensor<6xf64>
// CHECK-NEXT: }

// Stays without looping or leaking dead ops: variadic iota-indexed scatter.
func.func @variadic_iota(%x0: tensor<6xf64>, %x1: tensor<6xf64>, %u0: tensor<3xf64>, %u1: tensor<3xf64>) -> (tensor<6xf64>, tensor<6xf64>) {
  %i = stablehlo.iota dim = 0 : tensor<3x1xi64>
  %s:2 = "stablehlo.scatter"(%x0, %x1, %i, %u0, %u1) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a0: tensor<f64>, %b0: tensor<f64>, %a1: tensor<f64>, %b1: tensor<f64>):
    %r0 = stablehlo.add %a0, %b0 : tensor<f64>
    %r1 = stablehlo.add %a1, %b1 : tensor<f64>
    stablehlo.return %r0, %r1 : tensor<f64>, tensor<f64>
  }) : (tensor<6xf64>, tensor<6xf64>, tensor<3x1xi64>, tensor<3xf64>, tensor<3xf64>) -> (tensor<6xf64>, tensor<6xf64>)
  return %s#0, %s#1 : tensor<6xf64>, tensor<6xf64>
}

// CHECK-LABEL: func.func @variadic_iota(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<6xf64>, %[[V1:[^ ,:)]+]]: tensor<6xf64>, %[[V2:[^ ,:)]+]]: tensor<3xf64>, %[[V3:[^ ,:)]+]]: tensor<3xf64>) -> (tensor<6xf64>, tensor<6xf64>) {
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.iota dim = 0 : tensor<3x1xi64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]]:2 = "stablehlo.scatter"(%[[V0]], %[[V1]], %[[V4]], %[[V2]], %[[V3]]) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
// CHECK-NEXT: ^bb0(%[[V6:[^ ,:)]+]]: tensor<f64>, %[[V7:[^ ,:)]+]]: tensor<f64>, %[[V8:[^ ,:)]+]]: tensor<f64>, %[[V9:[^ ,:)]+]]: tensor<f64>):
// CHECK-NEXT: %[[V10:[^ ,:)]+]] = stablehlo.add %[[V6]], %[[V7]] : tensor<f64>
// CHECK-NEXT: %[[V11:[^ ,:)]+]] = stablehlo.add %[[V8]], %[[V9]] : tensor<f64>
// CHECK-NEXT: stablehlo.return %[[V10]], %[[V11]] : tensor<f64>, tensor<f64>
// CHECK-NEXT: }) : (tensor<6xf64>, tensor<6xf64>, tensor<3x1xi64>, tensor<3xf64>, tensor<3xf64>) -> (tensor<6xf64>, tensor<6xf64>)
// CHECK-NEXT: return %[[V5]]#0, %[[V5]]#1 : tensor<6xf64>, tensor<6xf64>
// CHECK-NEXT: }
