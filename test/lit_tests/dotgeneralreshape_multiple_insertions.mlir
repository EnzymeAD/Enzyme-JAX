// RUN: enzymexlamlir-opt --split-input-file --pass-pipeline='builtin.module(enzyme-hlo-generate-td{patterns=dot_general_reshape},transform-interpreter,enzyme-hlo-remove-transform)' %s | FileCheck %s

// Regression tests for DotGeneralReshape::adjustDimsForInsertion when multiple
// unit dimensions are inserted before a contracting or batching dimension
// (https://github.com/EnzymeAD/Reactant.jl/issues/4098).

// Three leading unit insertions before the only contracting axis (dim 3 -> 0).
// Previously adjusted to 1, failing verification as out of range [0, 1).
func.func @lhs_three_leading_insertions_rank1(%x: tensor<4xf64>, %y: tensor<4xf64>) -> tensor<1x1x1xf64> {
  %0 = stablehlo.reshape %x : (tensor<4xf64>) -> tensor<1x1x1x4xf64>
  %1 = stablehlo.dot_general %0, %y, contracting_dims = [3] x [0] : (tensor<1x1x1x4xf64>, tensor<4xf64>) -> tensor<1x1x1xf64>
  return %1 : tensor<1x1x1xf64>
}

// CHECK-LABEL: func.func @lhs_three_leading_insertions_rank1
// CHECK-SAME:    (%[[X:.*]]: tensor<4xf64>, %[[Y:.*]]: tensor<4xf64>) -> tensor<1x1x1xf64>
// CHECK-NEXT:    %[[DOT:.*]] = stablehlo.dot_general %[[X]], %[[Y]], contracting_dims = [0] x [0] : (tensor<4xf64>, tensor<4xf64>) -> tensor<f64>
// CHECK-NEXT:    %[[RES:.*]] = stablehlo.reshape %[[DOT]] : (tensor<f64>) -> tensor<1x1x1xf64>
// CHECK-NEXT:    return %[[RES]] : tensor<1x1x1xf64>

// -----

// Three leading unit insertions before axis 0 of a 4x4 matrix (dim 3 -> 0).
// Previously adjusted to 1, silently contracting the wrong axis.
func.func @lhs_three_leading_insertions_wrong_axis(%x: tensor<4x4xf64>, %y: tensor<4xf64>) -> tensor<1x1x1x4xf64> {
  %0 = stablehlo.reshape %x : (tensor<4x4xf64>) -> tensor<1x1x1x4x4xf64>
  %1 = stablehlo.dot_general %0, %y, contracting_dims = [3] x [0] : (tensor<1x1x1x4x4xf64>, tensor<4xf64>) -> tensor<1x1x1x4xf64>
  return %1 : tensor<1x1x1x4xf64>
}

// CHECK-LABEL: func.func @lhs_three_leading_insertions_wrong_axis
// CHECK-SAME:    (%[[X:.*]]: tensor<4x4xf64>, %[[Y:.*]]: tensor<4xf64>) -> tensor<1x1x1x4xf64>
// CHECK-NEXT:    %[[DOT:.*]] = stablehlo.dot_general %[[X]], %[[Y]], contracting_dims = [0] x [0] : (tensor<4x4xf64>, tensor<4xf64>) -> tensor<4xf64>
// CHECK-NEXT:    %[[RES:.*]] = stablehlo.reshape %[[DOT]] : (tensor<4xf64>) -> tensor<1x1x1x4xf64>
// CHECK-NEXT:    return %[[RES]] : tensor<1x1x1x4xf64>

// -----

// Three leading unit insertions before a batching dimension on rank-1 LHS
// (dim 3 -> 0). Previously adjusted to 1, indexing past lhsShape.
func.func @lhs_three_leading_insertions_batching(%x: tensor<3xf64>, %y: tensor<3x5xf64>) -> tensor<3x1x1x1x5xf64> {
  %0 = stablehlo.reshape %x : (tensor<3xf64>) -> tensor<1x1x1x3xf64>
  %1 = stablehlo.dot_general %0, %y, batching_dims = [3] x [0], contracting_dims = [] x [] : (tensor<1x1x1x3xf64>, tensor<3x5xf64>) -> tensor<3x1x1x1x5xf64>
  return %1 : tensor<3x1x1x1x5xf64>
}

// CHECK-LABEL: func.func @lhs_three_leading_insertions_batching
// CHECK-SAME:    (%[[X:.*]]: tensor<3xf64>, %[[Y:.*]]: tensor<3x5xf64>) -> tensor<3x1x1x1x5xf64>
// CHECK-NEXT:    %[[DOT:.*]] = stablehlo.dot_general %[[X]], %[[Y]], batching_dims = [0] x [0], contracting_dims = [] x [] : (tensor<3xf64>, tensor<3x5xf64>) -> tensor<3x5xf64>
// CHECK-NEXT:    %[[RES:.*]] = stablehlo.reshape %[[DOT]] : (tensor<3x5xf64>) -> tensor<3x1x1x1x5xf64>
// CHECK-NEXT:    return %[[RES]] : tensor<3x1x1x1x5xf64>

// -----

// Non-contiguous insertions on LHS ([0, 1, 3]) and leading insertions on RHS
// ([0, 1, 2]) affecting both batching and contracting dimensions.
func.func @both_operands_batching_and_contracting(%x: tensor<2x3x4xf64>, %y: tensor<3x4x5xf64>) -> tensor<3x1x1x2x1x1x1x1x5xf64> {
  %0 = stablehlo.reshape %x : (tensor<2x3x4xf64>) -> tensor<1x1x2x1x3x4xf64>
  %1 = stablehlo.reshape %y : (tensor<3x4x5xf64>) -> tensor<1x1x1x3x4x5xf64>
  %2 = stablehlo.dot_general %0, %1, batching_dims = [4] x [3], contracting_dims = [5] x [4] : (tensor<1x1x2x1x3x4xf64>, tensor<1x1x1x3x4x5xf64>) -> tensor<3x1x1x2x1x1x1x1x5xf64>
  return %2 : tensor<3x1x1x2x1x1x1x1x5xf64>
}

// CHECK-LABEL: func.func @both_operands_batching_and_contracting
// CHECK-SAME:    (%[[X:.*]]: tensor<2x3x4xf64>, %[[Y:.*]]: tensor<3x4x5xf64>) -> tensor<3x1x1x2x1x1x1x1x5xf64>
// CHECK-NEXT:    %[[DOT:.*]] = stablehlo.dot_general %[[X]], %[[Y]], batching_dims = [1] x [0], contracting_dims = [2] x [1] : (tensor<2x3x4xf64>, tensor<3x4x5xf64>) -> tensor<3x2x5xf64>
// CHECK-NEXT:    %[[RES:.*]] = stablehlo.reshape %[[DOT]] : (tensor<3x2x5xf64>) -> tensor<3x1x1x2x1x1x1x1x5xf64>
// CHECK-NEXT:    return %[[RES]] : tensor<3x1x1x2x1x1x1x1x5xf64>
