// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=active_operand outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const,enzyme_const mode=ReverseModeCombined" --enzyme-wrap="infn=active_update outfn= retTys=enzyme_active argTys=enzyme_const,enzyme_const,enzyme_active mode=ReverseModeCombined" --enzyme-wrap="infn=active_operand_nonunique outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s

// Reverse mode of a Mul scatter when operand and update have different
// activities must pop cached operands when updates are active and cached
// updates when operands are active.

func.func @active_operand(%x: tensor<4xf64>, %idx: tensor<2x1xi64>, %u: tensor<2xf64>) -> tensor<4xf64> {
  %0 = "stablehlo.scatter"(%x, %idx, %u) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    %m = stablehlo.multiply %a, %b : tensor<f64>
    stablehlo.return %m : tensor<f64>
  }) : (tensor<4xf64>, tensor<2x1xi64>, tensor<2xf64>) -> tensor<4xf64>
  return %0 : tensor<4xf64>
}

// CHECK-LABEL: func.func @active_operand(%arg0: tensor<4xf64>, %arg1: tensor<2x1xi64>, %arg2: tensor<2xf64>, %arg3: tensor<4xf64>) -> tensor<4xf64> {
// CHECK-NEXT:    %0 = "stablehlo.scatter"(%arg3, %arg1, %arg2) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = true}> ({
// CHECK-NEXT:    ^bb0(%arg4: tensor<f64>, %arg5: tensor<f64>):
// CHECK-NEXT:      %1 = stablehlo.multiply %arg4, %arg5 : tensor<f64>
// CHECK-NEXT:      stablehlo.return %1 : tensor<f64>
// CHECK-NEXT:    }) : (tensor<4xf64>, tensor<2x1xi64>, tensor<2xf64>) -> tensor<4xf64>
// CHECK-NEXT:    return %0 : tensor<4xf64>
// CHECK-NEXT:  }

func.func @active_update(%x: tensor<4xf64>, %idx: tensor<2x1xi64>, %u: tensor<2xf64>) -> tensor<4xf64> {
  %0 = "stablehlo.scatter"(%x, %idx, %u) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    %m = stablehlo.multiply %a, %b : tensor<f64>
    stablehlo.return %m : tensor<f64>
  }) : (tensor<4xf64>, tensor<2x1xi64>, tensor<2xf64>) -> tensor<4xf64>
  return %0 : tensor<4xf64>
}

// CHECK-LABEL: func.func @active_update(%arg0: tensor<4xf64>, %arg1: tensor<2x1xi64>, %arg2: tensor<2xf64>, %arg3: tensor<4xf64>) -> tensor<2xf64> {
// CHECK-NEXT:    %0 = stablehlo.multiply %arg3, %arg0 : tensor<4xf64>
// CHECK-NEXT:    %1 = "stablehlo.gather"(%0, %arg1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<4xf64>, tensor<2x1xi64>) -> tensor<2xf64>
// CHECK-NEXT:    return %1 : tensor<2xf64>
// CHECK-NEXT:  }

func.func @active_operand_nonunique(%x: tensor<4xf64>, %idx: tensor<2x1xi64>, %u: tensor<2xf64>) -> tensor<4xf64> {
  %0 = "stablehlo.scatter"(%x, %idx, %u) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    unique_indices = false
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    %m = stablehlo.multiply %a, %b : tensor<f64>
    stablehlo.return %m : tensor<f64>
  }) : (tensor<4xf64>, tensor<2x1xi64>, tensor<2xf64>) -> tensor<4xf64>
  return %0 : tensor<4xf64>
}

// CHECK-LABEL: func.func @active_operand_nonunique(%arg0: tensor<4xf64>, %arg1: tensor<2x1xi64>, %arg2: tensor<2xf64>, %arg3: tensor<4xf64>) -> tensor<4xf64> {
// CHECK-NEXT:    %0 = "stablehlo.scatter"(%arg3, %arg1, %arg2) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
// CHECK-NEXT:    ^bb0(%arg4: tensor<f64>, %arg5: tensor<f64>):
// CHECK-NEXT:      %1 = stablehlo.multiply %arg4, %arg5 : tensor<f64>
// CHECK-NEXT:      stablehlo.return %1 : tensor<f64>
// CHECK-NEXT:    }) : (tensor<4xf64>, tensor<2x1xi64>, tensor<2xf64>) -> tensor<4xf64>
// CHECK-NEXT:    return %0 : tensor<4xf64>
// CHECK-NEXT:  }
