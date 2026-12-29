// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=transpose_gather" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// Transposing batch dimensions invalidates indices_are_sorted.
func.func @gather_indices_are_sorted(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>) -> tensor<4x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    indices_are_sorted = true,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %t = stablehlo.transpose %g, dims = [1, 0] : (tensor<3x4xf32>) -> tensor<4x3xf32>
  return %t : tensor<4x3xf32>
}

// CHECK-LABEL: func.func @gather_indices_are_sorted(%arg0: tensor<5x6xf32>, %arg1: tensor<3x4x2xi64>) -> tensor<4x3xf32> {
// CHECK-NEXT:    %0 = stablehlo.transpose %arg1, dims = [1, 0, 2] : (tensor<3x4x2xi64>) -> tensor<4x3x2xi64>
// CHECK-NEXT:    %1 = "stablehlo.gather"(%arg0, %0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<4x3x2xi64>) -> tensor<4x3xf32>
// CHECK-NEXT:    return %1 : tensor<4x3xf32>
// CHECK-NEXT:  }

// -----

// Do not move a gather from outside a loop into a different block.
func.func @gather_other_block(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>, %init: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %zero = stablehlo.constant dense<0> : tensor<i64>
  %one = stablehlo.constant dense<1> : tensor<i64>
  %n = stablehlo.constant dense<10> : tensor<i64>
  %i, %acc = stablehlo.while(%iter = %zero, %sum = %init) : tensor<i64>, tensor<4x3xf32>
  cond {
    %more = stablehlo.compare LT, %iter, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %more : tensor<i1>
  } do {
    %t = stablehlo.transpose %g, dims = [1, 0] : (tensor<3x4xf32>) -> tensor<4x3xf32>
    %next_sum = stablehlo.add %sum, %t : tensor<4x3xf32>
    %next = stablehlo.add %iter, %one : tensor<i64>
    stablehlo.return %next, %next_sum : tensor<i64>, tensor<4x3xf32>
  }
  return %acc : tensor<4x3xf32>
}

// CHECK-LABEL: func.func @gather_other_block(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK: stablehlo.while
// CHECK: stablehlo.transpose %[[G]], dims = [1, 0]

// -----

// Propagate sdy.sharding and mhlo.sharding onto the rewritten gather and
// project non-offset batch shardings onto the transposed start_indices.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @transpose_sharding(
    %x: tensor<5x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %idx: tensor<4x4x2xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}, {}]>})
    -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<5x6xf32>, tensor<4x4x2xi64>) -> tensor<4x4xf32>
  %t = stablehlo.transpose %g, dims = [1, 0] {mhlo.sharding = "{devices=[2,2]<=[4]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %t : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @transpose_sharding(
// CHECK-NEXT:    %0 = stablehlo.transpose %arg1, dims = [1, 0, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}, {}]>]>} : (tensor<4x4x2xi64>) -> tensor<4x4x2xi64>
// CHECK-NEXT:    %1 = "stablehlo.gather"(%arg0, %0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> {mhlo.sharding = "{devices=[2,2]<=[4]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<5x6xf32>, tensor<4x4x2xi64>) -> tensor<4x4xf32>
// CHECK-NEXT:    return %1 : tensor<4x4xf32>
// CHECK-NEXT:  }

// -----

// Offset dimensions are excluded from start_indices sharding, and a middle
// index_vector_dim stays unsharded in place.
sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2, "w"=2]>

func.func @offset_and_middle_vector_dim_sharding(
    %x: tensor<5x6xf32>,
    %idx: tensor<4x1x4xi64>) -> tensor<4x6x4xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [1],
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1, 6>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"z"}, {"x"}]>]>} : (tensor<5x6xf32>, tensor<4x1x4xi64>) -> tensor<4x6x4xf32>
  %t = stablehlo.transpose %g, dims = [2, 1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", ?}, {"z", ?}, {"y", ?}], unreduced={"w"}>]>} : (tensor<4x6x4xf32>) -> tensor<4x6x4xf32>
  return %t : tensor<4x6x4xf32>
}

// CHECK-LABEL: func.func @offset_and_middle_vector_dim_sharding(
// CHECK-NEXT:    %0 = stablehlo.transpose %arg1, dims = [2, 1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", ?}, {?}, {"y", ?}]>]>} : (tensor<4x1x4xi64>) -> tensor<4x1x4xi64>
// CHECK-NEXT:    %1 = "stablehlo.gather"(%arg0, %0) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 6>}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", ?}, {"z", ?}, {"y", ?}], unreduced={"w"}>]>} : (tensor<5x6xf32>, tensor<4x1x4xi64>) -> tensor<4x6x4xf32>
// CHECK-NEXT:    return %1 : tensor<4x6x4xf32>
// CHECK-NEXT:  }

// -----

// Bail when the gather carries a sharding that the transpose does not.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @negative_gather_sdy_only(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>) -> tensor<4x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %t = stablehlo.transpose %g, dims = [1, 0] : (tensor<3x4xf32>) -> tensor<4x3xf32>
  return %t : tensor<4x3xf32>
}

// CHECK-LABEL: func.func @negative_gather_sdy_only(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: stablehlo.transpose %[[G]], dims = [1, 0]

func.func @negative_gather_mhlo_only(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>) -> tensor<4x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {mhlo.sharding = "{devices=[2,2]<=[2,2]T(1,0)}"} : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %t = stablehlo.transpose %g, dims = [1, 0] : (tensor<3x4xf32>) -> tensor<4x3xf32>
  return %t : tensor<4x3xf32>
}

// CHECK-LABEL: func.func @negative_gather_mhlo_only(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: stablehlo.transpose %[[G]], dims = [1, 0]
