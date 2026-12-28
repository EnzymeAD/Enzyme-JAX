// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=transpose_like_broadcast_gather" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// The rewritten gather carries the broadcast's shardings, and the broadcast
// start_indices carries the projected batch sdy.sharding so no spurious
// collectives are introduced on sharded indices.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @broadcast_sharding(
    %x: tensor<5x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %idx: tensor<4x4x2xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}, {}]>})
    -> (tensor<4x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {"y"}]>}) {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<5x6xf32>, tensor<4x4x2xi64>) -> tensor<4x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] {mhlo.sharding = "{devices=[2,1,2]<=[4]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>} : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
  return %b : tensor<4x1x4xf32>
}

// CHECK-LABEL: func.func @broadcast_sharding(
// CHECK-NEXT: stablehlo.broadcast_in_dim %arg1, dims = [2, 0, 3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}, {}]>]>} : (tensor<4x4x2xi64>) -> tensor<4x1x4x2xi64>
// CHECK-NEXT: stablehlo.gather
// CHECK-SAME: {mhlo.sharding = "{devices=[2,1,2]<=[4]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>}
// CHECK-SAME: -> tensor<4x1x4xf32>

// -----

// Offset dimensions are excluded from the projected start_indices sharding.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @offset_dim_sharding(
    %x: tensor<5x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
    %idx: tensor<4x1xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
    -> (tensor<6x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {"y"}]>}) {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [1],
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1, 6>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<5x6xf32>, tensor<4x1xi64>) -> tensor<4x6xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>} : (tensor<4x6xf32>) -> tensor<6x1x4xf32>
  return %b : tensor<6x1x4xf32>
}

// CHECK-LABEL: func.func @offset_dim_sharding(
// CHECK-NEXT: stablehlo.broadcast_in_dim %arg1, dims = [1, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {}]>]>} : (tensor<4x1xi64>) -> tensor<1x4x1xi64>
// CHECK-NEXT: stablehlo.gather
// CHECK-SAME: {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>}
// CHECK-SAME: -> tensor<6x1x4xf32>

// -----

// Implicit index_vector_dim (scalar indices) appends no extra index dim sharding.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @scalar_indices_sharding(
    %x: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %idx: tensor<4x4xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>})
    -> (tensor<1x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>}) {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<8xf32>, tensor<4x4xi64>) -> tensor<4x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>} : (tensor<4x4xf32>) -> tensor<1x4x4xf32>
  return %b : tensor<1x4x4xf32>
}

// CHECK-LABEL: func.func @scalar_indices_sharding(
// CHECK-NEXT: stablehlo.broadcast_in_dim %arg1, dims = [2, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>} : (tensor<4x4xi64>) -> tensor<1x4x4xi64>
// CHECK-NEXT: stablehlo.gather
// CHECK-SAME: {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>}
// CHECK-SAME: -> tensor<1x4x4xf32>

// -----

// Open shardings keep the appended index_vector_dim open, and unreduced axes
// stay on the gather result rather than the index broadcast.
sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>

func.func @open_and_unreduced_sharding(%x: tensor<5x6xf32>, %idx: tensor<4x4x2xi64>) -> tensor<4x1x4xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<5x6xf32>, tensor<4x4x2xi64>) -> tensor<4x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", ?}, {?}, {"y", ?}], unreduced={"z"}>]>} : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
  return %b : tensor<4x1x4xf32>
}

// CHECK-LABEL: func.func @open_and_unreduced_sharding(
// CHECK-NEXT: stablehlo.broadcast_in_dim %arg1, dims = [2, 0, 3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", ?}, {?}, {"y", ?}, {?}]>]>} : (tensor<4x4x2xi64>) -> tensor<4x1x4x2xi64>
// CHECK-NEXT: stablehlo.gather
// CHECK-SAME: {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", ?}, {?}, {"y", ?}], unreduced={"z"}>]>}

// -----

// Maximal (single-device) shardings have rank 0 dim_shardings.
sdy.mesh @max = <[], device_ids=[0]>

func.func @maximal_sharding(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>) -> tensor<4x1x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@max, []>]>} : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] {sdy.sharding = #sdy.sharding_per_value<[<@max, []>]>} : (tensor<3x4xf32>) -> tensor<4x1x3xf32>
  return %b : tensor<4x1x3xf32>
}

// CHECK-LABEL: func.func @maximal_sharding(
// CHECK-NEXT: stablehlo.broadcast_in_dim %arg1, dims = [2, 0, 3] {sdy.sharding = #sdy.sharding_per_value<[<@max, []>]>} : (tensor<3x4x2xi64>) -> tensor<4x1x3x2xi64>
// CHECK-NEXT: stablehlo.gather
// CHECK-SAME: {sdy.sharding = #sdy.sharding_per_value<[<@max, []>]>}

// -----

// Bail when the gather carries a sharding that the broadcast does not.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @negative_gather_sdy_only(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>) -> tensor<4x1x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<3x4xf32>) -> tensor<4x1x3xf32>
  return %b : tensor<4x1x3xf32>
}

// CHECK-LABEL: func.func @negative_gather_sdy_only(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: stablehlo.broadcast_in_dim %[[G]], dims = [2, 0]

func.func @negative_gather_mhlo_only(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>) -> tensor<4x1x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {mhlo.sharding = "{devices=[2,2]<=[2,2]T(1,0)}"} : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<3x4xf32>) -> tensor<4x1x3xf32>
  return %b : tensor<4x1x3xf32>
}

// CHECK-LABEL: func.func @negative_gather_mhlo_only(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: stablehlo.broadcast_in_dim %[[G]], dims = [2, 0]
