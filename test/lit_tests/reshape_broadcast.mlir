// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s

module @reactant_kernel_... attributes {mhlo.num_partitions = 1 : i64, mhlo.num_replicas = 1 : i64} {
  func.func @main(%arg0: tensor<512x1024x256xf32> {enzymexla.memory_effects = [], tf.aliasing_output = 0 : i32}, %arg1: tensor<512x512xf32> {enzymexla.memory_effects = []}) -> tensor<512x1024x256xf32> attributes {enzymexla.memory_effects = []} {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [0] x [1] : (tensor<512x1024x256xf32>, tensor<512x512xf32>) -> tensor<1024x256x512xf32>

    %1 = stablehlo.broadcast_in_dim %0, dims = [2, 1, 3] : (tensor<1024x256x512xf32>) -> tensor<1x256x1024x512xf32>
    %2 = stablehlo.reshape %1 : (tensor<1x256x1024x512xf32>) -> tensor<256x1024x512x1xf32>

    // %2 = stablehlo.broadcast_in_dim %0, dims = [1, 0, 2] : (tensor<1024x256x512xf32>) -> tensor<256x1024x512x1xf32>

    %3 = stablehlo.transpose %2, dims = [2, 1, 0, 3] : (tensor<256x1024x512x1xf32>) -> tensor<512x1024x256x1xf32>
    %4 = stablehlo.reshape %3 : (tensor<512x1024x256x1xf32>) -> tensor<512x1024x256xf32>
    return %4 : tensor<512x1024x256xf32>
  }
}

// CHECK:  func.func @main(%arg0: tensor<512x1024x256xf32> {enzymexla.memory_effects = [], tf.aliasing_output = 0 : i32}, %arg1: tensor<512x512xf32> {enzymexla.memory_effects = []}) -> tensor<512x1024x256xf32> attributes {enzymexla.memory_effects = []} {
// CHECK-NEXT:    %0 = stablehlo.dot_general %arg1, %arg0, contracting_dims = [1] x [0] : (tensor<512x512xf32>, tensor<512x1024x256xf32>) -> tensor<512x1024x256xf32>
// CHECK-NEXT:    return %0 : tensor<512x1024x256xf32>
// CHECK-NEXT:  }

// The broadcast has another user: a view, so the reshape of it still
// becomes a broadcast of the operand.
func.func @other_user(%x: tensor<8x432x4xf32>) -> (tensor<1x8x4x432xf32>, tensor<8x4x432x1xf32>) {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0, 2, 1] : (tensor<8x432x4xf32>) -> tensor<8x4x432x1xf32>
  %1 = stablehlo.reshape %0 : (tensor<8x4x432x1xf32>) -> tensor<1x8x4x432xf32>
  return %1, %0 : tensor<1x8x4x432xf32>, tensor<8x4x432x1xf32>
}

// CHECK-LABEL: func.func @other_user(
// CHECK-SAME: %[[X:[^ ,:)]+]]: tensor<8x432x4xf32>) -> (tensor<1x8x4x432xf32>, tensor<8x4x432x1xf32>) {
// CHECK-NEXT: %[[B:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[X]], dims = [0, 2, 1] : (tensor<8x432x4xf32>) -> tensor<8x4x432x1xf32>
// CHECK-NEXT: %[[R:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[X]], dims = [1, 3, 2] : (tensor<8x432x4xf32>) -> tensor<1x8x4x432xf32>
// CHECK-NEXT: return %[[R]], %[[B]] : tensor<1x8x4x432xf32>, tensor<8x4x432x1xf32>
// CHECK-NEXT: }

sdy.mesh @mesh = <["x"=2, "y"=2]>

// The reshape only regroups dimensions that the broadcast adds, so the
// broadcast produces its result directly and inherits its sdy.sharding.
func.func @regroup(%x: tensor<3xf32>) -> tensor<3x1x4x6xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<3xf32>) -> tensor<3x2x2x2x3xf32>
  %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"x"}, {"y"}]>]>} : (tensor<3x2x2x2x3xf32>) -> tensor<3x1x4x6xf32>
  return %1 : tensor<3x1x4x6xf32>
}

// CHECK-LABEL: func.func @regroup(
// CHECK-SAME: %[[X:.+]]: tensor<3xf32>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"x"}, {"y"}]>]>} : (tensor<3xf32>) -> tensor<3x1x4x6xf32>
// CHECK-NEXT: return %[[B]]

// The reshape deletes a broadcast-added unit dimension and preserves sdy.sharding.
func.func @delete_unit_dim_sharding(%x: tensor<3xf32>) -> tensor<3x4xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<3xf32>) -> tensor<3x1x4xf32>
  %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<3x1x4xf32>) -> tensor<3x4xf32>
  return %1 : tensor<3x4xf32>
}

// CHECK-LABEL: func.func @delete_unit_dim_sharding(
// CHECK-SAME: %[[X:.+]]: tensor<3xf32>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<3xf32>) -> tensor<3x4xf32>
// CHECK-NEXT: return %[[B]]

// The reshape only inserts a unit dimension, and the broadcast has another
// user.
func.func @insert_unit_dim(%x: tensor<3xf32>) -> (tensor<3x4x1xf32>, tensor<3x4xf32>) {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<3xf32>) -> tensor<3x4xf32>
  %1 = stablehlo.reshape %0 : (tensor<3x4xf32>) -> tensor<3x4x1xf32>
  return %1, %0 : tensor<3x4x1xf32>, tensor<3x4xf32>
}

// CHECK-LABEL: func.func @insert_unit_dim(
// CHECK-SAME: %[[X:.+]]: tensor<3xf32>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [0] : (tensor<3xf32>) -> tensor<3x4xf32>
// CHECK-NEXT: %[[R:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [0] : (tensor<3xf32>) -> tensor<3x4x1xf32>
// CHECK-NEXT: return %[[R]], %[[B]]

// Negative test: the reshape merges a dimension of the broadcast operand with
// a broadcast-added dimension.
func.func @regroup_operand_dim(%x: tensor<3x2xf32>) -> tensor<3x4xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0, 1] : (tensor<3x2xf32>) -> tensor<3x2x2xf32>
  %1 = stablehlo.reshape %0 : (tensor<3x2x2xf32>) -> tensor<3x4xf32>
  return %1 : tensor<3x4xf32>
}

// CHECK-LABEL: func.func @regroup_operand_dim(
// CHECK: stablehlo.reshape

// Merging contiguous non-unit operand dimensions pushes the reshape onto the
// unbroadcast operand and preserves sdy.sharding on the broadcast.
func.func @merge_contiguous_operand_dims(%x: tensor<3x16x8xf32>) -> tensor<10x48x8xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [1, 2, 3] : (tensor<3x16x8xf32>) -> tensor<10x3x16x8xf32>
  %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>} : (tensor<10x3x16x8xf32>) -> tensor<10x48x8xf32>
  return %1 : tensor<10x48x8xf32>
}

// CHECK-LABEL: func.func @merge_contiguous_operand_dims(
// CHECK-SAME: %[[X:.+]]: tensor<3x16x8xf32>)
// CHECK-NEXT: %[[R:.+]] = stablehlo.reshape %[[X]] : (tensor<3x16x8xf32>) -> tensor<48x8xf32>
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[R]], dims = [1, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>} : (tensor<48x8xf32>) -> tensor<10x48x8xf32>
// CHECK-NEXT: return %[[B]]

// Splitting an operand dimension pushes the reshape onto the unbroadcast
// operand.
func.func @split_operand_dim(%x: tensor<48x8xf32>) -> tensor<10x3x16x8xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [1, 2] : (tensor<48x8xf32>) -> tensor<10x48x8xf32>
  %1 = stablehlo.reshape %0 : (tensor<10x48x8xf32>) -> tensor<10x3x16x8xf32>
  return %1 : tensor<10x3x16x8xf32>
}

// CHECK-LABEL: func.func @split_operand_dim(
// CHECK-SAME: %[[X:.+]]: tensor<48x8xf32>)
// CHECK-NEXT: %[[R:.+]] = stablehlo.reshape %[[X]] : (tensor<48x8xf32>) -> tensor<3x16x8xf32>
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[R]], dims = [1, 2, 3] : (tensor<3x16x8xf32>) -> tensor<10x3x16x8xf32>
// CHECK-NEXT: return %[[B]]

// Merging contiguous operand dimensions even when broadcast_dimensions permutes
// separate dimension groups.
func.func @merge_permuted_operand_groups(%x: tensor<8x3x16xf32>) -> tensor<10x48x8xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [3, 1, 2] : (tensor<8x3x16xf32>) -> tensor<10x3x16x8xf32>
  %1 = stablehlo.reshape %0 : (tensor<10x3x16x8xf32>) -> tensor<10x48x8xf32>
  return %1 : tensor<10x48x8xf32>
}

// CHECK-LABEL: func.func @merge_permuted_operand_groups(
// CHECK-SAME: %[[X:.+]]: tensor<8x3x16xf32>)
// CHECK-NEXT: %[[R:.+]] = stablehlo.reshape %[[X]] : (tensor<8x3x16xf32>) -> tensor<8x48xf32>
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[R]], dims = [2, 1] : (tensor<8x48xf32>) -> tensor<10x48x8xf32>
// CHECK-NEXT: return %[[B]]

// A unit operand dimension expanded by the broadcast carries no variation, so
// merging its result dimension eliminates the reshape directly.
func.func @unit_operand_dim_merged(%x: tensor<1xf32>) -> tensor<48x8xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<1xf32>) -> tensor<3x16x8xf32>
  %1 = stablehlo.reshape %0 : (tensor<3x16x8xf32>) -> tensor<48x8xf32>
  return %1 : tensor<48x8xf32>
}

// CHECK-LABEL: func.func @unit_operand_dim_merged(
// CHECK-SAME: %[[X:.+]]: tensor<1xf32>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [0] : (tensor<1xf32>) -> tensor<48x8xf32>
// CHECK-NEXT: return %[[B]]

// When the operand has more unit dimensions than the reshape result rank, excess
// unit dimensions are dropped before broadcasting.
func.func @excess_unit_operand_dims(%x: tensor<1x1x1xf32>) -> tensor<48x8xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0, 1, 2] : (tensor<1x1x1xf32>) -> tensor<3x16x8xf32>
  %1 = stablehlo.reshape %0 : (tensor<3x16x8xf32>) -> tensor<48x8xf32>
  return %1 : tensor<48x8xf32>
}

// CHECK-LABEL: func.func @excess_unit_operand_dims(
// CHECK-SAME: %[[X:.+]]: tensor<1x1x1xf32>)
// CHECK-NEXT: %[[R:.+]] = stablehlo.reshape %[[X]] : (tensor<1x1x1xf32>) -> tensor<f32>
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[R]], dims = [] : (tensor<f32>) -> tensor<48x8xf32>
// CHECK-NEXT: return %[[B]]

// Negative test: merging operand dimensions that the broadcast transposed into
// non-ascending operand order cannot be expressed as a reshape before broadcast.
func.func @merge_transposed_operand_dims(%x: tensor<16x3xf32>) -> tensor<10x48x8xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [2, 1] : (tensor<16x3xf32>) -> tensor<10x3x16x8xf32>
  %1 = stablehlo.reshape %0 : (tensor<10x3x16x8xf32>) -> tensor<10x48x8xf32>
  return %1 : tensor<10x48x8xf32>
}

// CHECK-LABEL: func.func @merge_transposed_operand_dims(
// CHECK-SAME: %[[X:.+]]: tensor<16x3xf32>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [2, 1] : (tensor<16x3xf32>) -> tensor<10x3x16x8xf32>
// CHECK-NEXT: %[[R:.+]] = stablehlo.reshape %[[B]] : (tensor<10x3x16x8xf32>) -> tensor<10x48x8xf32>
// CHECK-NEXT: return %[[R]]

// An unexpanded unit operand dimension with no remaining unit output slot is
// folded into the broadcast once the reshape drops the unit dimension (matching
// delete_dims_broadcast + broadcast_reshape).
func.func @unexpanded_unit_dim_no_unit_slot(%x: tensor<4x1x1xf32>) -> tensor<8x4x1xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [1, 2, 3] : (tensor<4x1x1xf32>) -> tensor<8x4x1x1xf32>
  %1 = stablehlo.reshape %0 : (tensor<8x4x1x1xf32>) -> tensor<8x4x1xf32>
  return %1 : tensor<8x4x1xf32>
}

// CHECK-LABEL: func.func @unexpanded_unit_dim_no_unit_slot(
// CHECK-SAME: %[[X:.+]]: tensor<4x1x1xf32>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [1, 0, 2] : (tensor<4x1x1xf32>) -> tensor<8x4x1xf32>
// CHECK-NEXT: return %[[B]]

// A unit operand dimension merged away still keeps sdy.sharding after
// BroadcastReshape folds the dropped unit dimension back in.
func.func @unit_operand_dim_merged_sharding(%x: tensor<1xf32>) -> tensor<48x8xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<1xf32>) -> tensor<3x16x8xf32>
  %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<3x16x8xf32>) -> tensor<48x8xf32>
  return %1 : tensor<48x8xf32>
}

// CHECK-LABEL: func.func @unit_operand_dim_merged_sharding(
// CHECK-SAME: %[[X:.+]]: tensor<1xf32>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<1xf32>) -> tensor<48x8xf32>
// CHECK-NEXT: return %[[B]]

// When the regrouped operand already matches the reshape output shape in order,
// emit a single reshape directly and keep sdy.sharding (no identity broadcast).
func.func @regroup_to_output_shape(%x: tensor<3x16xf32>) -> tensor<48xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0, 1] : (tensor<3x16xf32>) -> tensor<3x16x1xf32>
  %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<3x16x1xf32>) -> tensor<48xf32>
  return %1 : tensor<48xf32>
}

// CHECK-LABEL: func.func @regroup_to_output_shape(
// CHECK-SAME: %[[X:.+]]: tensor<3x16xf32>)
// CHECK-NEXT: %[[R:.+]] = stablehlo.reshape %[[X]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<3x16xf32>) -> tensor<48xf32>
// CHECK-NEXT: return %[[R]]

// Negative test: zero-sized tensors are not regrouped by computeReshapeDimGroups.
func.func @zero_sized_reshape(%x: tensor<3xf32>) -> tensor<3x0xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<3xf32>) -> tensor<3x2x0xf32>
  %1 = stablehlo.reshape %0 : (tensor<3x2x0xf32>) -> tensor<3x0xf32>
  return %1 : tensor<3x0xf32>
}

// CHECK-LABEL: func.func @zero_sized_reshape(
// CHECK: return
