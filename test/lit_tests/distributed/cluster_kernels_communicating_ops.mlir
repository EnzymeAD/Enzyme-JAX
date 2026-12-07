// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s

// An op whose base case communicates over its terminal factors (a gather's
// indexed table dimension, a scatter's index batch dimension) is clustered
// alone, with no edge reduction after it, and its kernel's slot conflicts
// relate only the slots of one tensor.

// A gather of the table's rows (slot 0) by the edges' sender ids (slot 2),
// next to a negate of its result and a multiply of the table: each lands in a
// kernel of its own. The rows and the edges share no tensor, so the pair
// (0, 2) is not listed.
// CHECK-LABEL: module @gather_alone
// CHECK: DistributedKernel ({{.*}}) <[<dim_partitioning_axes = {{\[}}[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = {{\[}}[2], []] : unreduced_axes = []>]>
// CHECK-NEXT: -> ({{.*}}) <[<dim_partitioning_axes = {{\[}}[2], [1]] : unreduced_axes = []>]>
// CHECK: ^bb0
// CHECK-NEXT: "stablehlo.gather"
// CHECK-NEXT: distributed.DistributedYield
// CHECK-NEXT: } {distributed.slot_conflicts = [array<i64: 0, 1>, array<i64: 1, 2>]}
// CHECK-NOT: reduces (%{{.+}})
// CHECK: stablehlo.negate
module @gather_alone {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%table: tensor<8x4xf32>, %ids: tensor<16x1xi32>) -> (tensor<16x4xf32>, tensor<8x4xf32>) {
    %g = "stablehlo.gather"(%table, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> : (tensor<8x4xf32>, tensor<16x1xi32>) -> tensor<16x4xf32>
    %n = stablehlo.negate %g : tensor<16x4xf32>
    %m = stablehlo.multiply %table, %table : tensor<8x4xf32>
    return %n, %m : tensor<16x4xf32>, tensor<8x4xf32>
  }
}

// -----

// Two gathers from the same table land in two kernels.
// CHECK-LABEL: module @gathers_apart
// CHECK: "stablehlo.gather"
// CHECK-NEXT: distributed.DistributedYield
// CHECK: "stablehlo.gather"
// CHECK-NEXT: distributed.DistributedYield
module @gathers_apart {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%table: tensor<8x4xf32>, %ids: tensor<1x1xi32>, %other_ids: tensor<1x1xi32>) -> (tensor<1x4xf32>, tensor<1x4xf32>) {
    %g = "stablehlo.gather"(%table, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> : (tensor<8x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %h = "stablehlo.gather"(%table, %other_ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> : (tensor<8x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    return %g, %h : tensor<1x4xf32>, tensor<1x4xf32>
  }
}

// -----

// A gather whose element type has no zero keeps its table rows whole, so it
// has no terminal factor and shares a kernel with its reader, with no slot
// conflicts listed.
// CHECK-LABEL: module @negative_gather_without_terminal_factor
// CHECK: "stablehlo.gather"
// CHECK-NEXT: stablehlo.maximum
// CHECK-NOT: distributed.slot_conflicts
module @negative_gather_without_terminal_factor {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%table: tensor<8x4xf8E8M0FNU>, %ids: tensor<1x1xi32>) -> tensor<1x4xf8E8M0FNU> {
    %g = "stablehlo.gather"(%table, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> : (tensor<8x4xf8E8M0FNU>, tensor<1x1xi32>) -> tensor<1x4xf8E8M0FNU>
    %m = stablehlo.maximum %g, %g : tensor<1x4xf8E8M0FNU>
    return %m : tensor<1x4xf8E8M0FNU>
  }
}

// -----

// A scatter-add of the edges' messages (slot 2) into the table's rows (slot
// 0), next to a multiply of its updates: the scatter lands in a kernel of its
// own with no reduction after it, and the rows and the edges share no tensor,
// so the pair (0, 2) is not listed.
// CHECK-LABEL: module @scatter_alone
// CHECK: DistributedKernel ({{.*}}) <[<dim_partitioning_axes = {{\[}}[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = {{\[}}[2], []] : unreduced_axes = []>, <dim_partitioning_axes = {{\[}}[2], [1]] : unreduced_axes = []>]>
// CHECK: ^bb0
// CHECK-NEXT: "stablehlo.scatter"
// CHECK: distributed.DistributedYield
// CHECK-NEXT: } {distributed.slot_conflicts = [array<i64: 0, 1>, array<i64: 1, 2>]}
// CHECK-NOT: reduces (%{{.+}})
// CHECK: stablehlo.multiply
module @scatter_alone {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%table: tensor<8x4xf32>, %ids: tensor<16x1xi32>, %updates: tensor<16x4xf32>) -> (tensor<8x4xf32>, tensor<16x4xf32>) {
    %s = "stablehlo.scatter"(%table, %ids, %updates) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %r : tensor<f32>
    }) : (tensor<8x4xf32>, tensor<16x1xi32>, tensor<16x4xf32>) -> tensor<8x4xf32>
    %m = stablehlo.multiply %updates, %updates : tensor<16x4xf32>
    return %s, %m : tensor<8x4xf32>, tensor<16x4xf32>
  }
}
