// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s

// An op that may leave partial results (a narrow slice, or a gather or a
// scatter with a reduction factor) shares kernels only with ops like it, even
// where an unrelated op spans the same logical axes. The gathers' index
// dimensions have extent 1 and hold no shardable axis, so each gather's basis
// is that of the table alone.

// A gather from the table and a multiply of the table land in two kernels.
// CHECK-LABEL: module @held_gather_apart_from_pointwise
// CHECK-DAG: distributed.DistributedYield (%{{[^,]+}} : tensor<1x4xf32>)
// CHECK-DAG: distributed.DistributedYield (%{{[^,]+}} : tensor<8x4xf32>)
module @held_gather_apart_from_pointwise {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%table: tensor<8x4xf32>, %ids: tensor<1x1xi32>) -> (tensor<1x4xf32>, tensor<8x4xf32>) {
    %g = "stablehlo.gather"(%table, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> : (tensor<8x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %m = stablehlo.multiply %table, %table : tensor<8x4xf32>
    return %g, %m : tensor<1x4xf32>, tensor<8x4xf32>
  }
}

// -----

// Two gathers from the same table share one kernel.
// CHECK-LABEL: module @held_gathers_share_a_kernel
// CHECK: "stablehlo.gather"
// CHECK-NEXT: "stablehlo.gather"
module @held_gathers_share_a_kernel {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%table: tensor<8x4xf32>, %ids: tensor<1x1xi32>, %other_ids: tensor<1x1xi32>) -> (tensor<1x4xf32>, tensor<1x4xf32>) {
    %g = "stablehlo.gather"(%table, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> : (tensor<8x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %h = "stablehlo.gather"(%table, %other_ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> : (tensor<8x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    return %g, %h : tensor<1x4xf32>, tensor<1x4xf32>
  }
}

// -----

// A scatter-add, whose index batch dimension is a reduction factor, and a
// multiply of its updates land in two kernels.
// CHECK-LABEL: module @held_scatter_apart_from_pointwise
// CHECK-DAG: distributed.DistributedYield (%{{[^,]+}} : tensor<1x4xf32>)
// CHECK-DAG: distributed.DistributedYield (%{{[^,]+}} : tensor<8x4xf32>)
module @held_scatter_apart_from_pointwise {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%table: tensor<1x4xf32>, %ids: tensor<8x1xi32>, %updates: tensor<8x4xf32>) -> (tensor<1x4xf32>, tensor<8x4xf32>) {
    %s = "stablehlo.scatter"(%table, %ids, %updates) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %r : tensor<f32>
    }) : (tensor<1x4xf32>, tensor<8x1xi32>, tensor<8x4xf32>) -> tensor<1x4xf32>
    %m = stablehlo.multiply %updates, %updates : tensor<8x4xf32>
    return %s, %m : tensor<1x4xf32>, tensor<8x4xf32>
  }
}

// -----

// A one-layer slice of a stack and a multiply of the stack land in two
// kernels.
// CHECK-LABEL: module @held_slice_apart_from_pointwise
// CHECK-DAG: distributed.DistributedYield (%{{[^,]+}} : tensor<1x4xf32>)
// CHECK-DAG: distributed.DistributedYield (%{{[^,]+}} : tensor<8x4xf32>)
module @held_slice_apart_from_pointwise {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%stack: tensor<8x4xf32>) -> (tensor<1x4xf32>, tensor<8x4xf32>) {
    %s = stablehlo.slice %stack [3:4, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
    %m = stablehlo.multiply %stack, %stack : tensor<8x4xf32>
    return %s, %m : tensor<1x4xf32>, tensor<8x4xf32>
  }
}

// -----

// Two one-layer slices of the same stack share one kernel.
// CHECK-LABEL: module @held_slices_share_a_kernel
// CHECK: stablehlo.slice
// CHECK-NEXT: stablehlo.slice
module @held_slices_share_a_kernel {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%stack: tensor<8x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xf32>) {
    %s = stablehlo.slice %stack [3:4, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
    %t = stablehlo.slice %stack [5:6, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
    return %s, %t : tensor<1x4xf32>, tensor<1x4xf32>
  }
}

// -----

// A slice that holds only whole dimensions creates no partials, so it shares
// a kernel with a reverse of its operand. Both keep the reversed and sliced
// dimension local and span the rows.
// CHECK-LABEL: module @negative_whole_slice_clusters
// CHECK: stablehlo.slice
// CHECK-NEXT: stablehlo.reverse
module @negative_whole_slice_clusters {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%table: tensor<8x4xf32>) -> (tensor<8x3xf32>, tensor<8x4xf32>) {
    %s = stablehlo.slice %table [0:8, 1:4] : (tensor<8x4xf32>) -> tensor<8x3xf32>
    %r = stablehlo.reverse %table, dims = [1] : tensor<8x4xf32>
    return %s, %r : tensor<8x3xf32>, tensor<8x4xf32>
  }
}

// -----

// A gather whose element type has no zero keeps its table rows whole, so it
// has no reduction factor and shares a kernel with its reader.
// CHECK-LABEL: module @negative_gather_without_reduction_clusters
// CHECK: "stablehlo.gather"
// CHECK-NEXT: stablehlo.maximum
module @negative_gather_without_reduction_clusters {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%table: tensor<8x4xf8E8M0FNU>, %ids: tensor<1x1xi32>) -> tensor<1x4xf8E8M0FNU> {
    %g = "stablehlo.gather"(%table, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> : (tensor<8x4xf8E8M0FNU>, tensor<1x1xi32>) -> tensor<1x4xf8E8M0FNU>
    %m = stablehlo.maximum %g, %g : tensor<1x4xf8E8M0FNU>
    return %m : tensor<1x4xf8E8M0FNU>
  }
}
