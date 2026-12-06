// RUN: enzymexlamlir-opt --split-input-file --cluster-distributed-kernels %s | FileCheck %s

// cluster-distributed-kernels gives a reduced dimension that no cast or anchor
// carries the axis that Materialize's reduction collective reduces over, not a
// fresh one. Two axes would let a plan hold the producer's dimension on the
// mesh while the collective reduces over its own, local axis, leaving the
// partial sum unreduced.

// A reduce over a dimension born of a constant: the reduce kernel and its
// collective share the one 8-axis.
// CHECK-LABEL: module @reduce_over_constant_dimension
// CHECK: distributed.LogicalMeshAxes 8
// CHECK-NOT: distributed.LogicalMeshAxes 8
module @reduce_over_constant_dimension attributes {distributed.decimation_threshold = 256 : i64, distributed.derive_operators, distributed.local_edge_breaks} {
  %0 = axis.product (%4 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %1 = axis.map %5 to %5 : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %2 = axis.product (%8 : !axis.axis_factor<!distributed.logical_mesh_axis<16>, 16, 1>)
  %3 = distributed.LogicalMeshAxes 8 : <8>
  %4 = axis.factor %3 : !distributed.logical_mesh_axis<8><8, 1>
  %5 = axis.product (%8 : !axis.axis_factor<!distributed.logical_mesh_axis<16>, 16, 1>)
  %6 = axis.product (%8 : !axis.axis_factor<!distributed.logical_mesh_axis<16>, 16, 1>, %4 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %7 = distributed.LogicalMeshAxes 16 : <16>
  %8 = axis.factor %7 : !distributed.logical_mesh_axis<16><16, 1>
  "distributed.DistributedFunction"(%2) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<16xf32>) -> tensor<16xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%arg0: tensor<16xf32>):
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %cst_0 = stablehlo.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00]> : tensor<8xf32>
    %9 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<16xf32>) -> tensor<16x8xf32>
    %10 = stablehlo.broadcast_in_dim %cst_0, dims = [1] : (tensor<8xf32>) -> tensor<16x8xf32>
    %11 = stablehlo.multiply %9, %10 : tensor<16x8xf32>
    %12 = stablehlo.reduce(%11 init: %cst) applies stablehlo.add across dimensions = [1] : (tensor<16x8xf32>, tensor<f32>) -> tensor<16xf32>
    %13 = distributed.CastGlobalToLocal %12 axes (%2 : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
    %14 = distributed.Collective %13 : tensor<1xf32> on %6 : <128> to tensor<1xf32> on %2 : <16> reduces (%0 : !axis.factor_group<8>) maps %1 : !axis.map {
    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
      %18 = stablehlo.add %arg1, %arg2 : tensor<f32>
      stablehlo.return %18 : tensor<f32>
    }
    %15 = distributed.Await %14 : <tensor<1xf32>> -> tensor<1xf32>
    %16 = distributed.CastLocalToGlobal %15 axes (%2 : !axis.factor_group<16>) : tensor<1xf32> -> tensor<16xf32>
    %17 = distributed.AnchorPartitioning %16 axes (%2 : !axis.factor_group<16>) : tensor<16xf32>
    distributed.DistributedYield (%17 : tensor<16xf32>)
  }) : (!axis.factor_group<16>) -> ()
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}


// -----

// A narrow slice of a dimension born of a constant, which reduces over it:
// the slice kernel and its collective share the one 6-axis.
// CHECK-LABEL: module @narrow_slice_of_constant_dimension
// CHECK: distributed.LogicalMeshAxes 6
// CHECK-NOT: distributed.LogicalMeshAxes 6
module @narrow_slice_of_constant_dimension attributes {distributed.decimation_threshold = 256 : i64, distributed.derive_operators, distributed.local_edge_breaks} {
  %0 = axis.product (%5 : !axis.axis_factor<!distributed.logical_mesh_axis<6>, 6, 1>)
  %1 = axis.map %6 to %6 : [!axis.factor_group<8>] [!axis.factor_group<8>]
  %2 = axis.product ()
  %3 = axis.product (%9 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %4 = distributed.LogicalMeshAxes 6 : <6>
  %5 = axis.factor %4 : !distributed.logical_mesh_axis<6><6, 1>
  %6 = axis.product (%9 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %7 = axis.product (%9 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>, %5 : !axis.axis_factor<!distributed.logical_mesh_axis<6>, 6, 1>)
  %8 = distributed.LogicalMeshAxes 8 : <8>
  %9 = axis.factor %8 : !distributed.logical_mesh_axis<8><8, 1>
  "distributed.DistributedFunction"(%3) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<1x8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>, sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %cst = stablehlo.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00]> : tensor<6xf32>
    %10 = stablehlo.broadcast_in_dim %cst, dims = [0] : (tensor<6xf32>) -> tensor<6x8xf32>
    %11 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<8xf32>) -> tensor<6x8xf32>
    %12 = stablehlo.multiply %10, %11 : tensor<6x8xf32>
    %13 = stablehlo.slice %12 [3:4, 0:8] : (tensor<6x8xf32>) -> tensor<1x8xf32>
    %14 = distributed.CastGlobalToLocal %13 axes (%2 : !axis.factor_group<1>, %3 : !axis.factor_group<8>) : tensor<1x8xf32> -> tensor<1x1xf32>
    %15 = distributed.Collective %14 : tensor<1x1xf32> on %7 : <48> to tensor<1x1xf32> on %3 : <8> reduces (%0 : !axis.factor_group<6>) maps %1 : !axis.map {
    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
      %19 = stablehlo.add %arg1, %arg2 : tensor<f32>
      stablehlo.return %19 : tensor<f32>
    }
    %16 = distributed.Await %15 : <tensor<1x1xf32>> -> tensor<1x1xf32>
    %17 = distributed.CastLocalToGlobal %16 axes (%2 : !axis.factor_group<1>, %3 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<1x8xf32>
    %18 = distributed.AnchorPartitioning %17 axes (%2 : !axis.factor_group<1>, %3 : !axis.factor_group<8>) : tensor<1x8xf32>
    distributed.DistributedYield (%18 : tensor<1x8xf32>)
  }) : (!axis.factor_group<8>) -> ()
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

