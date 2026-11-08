// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --materialize-distributed-collectives %s 2>/dev/null | FileCheck %s --check-prefix=MATERIALIZE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --cluster-distributed-kernels %s 2>/dev/null | FileCheck %s --check-prefix=CLUSTER

// Materialize and Cluster run on already-converted IR whose module has no
// func.func, so they must load the dialects the derivation cache builds on
// (replaying a recorded choice looks up the operator's frontier). The fft
// carries the choice ConvertMain recorded, and both passes keep it.
// MATERIALIZE: stablehlo.fft {{.*}}distributed.sharding_choice
// CLUSTER: stablehlo.fft {{.*}}distributed.sharding_choice
module attributes {distributed.derive_operators} {
  %0 = distributed.LogicalMeshAxes 4 : <4>
  %1 = axis.factor %0 : !distributed.logical_mesh_axis<4><4, 1>
  %2 = axis.product (%1 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %3 = distributed.DeviceLocalAxis 2 : <2>
  %4 = axis.factor %3 : !distributed.device_local_axis<2><2, 1>
  %5 = axis.product (%4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %6 = distributed.DeviceLocalAxis 2 : <2>
  %7 = axis.factor %6 : !distributed.device_local_axis<2><2, 1>
  %8 = axis.product (%7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %9 = distributed.LogicalMeshAxes 4 : <4>
  %10 = axis.factor %9 : !distributed.logical_mesh_axis<4><4, 1>
  %11 = axis.product (%10 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %12 = distributed.LogicalMeshAxes 2 : <2>
  %13 = axis.factor %12 : !distributed.logical_mesh_axis<2><2, 1>
  %14 = axis.product (%13 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %15 = distributed.LogicalMeshAxes 2 : <2>
  %16 = axis.factor %15 : !distributed.logical_mesh_axis<2><2, 1>
  %17 = axis.product (%16 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  sdy.mesh @mesh = <["x"=2]>
  "distributed.DistributedFunction"(%11, %5, %14, %17, %8, %2) <{arg_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}], argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, function_type = (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4x8xcomplex<f32>>):
    %18 = stablehlo.fft %arg0, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[4], [8], [8]], labels = [0, 1], pieces = [[2, -1, 2, 0, 2, 1], [2, -1, 4, 2]], overlaps = [0, 1]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%18 : tensor<4x8xcomplex<f32>>)
  }) : (!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4>) -> ()
}

