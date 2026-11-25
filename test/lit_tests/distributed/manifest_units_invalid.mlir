// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units --verify-diagnostics %s
// RUN: not enzymexlamlir-opt --distributed-manifest-units="unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GUIDE

// A guide plan can't be lowered.
// GUIDE: error: distributed-manifest-units: the units were priced from their guide, whose plans this pass cannot lower until their promotion

// A unit whose batch dimension of 4 has a slot of 2 only: the manifest's
// kernels give every digit a slot, so they can't take the unit's operand at
// its type.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @uncovered_batch(%x: tensor<2x1xcomplex<f32>>) -> tensor<2x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!p0, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 8 : <8>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<8><8, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<8><8, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  // expected-error @+1 {{not yet implemented: manifesting a unit whose slots leave part of a dimension of type 'tensor<2x1xcomplex<f32>>' uncovered}}
  %y = distributed.DistributedKernel (%x : tensor<2x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [2]] : unreduced_axes = []>]>
    -> (tensor<2x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<8>, %s3 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [3]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<2x1xcomplex<f32>>
}
