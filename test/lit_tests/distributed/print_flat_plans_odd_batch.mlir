// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="plan=2:2,3;4:1,0" %s 2>&1 >/dev/null | FileCheck --check-prefix=ODD-BATCH %s

// A 16-point fft over the minor dimension of a 3x16 tensor whose batch of 3 is
// local. Odd primes on the batch are allowed: it is in no position and holds
// no mask digit. The input holds positions 2 and 3, and the output's held
// digits are the mirrors of positions 1 and 0, so the plan moves nothing at
// its ends.
// ODD-BATCH: remark: flat plan: runs 2 cost {{[0-9.]+}}
// ODD-BATCH-NEXT: mask digits [0 1] in [2 3] out [1 0]
// ODD-BATCH-NEXT: enter [2 3] -> [2 3] cost 0.000
// ODD-BATCH-NEXT: run 0 to 2 at [2 3] cost {{[0-9.]+}}
// ODD-BATCH-NEXT: change [2 3] -> [1 0] cost {{[0-9.]+}}
// ODD-BATCH-NEXT: run 1 to 4 at [1 0] cost {{[0-9.]+}}
// ODD-BATCH-NEXT: leave [1 0] -> [1 0] cost 0.000
// ODD-BATCH-NEXT: derivation block(array<i64: 4>)[base, base, base, base]

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @odd_batch(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 3 : <3>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<3><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f4 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3, 4]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [5, 6, 3, 4]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<3x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3, 4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [5, 6, 3, 4]] : unreduced_axes = []>]>} : (tensor<3x16xcomplex<f32>>) -> tensor<3x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<3x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
}
