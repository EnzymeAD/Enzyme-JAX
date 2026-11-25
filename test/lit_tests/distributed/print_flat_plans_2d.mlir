// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="plan=0.1:1,5;2.4:2,4;4.4:0,6" %s 2>&1 >/dev/null | FileCheck --check-prefix=LATTICE %s

// A 16x16 fft on a 2x2 mesh, each dimension (2)(2@k)(4): dimension 0's
// positions are 0-3 and dimension 1's 4-7, the 4 cut into two prime digits. A
// run consumes a next stretch of each dimension, possibly empty: the first
// takes one position of dimension 1 alone, so the derivation's first block
// step splits only dimension 1. The second takes the rest of dimension 1 with
// half of dimension 0, and the last level's key has dimension 0 alone.
// LATTICE: remark: flat plan: runs 3 cost {{[0-9.]+}}
// LATTICE-NEXT: mask digits [0 1] in [1 5] out [2 6]
// LATTICE-NEXT: enter [1 5] -> [1 5] cost 0.000
// LATTICE-NEXT: run 0 to 0.1 at [1 5] cost {{[0-9.]+}}
// LATTICE-NEXT: change [1 5] -> [2 4] cost {{[0-9.]+}}
// LATTICE-NEXT: run 1 to 2.4 at [2 4] cost {{[0-9.]+}}
// LATTICE-NEXT: change [2 4] -> [0 6] cost {{[0-9.]+}}
// LATTICE-NEXT: run 2 to 4.4 at [0 6] cost {{[0-9.]+}}
// LATTICE-NEXT: leave [0 6] -> [2 6] cost {{[0-9.]+}}
// LATTICE-NEXT: derivation block(array<i64: 1, 2>)[base, base, base, block(array<i64: 4, 8>)[base, base, base, base]]

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @v2(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f4 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 4 : <4>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 4 : <4>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<4><4, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 4 : <4>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<4><4, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2], [3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 1, 7], [8, 4, 9]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<4>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<16x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16, 16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], [3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 1, 7], [8, 4, 9]] : unreduced_axes = []>]>} : (tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
}
