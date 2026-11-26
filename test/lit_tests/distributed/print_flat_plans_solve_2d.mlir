// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=1,5;2,4;0,6;2,6;3,7;7,3" %s 2>&1 >/dev/null | FileCheck --check-prefix=LATTICE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=1,5;2,4;0,6;2,6;3,7;7,3 prune=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=LATTICE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=1,5;2,4;0,6;2,6;3,7;7,3 relayout-key=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=LATTICE %s

// A 16x16 fft on a 2x2 mesh, each dimension (2)(2@k)(4): positions 0-3 and
// 4-7 on 25 lattice points. Over six layouts (150 states) the solve finds a
// path through the lattice, places it and re-prices it. Under prune=check
// the pass fails unless the pruned and unpruned DPs agree at every state.
// Under relayout-key=check it fails unless relayouts moving positions of
// either dimension price and plan alike by pattern and by their own tensors.
// LATTICE: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// LATTICE-NEXT: mask digits [0 1] in [1 5] out [2 6]
// LATTICE: solve: states 150 cost {{[0-9.]+}} re-price {{[0-9.]+}}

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
