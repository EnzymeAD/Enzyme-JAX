// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=2,3;0,1;1,0;3,2 brute-force=true" %s 2>&1 >/dev/null | FileCheck --check-prefix=BRUTE-FORCE %s

// A 4x4 fft on a 2x2 mesh, each dimension (2@k)(2): positions 0-1 and 2-3 on
// 9 lattice points. The pass prices every legal flat plan over the four
// layouts term by term and fails unless the solve's cost is their minimum.
// Counting the plans by hand: [2 3] and [3 2] hold dimension 1's positions
// and [0 1] and [1 0] dimension 0's, so a run moves along one dimension at a
// layout of the other's two. With a and b runs on each dimension (each
// dimension's two positions in one or two runs), a path interleaves them in
// C(a+b, a) ways at 2^(a+b) layouts: 2*2*2 + 2*(3*8) + 6*16 = 152.
// BRUTE-FORCE: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// BRUTE-FORCE: solve: states 36 cost {{[0-9.]+}} re-price {{[0-9.]+}}
// BRUTE-FORCE-NEXT: brute force: plans 152 minimum {{[0-9.]+}}

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @x4(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1], [2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 0], [5, 2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<4x4xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [4, 4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 0], [5, 2]] : unreduced_axes = []>]>} : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x4xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
}
