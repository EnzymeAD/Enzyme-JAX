// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=flat-plan=4:-,-" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SINGLE
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=flat-plan=2:2,3;4:0,1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TWO-RUNS

// A 16-point fft batched 2x2 on a mesh of three axes of 2. Mesh digit 0
// holds batch dimension 0 at both ends, so it is frozen and mask digits 1 and
// 2 are the ones a layout names. A flat plan lays the unit's batch out after
// a term's own batch, the general plan in the tensor's digit order; the
// conversion still agrees with it digit by digit.

// One run, replicated: the ends relay every held position away and back,
// and the frozen batch digit stays held on both sides.
// SINGLE: mask digits [1 2] frozen [0]
// SINGLE: end input 0: contract (2@0)(2)(2@1 2@2 2 2) tensor (2@0)(2)(2 2 2 2)
// SINGLE-NEXT: end output 0: contract (2@0)(2)(2 2 2@1 2@2) tensor (2@0)(2)(2 2 2 2)
// SINGLE: segment plan agrees with flat plan

// Two runs, each holding the other run's positions.
// TWO-RUNS: segment 0: terms [0 1] tensors [0 1 2]
// TWO-RUNS-NEXT: segment 1: terms [3] tensors [3 4]
// TWO-RUNS: end input 0: contract (2@0)(2)(2@1 2@2 2 2) tensor (2@0)(2)(2 2 2@1 2@2)
// TWO-RUNS-NEXT: end output 0: contract (2@0)(2)(2 2 2@1 2@2) tensor (2@0)(2)(2 2 2@2 2@1)
// TWO-RUNS: segment plan agrees with flat plan


!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
func.func @flat_plan_agreement_batch_major(%x: tensor<1x1x1xcomplex<f32>>) -> tensor<1x1x1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 2 : <2>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [6, 7, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x2x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [6, 7, 2, 3]] : unreduced_axes = []>]>} : (tensor<2x2x16xcomplex<f32>>) -> tensor<2x2x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<2x2x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1x1xcomplex<f32>>
}
}
