// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-manifest-units=unit-plans=fixed %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-manifest-units=unit-plans=fixed --distributed-manifest-units=unit-plans=fixed %s -o /dev/null

// distributed-manifest-units passes each chunked term's distributed.chunk
// item from the unit to the kernel or edge it builds for the term, with the
// item's place moved from the term's output view to the view the kernel
// yields or the edge's output is in. The second RUN line checks that every
// passed item carries its digit where it lands, as the next reader of the
// attribute checks it.

// The 4x8 fft of manifest_units.mlir whose batch is held by mesh digit 1 then
// a local 2 (fixed plan: dft, twiddle, relayout, dft, twiddle, relayout,
// dft). Terms 0 to 5 output the batch as dimension 3 or 2, its local 2 as
// digit 1; the last kernel yields the contract's output view, whose batch is
// dimension 0. The twiddles carry no chunk.
// CHECK-LABEL: func.func @pass_chunks(
// CHECK: } {distributed.chunk = {digit = 1 : i64, dimension = 3 : i64, extents = array<i64: 2>, position = 0 : i64, run = 0 : i64, stage = 0 : i64}, distributed.derivation_term = array<i64: 0, 0>}
// CHECK: } {distributed.derivation_term = array<i64: 0, 1>}
// CHECK: distributed.Await %{{.*}} {distributed.chunk = {digit = 1 : i64, dimension = 3 : i64, extents = array<i64: 2>, position = 1 : i64, run = 0 : i64, stage = 0 : i64}, distributed.derivation_term = array<i64: 0, 2>}
// CHECK: } {distributed.derivation_term = array<i64: 0, 3>}
// CHECK: } {distributed.derivation_term = array<i64: 0, 4>}
// CHECK: distributed.Await %{{.*}} {distributed.chunk = {digit = 1 : i64, dimension = 2 : i64, extents = array<i64: 2>, position = 0 : i64, run = 1 : i64, stage = 0 : i64}, distributed.derivation_term = array<i64: 0, 5>}
// CHECK: } {distributed.chunk = {digit = 1 : i64, dimension = 0 : i64, extents = array<i64: 2>, position = 0 : i64, run = 1 : i64, stage = 1 : i64}, distributed.derivation_term = array<i64: 0, 6>}
// CHECK-NEXT: return
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @pass_chunks(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f3 : !axis.axis_factor<!p0, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 4 : <4>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 3, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}, {term = 2, run = 0, dimension = 3, digit = 1, extents = array<i64: 2>, stage = 0, position = 1}, {term = 5, run = 1, dimension = 2, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}, {term = 6, run = 1, dimension = 2, digit = 1, extents = array<i64: 2>, stage = 1, position = 0}]}
  return %y : tensor<1x1xcomplex<f32>>
}

