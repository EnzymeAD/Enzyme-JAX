// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-flat-plans="settings=1 layouts=-,0,1,2;0,-,1,2;-,0,2,1;0,-,2,1;1,3,2,4;3,1,2,4;1,3,4,2;3,1,4,2;0,1,2,3;1,0,2,3;0,1,3,2;1,0,3,2;2,3,0,1;3,2,0,1;2,3,1,0;3,2,1,0;4,3,-,0;3,4,-,0;4,3,0,-;3,4,0,-" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-flat-plans="settings=1 layouts=-,0,1,2;0,-,1,2;-,0,2,1;0,-,2,1;1,3,2,4;3,1,2,4;1,3,4,2;3,1,4,2;0,1,2,3;1,0,2,3;0,1,3,2;1,0,3,2;2,3,0,1;3,2,0,1;2,3,1,0;3,2,1,0;4,3,-,0;3,4,-,0;4,3,0,-;3,4,0,- relayout-key=check" %s 2>&1 >/dev/null | FileCheck --check-prefixes=CHECK,CHECKED %s

// Five 32-point ffts on a 4x4 mesh, solved in turn with one set of relayout
// forms, so each unit's `patterns` counts the ChangePatterns no earlier unit
// met. Each unit has four mask digits, two per physical axis, and ends that
// leave one digit replicated: swapping a held and a replicated digit of one
// axis isn't a relabelling of positions, so those relayouts share a pattern
// only through same-axis order. The alphabet holds every swap of its layouts
// within an axis. Under relayout-key=check each relayout priced by another's
// pattern is also priced by its own tensors, the pass failing on a different
// price, or on different steps where the two differ only in positions.

// @unswapped meets every pattern first.
// CHECK: remark: settings 1 {{.*}} patterns {{[1-9][0-9]*}}

// Its ends with the first axis's two digits swapped, then the second's, then
// the input's digits swapped on both axes: the same relayouts up to swapping
// digits of one axis, so no new pattern.
// CHECK: remark: settings 1 {{.*}} patterns 0{{ }}
// CHECKED-SAME: checked {{[1-9][0-9]*}}
// CHECK: remark: settings 1 {{.*}} patterns 0{{ }}
// CHECKED-SAME: checked {{[1-9][0-9]*}}
// CHECK: remark: settings 1 {{.*}} patterns 0{{ }}
// CHECKED-SAME: checked {{[1-9][0-9]*}}

// @axes_swapped swaps the two axes, which a pattern keeps apart even with
// equal links, so it meets new patterns.
// CHECK: remark: settings 1 {{.*}} patterns {{[1-9][0-9]*}}

!p0 = !distributed.physical_comm_axis<4, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
// The unit every other case is a swap of.
func.func @unswapped(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 0, 1, 2, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 0, 1, 2, 7]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// @unswapped with its first axis's two digits swapped on both ends.
func.func @first_axis_swapped(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 1, 0, 2, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 1, 0, 2, 7]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// @unswapped with its second axis's two digits swapped on both ends.
func.func @second_axis_swapped(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 3, 2, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 0, 1, 3, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3, 2, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 0, 1, 3, 7]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// @unswapped with both axes' digits swapped on its input only.
func.func @input_swapped(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 3, 2, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 0, 1, 2, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 3, 2, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 0, 1, 2, 7]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// @unswapped with its two axes swapped.
func.func @axes_swapped(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[2, 0, 1, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 2, 3, 0, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2, 0, 1, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 2, 3, 0, 7]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

// The same units on slow links, where a relayout's transfers, not its
// launches, decide its price: same-axis swaps still price alike.
// CHECK: remark: settings 1 {{.*}} patterns {{[1-9][0-9]*}}
// CHECK: remark: settings 1 {{.*}} patterns 0{{ }}
// CHECKED-SAME: checked {{[1-9][0-9]*}}
// CHECK: remark: settings 1 {{.*}} patterns 0{{ }}
// CHECKED-SAME: checked {{[1-9][0-9]*}}
// CHECK: remark: settings 1 {{.*}} patterns 0{{ }}
// CHECKED-SAME: checked {{[1-9][0-9]*}}
// CHECK: remark: settings 1 {{.*}} patterns {{[1-9][0-9]*}}

!p0 = !distributed.physical_comm_axis<4, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1] {axis_bandwidths = [1.0e6, 1.0e6], axis_latencies = [1.0e-6, 1.0e-6]}
// The unit every other case is a swap of.
func.func @unswapped(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 0, 1, 2, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 0, 1, 2, 7]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// @unswapped with its first axis's two digits swapped on both ends.
func.func @first_axis_swapped(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 1, 0, 2, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 1, 0, 2, 7]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// @unswapped with its second axis's two digits swapped on both ends.
func.func @second_axis_swapped(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 3, 2, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 0, 1, 3, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3, 2, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 0, 1, 3, 7]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// @unswapped with both axes' digits swapped on its input only.
func.func @input_swapped(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 3, 2, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 0, 1, 2, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 3, 2, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 0, 1, 2, 7]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// @unswapped with its two axes swapped.
func.func @axes_swapped(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[2, 0, 1, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 2, 3, 0, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2, 0, 1, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 2, 3, 0, 7]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
