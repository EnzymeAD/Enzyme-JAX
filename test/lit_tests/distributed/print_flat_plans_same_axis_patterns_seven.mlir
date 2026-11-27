// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="settings=1 layouts=0,-,1,2,3,4,5;-,0,1,2,3,4,5;1,2,3,4,5,6,-;2,1,3,4,5,6,-" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="settings=1 layouts=0,-,1,2,3,4,5;-,0,1,2,3,4,5;1,2,3,4,5,6,-;2,1,3,4,5,6,- relayout-key=check" %s 2>&1 >/dev/null | FileCheck %s

// Above six mask digits a ChangePattern keeps mesh-digit order, since plan()'s
// variant trim could otherwise make same-axis order inexact
// (kMaxSameAxisDigits). Two 256-point ffts on an 8x4x4 mesh, solved in turn
// with one set of relayout forms, each with seven mask digits and ends that
// leave one replicated, the second swapping two of the first axis's digits:
// unlike print_flat_plans_same_axis_patterns.mlir's swaps, it meets new
// patterns.
// CHECK: remark: settings 1 {{.*}} patterns {{[1-9][0-9]*}}
// CHECK: remark: settings 1 {{.*}} patterns {{[1-9][0-9]*}}

!p0 = !distributed.physical_comm_axis<8, 16>
!p1 = !distributed.physical_comm_axis<4, 4>
!p2 = !distributed.physical_comm_axis<4, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
// A 256-point fft whose seven mask digits leave one replicated.
func.func @unswapped_seven_digits(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<8, 16><2, 4>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<8, 16>, 2, 4>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<8, 16><2, 2>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 16>, 2, 2>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<8, 16><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 16>, 2, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f4 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f5 = axis.factor %mesh#2 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f6 = axis.factor %mesh#2 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 2 : <2>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 2 : <2>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l10 = distributed.DeviceLocalAxis 2 : <2>
  %f10 = axis.factor %l10 : !distributed.device_local_axis<2><2, 1>
  %s10 = axis.product (%f10 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 2, 3, 4, 5, 6, 7, 8]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[9, 0, 1, 2, 3, 4, 5, 10]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>, %s10 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<256xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [256] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 2, 3, 4, 5, 6, 7, 8]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[9, 0, 1, 2, 3, 4, 5, 10]] : unreduced_axes = []>]>} : (tensor<256xcomplex<f32>>) -> tensor<256xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<256xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
// @unswapped_seven_digits with its first two digits swapped on both ends.
func.func @first_axis_swapped_seven_digits(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<8, 16><2, 4>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<8, 16>, 2, 4>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<8, 16><2, 2>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 16>, 2, 2>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<8, 16><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 16>, 2, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 4><2, 2>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %f4 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 4><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %f5 = axis.factor %mesh#2 : !distributed.physical_comm_axis<4, 1><2, 2>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f6 = axis.factor %mesh#2 : !distributed.physical_comm_axis<4, 1><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 2 : <2>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 2 : <2>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l10 = distributed.DeviceLocalAxis 2 : <2>
  %f10 = axis.factor %l10 : !distributed.device_local_axis<2><2, 1>
  %s10 = axis.product (%f10 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 2, 3, 4, 5, 6, 7, 8]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[9, 1, 0, 2, 3, 4, 5, 10]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>, %s10 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<256xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [256] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2, 3, 4, 5, 6, 7, 8]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[9, 1, 0, 2, 3, 4, 5, 10]] : unreduced_axes = []>]>} : (tensor<256xcomplex<f32>>) -> tensor<256xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<256xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
