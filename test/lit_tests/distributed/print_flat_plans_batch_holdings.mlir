// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="widen=1" %s 2> %t.on >/dev/null
// RUN: FileCheck %s < %t.on
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="widen=1 tables=check" %s 2> %t.check >/dev/null
// RUN: diff %t.on %t.check

// Two 16-point ffts over the minor dimension of a 2x2x16 tensor on a 2x2x2
// mesh. Mesh axis 0 holds batch dimension 0 in @batch_major and batch
// dimension 1 in @batch_minor, so both units have mesh axes 1 and 2 as their
// mask digits but differ in what holds their batch: they have different run
// keys and price their runs on their own probes. Under tables=check every
// table's run prices are compared with the unit's own, and the print is the
// default's to the byte.
// CHECK-LABEL: remark: flat plan:
// CHECK: mask digits [1 2]
// CHECK: tables: run keys 1 columns priced
// CHECK-LABEL: remark: flat plan:
// CHECK: mask digits [1 2]
// CHECK: tables: run keys 2 columns priced

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
func.func @batch_major(%x: tensor<1x1x1xcomplex<f32>>) -> tensor<1x1x1xcomplex<f32>> {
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
func.func @batch_minor(%x: tensor<1x1x1xcomplex<f32>>) -> tensor<1x1x1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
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
