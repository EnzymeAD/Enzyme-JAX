// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="settings=1 layouts=-,-,2,3;-,-,3,2;2,3,-,-;3,-,2,-;-,2,-,3;2,-,-,3;-,3,2,-" %s 2> %t.on >/dev/null
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="settings=1 layouts=-,-,2,3;-,-,3,2;2,3,-,-;3,-,2,-;-,2,-,3;2,-,-,3;-,3,2,- term-key=off" %s 2> %t.off >/dev/null
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="settings=1 layouts=-,-,2,3;-,-,3,2;2,3,-,-;3,-,2,-;-,2,-,3;2,-,-,3;-,3,2,- term-key=check" %s 2> %t.check >/dev/null
// RUN: awk '/ remark: settings / { for (i = 1; i <= NF; i++) { if ($i == "terms") terms[FILENAME] = $(i + 1); if ($i == "terms-checked") { checked = $(i + 1); seen = 1 } } } END { on = terms[ARGV[1]]; off = terms[ARGV[2]]; print "on", (off > 0 && on == off ? "as off" : "not as off"), "check", (terms[ARGV[3]] == off && seen && checked == 0 ? "as off, none checked" : "otherwise") }' %t.on %t.off %t.check | FileCheck %s

// print_flat_plans_term_key.mlir's seven layouts on a mesh whose id strides
// overlap (<4, 2> and <4, 1>), where canonical term keys can merge terms that
// price differently (lns::termKeysApply). The pricer keys terms positionally
// there whatever term-key asks:
// - term-key=on prices as many terms at their own assignment as term-key=off;
// - term-key=check prices the same and compares none.
// CHECK: on as off check as off, none checked

!p0 = !distributed.physical_comm_axis<4, 2>
!p1 = !distributed.physical_comm_axis<4, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @positions_two_and_three_held_non_dense_mesh(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 2><2, 2>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 2>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 1>)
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
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 2 : <2>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l10 = distributed.DeviceLocalAxis 2 : <2>
  %f10 = axis.factor %l10 : !distributed.device_local_axis<2><2, 1>
  %s10 = axis.product (%f10 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l11 = distributed.DeviceLocalAxis 2 : <2>
  %f11 = axis.factor %l11 : !distributed.device_local_axis<2><2, 1>
  %s11 = axis.product (%f11 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5, 6, 7]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[8, 9, 10, 11, 0, 1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>, %s10 : !axis.factor_group<2>, %s11 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<256xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [256] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5, 6, 7]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[8, 9, 10, 11, 0, 1, 2, 3]] : unreduced_axes = []>]>} : (tensor<256xcomplex<f32>>) -> tensor<256xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<256xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
