// RUN: enzymexlamlir-opt --verify-each --distributed-print-kernel-costs --distributed-manifest-units=record-unit-entries=true --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error

// A module that a manifest run already tagged (@earlier, its kernel unit 0's
// term 0) and that holds a unit still to manifest (@sort_chain, the sort of
// 8 of per_device_lowering_check_units.mlir). The manifest run numbers its
// unit after the existing tag, so check-lowered-units skips the earlier unit,
// which the record has no entry for, and compares the new one with its own
// entry rather than the earlier kernel with the new unit's term 0.
// CHECK: remark: check-lowered-units: unit 0: no priced entry was kept, so its 1 terms are not compared
// CHECK: remark: check-lowered-units: unit 1: {{[1-9][0-9]*}} terms compared with their priced plan
// CHECK: (S) {{[1-9][0-9]*}} terms-checked
// CHECK: (S) 1 units-skipped
!p0 = !distributed.physical_comm_axis<2, 1>
!l2 = !distributed.device_local_axis<2>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @earlier(%g: tensor<2x2x2xf32>) -> tensor<2x2x2xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !l2 <2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!l2, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !l2 <2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!l2, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !l2 <2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!l2, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !l2 <2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!l2, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s2 : !axis.factor_group<2>, %s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>) : tensor<2x2x2xf32> -> tensor<1x1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1x1xf32>) <[<dim_partitioning_axes = [[2], [0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf32>) <[<dim_partitioning_axes = [[3], [0], [4]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<2x2x2xf32>):
    %t = stablehlo.transpose %arg1, dims = [2, 1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2]] : unreduced_axes = []>]>} : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
    %s = distributed.Term "srt_swap"(%t) roles <([i, j, k])->([i, j, k]) {i=2, j=2, k=2}> params {flip_dimensions = 1 : i64} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [0], [4]] : unreduced_axes = []>]>} : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
    distributed.DistributedYield (%s : tensor<2x2x2xf32>)
  } {distributed.derivation_term = array<i64: 0, 0>}
  %y = distributed.CastLocalToGlobal %r axes (%s3 : !axis.factor_group<2>, %s0 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) : tensor<1x1x1xf32> -> tensor<2x2x2xf32>
  return %y : tensor<2x2x2xf32>
}
func.func @sort_chain(%g: tensor<8xf32>) -> tensor<8xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %local = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8xf32>):
    %t = distributed.Term "sort"(%arg0) roles <([i])->([i]) {i=8}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<8xf32>) -> tensor<8xf32>
    distributed.DistributedYield (%t : tensor<8xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
  return %y : tensor<8xf32>
}

