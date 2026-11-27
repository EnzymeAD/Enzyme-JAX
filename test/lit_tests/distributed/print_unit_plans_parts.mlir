// RUN: enzymexlamlir-opt --split-input-file --verify-each --mlir-print-op-on-diagnostic=false --distributed-print-unit-plans %s 2>&1 >/dev/null | FileCheck %s

// A derivation unit whose operator is a program-form term of a kind without a
// lowering (the sort family, stencil, scan) is priced from its kind's parts,
// as print-general-plans prices such a term.

// A sort of 8 whose ordered digits are local: the base string places, and
// the one sort term is priced from its parts.
// CHECK-LABEL: remark: unit plan: contract 0:[L=8] chose base: 0:[L=8] by base cost {{[0-9.]+}}
// CHECK-NEXT: term 0 sort: (8)(2@0) -> (8)(2@0) local 8x1 -> 8x1 cost {{[0-9.]+}}
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @sort_unit(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %batch = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %sorted = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
    axes (%batch : !axis.factor_group<2>, %sorted : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<8x2xf32>):
    %t = distributed.Term "sort"(%arg0) roles <([i, j])->([i, j]) {i=8, j=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<8x2xf32>) -> tensor<8x2xf32>
    distributed.DistributedYield (%t : tensor<8x2xf32>)
  } {distributed.derivation_unit}
  return %r : tensor<1x1xf32>
}

// -----

// A sort of 8 whose top digit is held: the plan splits it off through the
// bitonic rules into srt_swaps. The swap over the held digit gathers its pair
// of devices, so its parts include a collective, which the term's price
// counts; the materialized plan has no mesh in scope, so the parts must
// resolve it from the query's setup.
// CHECK-LABEL: remark: unit plan: contract 0:[c0=2], 1:[L=4] chose 0:
// CHECK: term {{[0-9]+}} srt_swap: (2@0)(2)(2) -> (2@0)(2)(2) local 1x2x2 -> 1x2x2 cost {{[0-9]{4,}\.[0-9]+}}
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @sort_unit_held(%x: tensor<1xf32>) -> tensor<1xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %local = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %r = distributed.DistributedKernel (%x : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8xf32>):
    %t = distributed.Term "sort"(%arg0) roles <([i])->([i]) {i=8}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<8xf32>) -> tensor<8xf32>
    distributed.DistributedYield (%t : tensor<8xf32>)
  } {distributed.derivation_unit}
  return %r : tensor<1xf32>
}
