// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-manifest-units="unit-plans=sparse unit-budget-doublings=0 record-unit-entries=true" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=communication" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COMMUNICATION
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-manifest-units="unit-plans=sparse unit-budget-doublings=0 record-unit-entries=true" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=communication-ids" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=IDS
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-manifest-units="unit-plans=sparse unit-budget-doublings=0 record-unit-entries=true" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=communication-channel" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHANNEL

// check-lowered-units fails on a communication op not lowered as it was
// priced, or whose device ids disagree with its summary. test_shift has no
// rules, so its unit is priced under sparse plans. The test-only mutations
// break one each:
// - the first priced communication op's form (communication);
// - the first pair of the first lowered communication op, retargeted across
//   the mesh axis the shift doesn't cross (communication-ids);
// - that op's channel handle, set to the other unit's (communication-channel).
// COMMUNICATION: error: check-lowered-units: unit 0's term 0 (test_shift) is not lowered as it was priced: piece {{[0-9]+}} is stablehlo.collective_permute {{.*}}, priced stablehlo.collective_permute {{.*}} (mutated)
// IDS: error: check-lowered-units: the device ids disagree with the communication summary: the pair (0, 1) crosses a digit of axis 1 that the summary doesn't declare
// CHANNEL: error: check-lowered-units: two communication ops share the channel handle

// Two test_shift units in a row on a mesh of two axes: axis 0 holds the top
// digit of the data, which is replicated over axis 1.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0, !p1]
func.func @shift_unit(%g: tensor<4xf32>) -> tensor<4xf32> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh0 : !p0, !p1
  %f0 = axis.factor %mesh#0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %local = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<4>) : tensor<4xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4xf32>):
    %t = distributed.Term "test_shift"(%arg0) roles <([i])->([i]) {i=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<4xf32>) -> tensor<4xf32>
    distributed.DistributedYield (%t : tensor<4xf32>)
  } {distributed.derivation_unit}
  %s = distributed.DistributedKernel (%r : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<4xf32>):
    %t = distributed.Term "test_shift"(%arg1) roles <([i])->([i]) {i=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<4xf32>) -> tensor<4xf32>
    distributed.DistributedYield (%t : tensor<4xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %s axes (%whole : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
  return %y : tensor<4xf32>
}
