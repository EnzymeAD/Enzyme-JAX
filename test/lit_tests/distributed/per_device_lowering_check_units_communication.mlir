// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="unit-plans=sparse unit-budget-doublings=0 record-unit-entries=true" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECKED --implicit-check-not=error
// RUN: enzymexlamlir-opt --verify-each --distributed-search-lowering-pipeline="unit-plans=sparse unit-budget-doublings=0 check-lowered-units=true" --distributed-to-stablehlo %s 2>&1 | FileCheck %s --check-prefix=PIPELINE --implicit-check-not=error --implicit-check-not=distributed.communication
// RUN: enzymexlamlir-opt --distributed-search-lowering-pipeline="unit-plans=sparse unit-budget-doublings=0" --distributed-print-hlo-collectives=check-summaries %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SUMMARIES --implicit-check-not=error

// check-lowered-units compares a term's communication pieces with the priced
// ones by their form, and checks each lowered communication op's device ids
// against its summary and its channel against the module's other
// communication. test_shift has no rules, so its units are priced under
// sparse plans.
// - The CHECKED run: the manifest prices and records each unit's entry.
// - The PIPELINE run: the lowering pipeline runs the same check, and the
//   export keeps the permutes and drops their summaries.
// - The SUMMARIES run: the exported-program decoder reads each lowered
//   permute's ids and prices it as its summary does.

// Two test_shift units in a row, each with the top digit of its data on the
// mesh's one axis: each term cuts at its permute, and the module's two
// permutes have channels of their own.
// CHECKED: remark: check-lowered-units: unit 0: 1 terms compared with their priced plan
// CHECKED: remark: check-lowered-units: unit 1: 1 terms compared with their priced plan
// CHECKED: (S) 2 terms-checked
// PIPELINE: remark: check-lowered-units: unit 0: 1 terms compared with their priced plan
// PIPELINE: remark: check-lowered-units: unit 1: 1 terms compared with their priced plan
// PIPELINE-LABEL: func.func private @main_per_device
// PIPELINE: "stablehlo.collective_permute"{{.*}}handle = [[FIRST:[0-9]+]],
// PIPELINE: "stablehlo.collective_permute"
// PIPELINE-NOT: handle = [[FIRST]],
// PIPELINE-SAME: source_target_pairs
// SUMMARIES: remark: check-summaries: 2 permutes agree with their summaries, 0 collectives decode to one step of their kind
module {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l1 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %l1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<4xf32>) -> tensor<4xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<4>) : tensor<4xf32> -> tensor<1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%group : !axis.factor_group<4>) {
    ^bb0(%arg1: tensor<4xf32>):
      %t = distributed.Term "test_shift"(%arg1) roles <([i])->([i]) {i=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<4xf32>) -> tensor<4xf32>
      distributed.DistributedYield (%t : tensor<4xf32>)
    } {distributed.derivation_unit}
    %2 = distributed.DistributedKernel (%1 : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%group : !axis.factor_group<4>) {
    ^bb0(%arg2: tensor<4xf32>):
      %t = distributed.Term "test_shift"(%arg2) roles <([i])->([i]) {i=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<4xf32>) -> tensor<4xf32>
      distributed.DistributedYield (%t : tensor<4xf32>)
    } {distributed.derivation_unit}
    %3 = distributed.CastLocalToGlobal %2 axes (%group : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
    distributed.DistributedYield (%3 : tensor<4xf32>)
  }) : (!axis.factor_group<4>) -> ()
}
