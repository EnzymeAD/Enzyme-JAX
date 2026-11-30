// RUN: enzymexlamlir-opt --verify-diagnostics --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=lowering,assignment,reads" %s -o /dev/null
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=collective" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COLLECTIVE
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=pieces" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PIECES
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=outputs" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OUTPUTS
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=kind" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=KIND
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=outside" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OUTSIDE
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=skip" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SKIP
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=run" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRICED-KEY
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=glued" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GLUED

// check-lowered-units fails on a term not lowered as it was priced, naming the
// unit, the term and each comparison that failed. The test-only mutations
// break one term each: the first's lowered run kernel (which holds the glue
// after the term), the second's priced assignment and the third's priced
// reads.
// The other runs break one comparison each, named by their prefix:
// - the first priced collective's normal form (collective);
// - the first priced run's text key (priced-key): that run holds the glue
//   after its term, so it is the term emitted without glue that differs;
// - the first run holding folded glue, in the module it was spliced from, by
//   more than reshapes and transposes (glued);
// - the first term's priced piece count (pieces);
// - the source of the first term's first priced output (outputs);
// - the first term's first priced piece's kind (kind);
// - what the first run kernel reads, through an op outside its term (outside);
// - whether the first term is compared at all, so that its priced term has no
//   lowered term compared with it (skip).
// COLLECTIVE: error: check-lowered-units: unit 0's term {{[0-9]+}} (srt_swap) is not lowered as it was priced: piece {{[0-9]+}}'s normal form is
// COLLECTIVE: (mutated)
// PRICED-KEY: error: check-lowered-units: unit 0's term 0 ({{[a-z_]+}}) is not lowered as it was priced: piece 0's kernel module without its glue differs from the priced one
// GLUED: error: check-lowered-units: unit 0's term 0 ({{[a-z_]+}}) is not lowered as it was priced: {{.*}}piece 0's kernel module with its glue differs from the one without it in more than reshapes and transposes
// PIECES: error: check-lowered-units: unit 0's term 0 ({{[a-z_]+}}) is not lowered as it was priced: it is lowered as {{[0-9]+}} pieces, priced as {{[0-9]+}}
// OUTPUTS: error: check-lowered-units: unit 0's term 0 ({{[a-z_]+}}) is not lowered as it was priced: its outputs are {{.*}}, priced {{.*}}
// KIND: error: check-lowered-units: unit 0's term 0 ({{[a-z_]+}}) is not lowered as it was priced: piece 0 is a {{run|collective}}, priced a {{run|collective}}
// OUTSIDE: error: check-lowered-units: unit 0's term 0 ({{[a-z_]+}}) is not lowered as it was priced: piece 0 reads a value from outside its term
// SKIP: error: check-lowered-units: unit 0's priced term 0 ({{[a-z_]+}}) has no lowered term compared with it

// A sort of 8 whose top digit the mesh's one axis holds, priced first from
// its fixed plan (distributed-print-kernel-costs).
!p0 = !distributed.physical_comm_axis<2, 1>
// expected-remark-re@below {{check-lowered-units: unit 0: {{[0-9]+}} terms compared with their priced plan}}
module {
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @negative_mutated_sort_chain(%g: tensor<8xf32>) -> tensor<8xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %local = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
  // expected-remark@+4 {{kernel cost}}
  // expected-error-re@+3 {{check-lowered-units: unit 0's term {{[0-9]+}} ({{[a-z_]+}}) is not lowered as it was priced: piece {{[0-9]+}}'s kernel module differs from the one spliced with its glue}}
  // expected-error-re@+2 {{is not lowered as it was priced: its assignment is {{.*}}, priced {{.*}} (mutated)}}
  // expected-error-re@+1 {{is not lowered as it was priced: piece 0 reads {{.*}}, priced {{.*}}, input 99}}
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
}
