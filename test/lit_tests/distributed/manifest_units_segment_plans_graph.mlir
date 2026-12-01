// RUN: enzymexlamlir-opt --split-input-file --verify-each "--distributed-manifest-units=segment-plan=block,base,base,base,base,base,base|-;-" %s | FileCheck %s --check-prefixes=UNHELD,ENDS --implicit-check-not=distributed.derivation_unit
// RUN: enzymexlamlir-opt --split-input-file --verify-each "--distributed-manifest-units=segment-plan=block,base,base,base,base,base,base|0;-" %s | FileCheck %s --check-prefix=HELD --implicit-check-not=distributed.derivation_unit
// RUN: enzymexlamlir-opt --split-input-file --verify-each "--distributed-search-lowering-pipeline=segment-plan=block,base,base,base,base,base,base|0;- check-lowered-units=true" %s 2>%t.checked | FileCheck %s --check-prefix=PER-DEVICE --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: FileCheck %s --check-prefix=CHECKED --implicit-check-not=error < %t.checked
// RUN: not enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false "--distributed-manifest-units=segment-plan=block,base,base,base,base,base,base|0;- record-unit-entries=true" --refine-partitioning-slots "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=skip,skip,skip,lowering" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MUTATED

// The affine scan of 16 on a mesh of one two-way axis through its block rule:
// a scan of the blocks (term 0), their totals (1), a relayout of the totals
// (2), an exclusive scan of them (3), a relayout back (4) and a combine (5)
// that reads both the placed totals and the blocks. The plan holds nothing
// (`-;-`), or holds the blocks' top digit in segment 0 (`0;-`), the segment
// of the blocks, their totals and the combine; segment 1, the exclusive scan
// of the totals, holds nothing. A case ends at the next split's label, since
// SSA names repeat from split to split.

// With nothing held and a contract holding nothing, the relayouts move
// nothing: four kernels and no edge. The combine's kernel reads the exclusive
// scan's result and the blocks, which the totals' kernel also reads.
// UNHELD-LABEL: func.func @lower_scan_block_unheld
// UNHELD-NOT: distributed.Collective
// UNHELD: %[[BLOCKS:.*]] = distributed.DistributedKernel (%{{[^ ]*}} :
// UNHELD: distributed.Term "scan"
// UNHELD-NOT: distributed.Collective
// UNHELD: %[[TOTALS:.*]] = distributed.DistributedKernel (%[[BLOCKS]] :
// UNHELD: distributed.Term "scan_total"
// UNHELD-NOT: distributed.Collective
// UNHELD: %[[EXCLUSIVE:.*]] = distributed.DistributedKernel (%[[TOTALS]] :
// UNHELD: distributed.Term "scan"
// UNHELD-NOT: distributed.Collective
// UNHELD: distributed.DistributedKernel (%[[EXCLUSIVE]] : {{.*}}, %[[BLOCKS]] :
// UNHELD: distributed.Term "scan_combine"
// UNHELD-NOT: distributed.Collective
// UNHELD: return
// UNHELD-LABEL: func.func @lower_scan_block_held

// The blocks' top digit held in segment 0 as the contract holds it: no end
// moves, and each relayout is an edge tagged with its term. The first gathers
// the totals for the exclusive scan, the second slices them back, and the
// combine reads the second edge's result beside the blocks.
// HELD-LABEL: func.func @lower_scan_block_held
// HELD-NOT: distributed.Collective
// HELD: %[[BLOCKS:.*]] = distributed.DistributedKernel (%{{[^ ]*}} :
// HELD: distributed.Term "scan"
// HELD: %[[TOTALS:.*]] = distributed.DistributedKernel (%[[BLOCKS]] :
// HELD: distributed.Term "scan_total"
// HELD: distributed.Collective %[[TOTALS]]
// HELD-NEXT: %[[GATHERED:.*]] = distributed.Await {{.*}} {distributed.derivation_term = array<i64: 0, 2>}
// HELD-NEXT: %[[EXCLUSIVE:.*]] = distributed.DistributedKernel (%[[GATHERED]] :
// HELD: distributed.Term "scan"
// HELD: distributed.Collective %[[EXCLUSIVE]]
// HELD-NEXT: %[[PLACED:.*]] = distributed.Await {{.*}} {distributed.derivation_term = array<i64: 0, 4>}
// HELD-NEXT: distributed.DistributedKernel (%[[PLACED]] : {{.*}}, %[[BLOCKS]] :
// HELD: distributed.Term "scan_combine"
// HELD-NOT: distributed.Collective
// HELD: return
// HELD-LABEL: func.func @lower_scan_block_moving_ends

// A contract holding the blocks' top digit and a plan holding nothing: the
// input end gathers before the first kernel and the output end slices after
// the combine, tagged after the six terms (input end 0 as 6, output end 0 as
// 7); the relayouts move nothing.
// ENDS-LABEL: func.func @lower_scan_block_moving_ends
// ENDS: distributed.Collective
// ENDS-NEXT: %[[ENTERED:.*]] = distributed.Await {{.*}} {distributed.derivation_term = array<i64: 0, 6>}
// ENDS-NEXT: %[[BLOCKS:.*]] = distributed.DistributedKernel (%[[ENTERED]] :
// ENDS-NOT: distributed.Collective
// ENDS: %[[COMBINED:.*]] = distributed.DistributedKernel (%{{[^ ]*}} : {{.*}}, %[[BLOCKS]] :
// ENDS: distributed.Term "scan_combine"
// ENDS: distributed.Collective %[[COMBINED]]
// ENDS-NEXT: %[[LEFT:.*]] = distributed.Await {{.*}} {distributed.derivation_term = array<i64: 0, 7>}
// ENDS: distributed.CastLocalToGlobal %[[LEFT]]

// Through the search's lowering pipeline, every split lowers per device, and
// check-lowered-units finds each kernel lowered as it was priced.
// PER-DEVICE-LABEL: func.func @lower_scan_block_unheld
// PER-DEVICE-LABEL: func.func @lower_scan_block_held
// PER-DEVICE-LABEL: func.func @lower_scan_block_moving_ends
// CHECKED-COUNT-3: check-lowered-units: unit 0: 4 terms compared with their priced plan

// With the combine's lowering broken on purpose, the check reports the
// combine (term 5 of the derivation, the fourth kernel compared).
// MUTATED: error: check-lowered-units: unit 0's term 5 (scan_combine) is not lowered as it was priced

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @lower_scan_block_unheld(%g: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %l0 = distributed.DeviceLocalAxis 16 : <16>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<16><16, 1>
  %rows = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<16>, 16, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%rows : !axis.factor_group<16>, %s1 : !axis.factor_group<2>) : tensor<16x2xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%rows : !axis.factor_group<16>, %s1 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<16x2xf32>):
    %t = distributed.Term "scan"(%arg0) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<16x2xf32>) -> tensor<16x2xf32>
    distributed.DistributedYield (%t : tensor<16x2xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%rows : !axis.factor_group<16>, %s1 : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<16x2xf32>
  return %y : tensor<16x2xf32>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @lower_scan_block_held(%g: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %rows = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%rows : !axis.factor_group<16>, %s2 : !axis.factor_group<2>) : tensor<16x2xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<16x2xf32>):
    %t = distributed.Term "scan"(%arg0) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<16x2xf32>) -> tensor<16x2xf32>
    distributed.DistributedYield (%t : tensor<16x2xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%rows : !axis.factor_group<16>, %s2 : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<16x2xf32>
  return %y : tensor<16x2xf32>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @lower_scan_block_moving_ends(%g: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %rows = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%rows : !axis.factor_group<16>, %s2 : !axis.factor_group<2>) : tensor<16x2xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<16x2xf32>):
    %t = distributed.Term "scan"(%arg0) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<16x2xf32>) -> tensor<16x2xf32>
    distributed.DistributedYield (%t : tensor<16x2xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%rows : !axis.factor_group<16>, %s2 : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<16x2xf32>
  return %y : tensor<16x2xf32>
}
