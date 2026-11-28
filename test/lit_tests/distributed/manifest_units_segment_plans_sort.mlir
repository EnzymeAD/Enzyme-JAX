// RUN: enzymexlamlir-opt --verify-each "--distributed-manifest-units=segment-plan=b1,base,b2-break,base,base,base|-;0" %s | FileCheck %s --check-prefix=MOVES --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Collective --implicit-check-not=distributed.DistributedKernel
// RUN: enzymexlamlir-opt --verify-each "--distributed-manifest-units=segment-plan=b1,base,b2-break,base,base,base|0;0" %s | FileCheck %s --check-prefix=STAYS --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Collective --implicit-check-not=distributed.DistributedKernel
// RUN: enzymexlamlir-opt --verify-each "--distributed-search-lowering-pipeline=segment-plan=b1,base,b2-break,base,base,base|-;0" %s | FileCheck %s --check-prefix=PER-DEVICE --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: enzymexlamlir-opt --verify-each "--distributed-search-lowering-pipeline=segment-plan=b1,base,b2-break,base,base,base|0;0" %s | FileCheck %s --check-prefix=STAYS-PER-DEVICE --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: enzymexlamlir-opt --verify-each "--distributed-search-lowering-pipeline=segment-plan=b1,base,b2-break,base,base,base|-;0 check-lowered-units=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECKED --implicit-check-not=error
// RUN: enzymexlamlir-opt --verify-each "--distributed-search-lowering-pipeline=segment-plan=b1,base,b2-break,base,base,base|0;0 check-lowered-units=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECKED --implicit-check-not=error

// Segment plans of a sort derivation with a break, on a sort of 8 whose top
// digit (d0) the mesh's one axis holds at both ends. The derivation
// b1,base,b2-break,base,base,base is a chain: a sort and a swap (segment 0),
// a relayout (term 2), and a bitonic merge (segment 1). Each non-relayout term
// is one kernel, and the relayout is one edge where its two layouts differ.

// Segment 0 replicated, segment 1 holding d0 as the contract does: an enter
// edge gathers the input, the relayout's edge sits between the swap and the
// merge, and nothing leaves.
// MOVES-LABEL: func.func @sort_chain
// MOVES: distributed.Collective
// MOVES-NEXT: distributed.Await {{.*}} {distributed.derivation_term = array<i64: 0, 4>}
// MOVES-NEXT: distributed.DistributedKernel
// MOVES: distributed.Term "sort"
// MOVES: distributed.DistributedKernel
// MOVES: distributed.Term "srt_swap"
// MOVES: distributed.Collective
// MOVES-NEXT: distributed.Await {{.*}} {distributed.derivation_term = array<i64: 0, 2>}
// MOVES-NEXT: %[[MERGE:.*]] = distributed.DistributedKernel
// MOVES: distributed.Term "merge_bitonic"
// MOVES: distributed.CastLocalToGlobal %[[MERGE]]

// Both segments holding d0: the relayout moves nothing, so the three kernels
// follow one another with no edge.
// STAYS-LABEL: func.func @sort_chain
// STAYS-COUNT-3: distributed.DistributedKernel
// STAYS: return

// Per device: the swap's base case gathers its partner half over d0, between
// the two sorts, with no edge collective in the program.
// STAYS-PER-DEVICE-LABEL: func.func @sort_chain
// STAYS-PER-DEVICE: stablehlo.sort
// STAYS-PER-DEVICE: stablehlo.all_gather
// STAYS-PER-DEVICE: stablehlo.select
// STAYS-PER-DEVICE: stablehlo.sort
// STAYS-PER-DEVICE: return

// With check-lowered-units, the manifest prices the given plan with its pieces,
// and each of its term kernels is compared with it, the swap's gather too.
// CHECKED: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan

// Per device: the enter edge gathers, each sort term sorts, and the relayout
// slices d0 off again.
// PER-DEVICE-LABEL: func.func @sort_chain
// PER-DEVICE: stablehlo.all_gather
// PER-DEVICE: stablehlo.sort
// PER-DEVICE: stablehlo.dynamic_slice
// PER-DEVICE: stablehlo.sort
// PER-DEVICE: return

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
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
