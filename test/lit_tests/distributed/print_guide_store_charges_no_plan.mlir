// RUN: enzymexlamlir-opt --split-input-file --verify-each --mlir-print-op-on-diagnostic=false --distributed-print-guide-store="stage=charges" %s 2> %t >/dev/null
// RUN: FileCheck --check-prefix=NO_PLAN %s < %t
// RUN: FileCheck --check-prefix=WIDENED %s < %t
// RUN: enzymexlamlir-opt --split-input-file --verify-each --mlir-print-op-on-diagnostic=false --distributed-print-guide-store="stage=charges tile-doublings=0" %s 2>&1 >/dev/null | FileCheck --check-prefix=UNREADABLE %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --mlir-print-op-on-diagnostic=false --distributed-print-guide-store="stage=charges tables=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=NO_PLAN %s

// The charge store on a batched 8-point fft whose degree-2 seeds have no
// level-1 plan within their unreplicated tile, on the two-link 2x2x2 mesh
// (default store options). Every degree-2 seed holds nothing on one mask
// digit, and the `- -> -` stand-in has no plan within its tile. Base cases
// widen up to the search's default unit budget (one doubling), or
// `tile-doublings` when given.
// Under tables=check the witnesses' and base cases' run prices are also
// priced afresh and compared with the reused ones, and the readings agree.

// no_plan: the unit's batch holds mesh digit 0 and it holds a position on
// each of mesh digits 1 and 2. None of the 4 degree-2 seeds (stage=family's
// list) is a witness, so both cells take their base cases, with F = 1 and the
// kernel per tile byte the mean of the base cases solved within their tile.
// - Cells: bytes are per tile byte times the tile, 1.5 x 32 = 48 and
//   0.5 x 32 = 16.
// - Exposed on the median link (30 B/ns, 2000 ns per round, 5000 ns a
//   launch): 5000 x (3 + 1) + 3 x 2000 + 48 / 30 + 2000 + 16 / 30 = 28002.133.
// - Kernel: 0.0173229 x 32 = 0.554.
// - Totals: 12 solves are the 4 seeds, 1 each for the base cases of `0 -> 2`
//   and `2 -> 0`, and 2 each for `0 -> 0`, `2 -> 2` and `- -> -`, which have
//   no plan within their tile and one at a doubling: 5 base cases in all.
// NO_PLAN: remark: guide store: charges shape 0 degree 2 tile 32 witnesses 0 factor 1 kernel-per-tile-byte 0.0173229
// NO_PLAN-NEXT: base 0->2 tile 128 relayouts {{[0-9.]+}} launches 3 rounds 3 bytes-per-tile-byte 1.5
// NO_PLAN-NEXT: base 2->0 tile 128 relayouts {{[0-9.]+}} launches 1 rounds 1 bytes-per-tile-byte 0.5
// NO_PLAN-NEXT: cell 0 0->2 base launches 3 rounds 3 bytes 48 link class 1
// NO_PLAN-NEXT: cell 1 2->0 base launches 1 rounds 1 bytes 16 link class 2
// NO_PLAN-NEXT: estimate kernel 0.554 exposed 28002.133
// NO_PLAN: remark: guide store: charges totals readings 1 witnesses 5 base-cases 5 solves 12 reads 1 seeds-without-plan 4 unreadable 0

// widened: holding nothing on mesh digits 1 and 2, the unit's cells are
// `- -> -`, whose base case has a plan only at one doubling. That plan
// replicates its mask digit at both ends and moves nothing, so the cells
// charge nothing and the unit exposes 0; its kernel is the degree's, as above.
// WIDENED: remark: guide store: charges totals
// WIDENED: remark: guide store: charges shape 0 degree 2 tile 32 witnesses 0 factor 1 kernel-per-tile-byte 0.0173229
// WIDENED-NEXT: base -->- tile 128 doublings 1 relayouts 0.000 launches 0 rounds 0 bytes-per-tile-byte 0
// WIDENED-NEXT: cell 0 -->- base launches 0 rounds 0 bytes 0 link class 1
// WIDENED-NEXT: cell 1 -->- base launches 0 rounds 0 bytes 0 link class 2
// WIDENED-NEXT: estimate kernel 0.554 exposed 0.000

// unreadable: with no doubling allowed, `- -> -` has no base case, so the
// same unit has no estimate. The first unit's reading is unchanged, built
// from the 2 base cases within their tile (9 solves: 4 seeds and 5 cells).
// UNREADABLE: remark: guide store: charges totals readings 1 witnesses 2 base-cases 2 solves 9 reads 1 seeds-without-plan 4 unreadable 0
// UNREADABLE: remark: guide store: charges shape 0 degree 2 tile 32 witnesses 0 factor 1 kernel-per-tile-byte 0.0173229
// UNREADABLE-NEXT: unreadable
// UNREADABLE: remark: guide store: charges totals readings 1 witnesses 2 base-cases 2 solves 9 reads 0 seeds-without-plan 4 unreadable 1

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6]}
func.func @held(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f4 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1], [2, 3, 4]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 5], [2, 6, 4]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2, 3, 4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 5], [2, 6, 4]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
}

// -----

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6]}
func.func @replicated(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1], [2, 3, 4]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 5], [6, 7, 8]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2, 3, 4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 5], [6, 7, 8]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
}
