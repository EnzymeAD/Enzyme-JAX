// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=1 own-links=true frontier-references=true" %s 2> %t.cap1 >/dev/null
// RUN: FileCheck %s < %t.cap1
// RUN: awk '/ guide store: frontier / { unit++ } $1 == "price" { for (i = 1; i <= NF; i++) if ($i == "cost") cost[unit] = $(i + 1); line[unit] = $0 } END { print "first and last", (cost[1] != cost[3] ? "differ" : "equal"), "again", (line[1] == line[2] ? "same" : "other") }' %t.cap1 | FileCheck --check-prefix=LINKS %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=0 own-links=true frontier-references=true order=forward" %s 2> %t.tile.forward >/dev/null
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=0 own-links=true frontier-references=true order=reverse" %s 2> %t.tile.reverse >/dev/null
// RUN: awk '/ guide store: frontier / { for (i = 1; i <= NF; i++) if ($i == "budget") budget = $(i + 1) } $1 == "price" { prices++; for (i = 1; i <= NF; i++) { if ($i == "replication" && $(i + 1) + 0 > 0) replicating++; if ($i == "bytes" && $(i + 1) + 0 > budget + 0) over++ } } END { print "prices", prices + 0, "replicating", replicating + 0, "over budget", over + 0 }' %t.tile.forward | FileCheck --check-prefix=TILE %s
// RUN: awk '/ guide store: frontier / { unit++ } $1 == "price" || $1 == "solve" || $1 == "level1" { print unit, $0 }' %t.tile.forward > %t.tile.forward.prices
// RUN: awk '/ guide store: frontier / { unit++ } $1 == "price" || $1 == "solve" || $1 == "level1" { print unit, $0 }' %t.tile.reverse > %t.tile.reverse.prices
// RUN: diff %t.tile.forward.prices %t.tile.reverse.prices
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=-1 own-links=true" %s 2>&1 >/dev/null | FileCheck --check-prefix=BELOW %s

// Three 16-point ffts of one frontier key on a 2x2 mesh whose two axes have
// different links, each holding a position on one mesh axis and replicated
// on the other at both ends: @held_on_first_axis on the mesh's first axis,
// @held_on_first_axis_again as the first, and @held_on_last_axis on the last
// axis. Each is priced from the key's frontier at the mesh's own links, and
// the pass fails unless the price equals its plan's term-by-term price on
// that unit and, with `frontier-references`, lies at or above a full solve
// over the frontier's alphabet there.

// The first unit builds the frontier; the later prices never solve. The
// second unit's binding is the first's, so its price is a memo hit.
// CHECK-LABEL: remark: guide store: frontier 0 built 1 budget {{[0-9]+}} cap 1 solves
// CHECK: price member {{[0-9]+}} cost
// CHECK-NEXT: solve
// CHECK-NEXT: level1
// CHECK-NEXT: totals solves [[SOLVES:[0-9]+]] prices 1 memo-hits 0 checks 1
// CHECK-LABEL: remark: guide store: frontier 0 built 0 budget {{[0-9]+}} cap 1 solves 0
// CHECK: totals solves [[SOLVES]] prices 2 memo-hits 1 checks 2
// CHECK-LABEL: remark: guide store: frontier 0 built 0 budget {{[0-9]+}} cap 1 solves 0
// CHECK: totals solves [[SOLVES]] prices 3 memo-hits 1 checks 3

// The first and last units sit on axes of different links, so their prices
// differ; the second prints the first's price line.
// LINKS: first and last differ again same

// Within the unreplicated tile no price replicates or exceeds the budget, and
// both orders print the same prices and references per unit. The orders
// solve the frontier on the first and the last unit, so a price doesn't
// depend on which unit solved it.
// TILE: prices 3 replicating 0 over budget 0

// Below the tile no unit has a frontier, and the price has no plan.
// BELOW-LABEL: remark: guide store: frontier none
// BELOW-NEXT: price no plan
// BELOW-NEXT: totals solves 0 prices 1 memo-hits 0 checks 0

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 3.0e-6]}
func.func @held_on_first_axis(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
func.func @held_on_first_axis_again(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
func.func @held_on_last_axis(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
