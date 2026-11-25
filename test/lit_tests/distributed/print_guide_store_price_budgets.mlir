// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=price rounds=1 samples=0 widen-rounds=1 tile-doublings=0" %s 2> %t >/dev/null
// RUN: FileCheck --check-prefix=TILEHEAD %s < %t
// RUN: awk '/ guide store: shape / { units++; for (i = 1; i <= NF; i++) { if ($i == "budget") budget = $(i + 1) } delete cost } $1 == "level" && $3 == "cost" { level = $2; cost[level] = $4 + 0; if (level > 0 && ((level - 1) in cost) && cost[level] > cost[level - 1] + 1e-6 * (cost[level - 1] > 1 ? cost[level - 1] : 1)) rising++; plans++; for (i = 1; i <= NF; i++) { if ($i == "replication") replication = $(i + 1); if ($i == "bytes") bytes = $(i + 1) } if (replication + 0 > most) most = replication + 0; if (budget != "none" && bytes + 0 > budget + 0) over++ } $1 == "level" && $3 == "no" { none++ } END { print "units", units, "plans", plans + 0, "none", none + 0, "rising", rising + 0, "most replicated", most + 0, "over budget", over + 0 }' %t | FileCheck --check-prefix=TILE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=price rounds=1 samples=0 widen-rounds=1 tile-doublings=1" %s 2> %t >/dev/null
// RUN: FileCheck --check-prefix=DOUBLEHEAD %s < %t
// RUN: awk '/ guide store: shape / { units++; for (i = 1; i <= NF; i++) { if ($i == "budget") budget = $(i + 1) } delete cost } $1 == "level" && $3 == "cost" { level = $2; cost[level] = $4 + 0; if (level > 0 && ((level - 1) in cost) && cost[level] > cost[level - 1] + 1e-6 * (cost[level - 1] > 1 ? cost[level - 1] : 1)) rising++; plans++; for (i = 1; i <= NF; i++) { if ($i == "replication") replication = $(i + 1); if ($i == "bytes") bytes = $(i + 1) } if (replication + 0 > most) most = replication + 0; if (budget != "none" && bytes + 0 > budget + 0) over++ } $1 == "level" && $3 == "no" { none++ } END { print "units", units, "plans", plans + 0, "none", none + 0, "rising", rising + 0, "most replicated", most + 0, "over budget", over + 0 }' %t | FileCheck --check-prefix=DOUBLE %s

// The 16-point fft on a 2x2x2 mesh of print_guide_store_price.mlir (degree
// 3), priced at levels 0, 1 and 2 within a budget of its unreplicated tile
// times 2^r. Every level prices a plan within the budget, re-priced equal
// term by term (the pass fails otherwise), and no level is dearer than the
// one below it. Every mesh digit has extent 2, so each mask digit replicated
// doubles the bytes held, and the cap is r.

// Within the tile, no mask digit is replicated.
// TILEHEAD: guide store: shape 0 degree 3 tile [[BYTES:[0-9]+]] budget [[BYTES]] cap 0
// TILE: units 1 plans 3 none 0 rising 0 most replicated 0 over budget 0

// Within twice the tile, at most one mask digit is replicated.
// DOUBLEHEAD: guide store: shape 0 degree 3 tile {{[0-9]+}} budget {{[0-9]+}} cap 1
// DOUBLE: units 1 plans 3 none 0 rising 0 most replicated {{[01]}} over budget 0

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
func.func @c16(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 1, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
