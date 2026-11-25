// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=price widen-rounds=2" %s 2> %t >/dev/null
// RUN: awk '/ guide store: shape / { units++; for (i = 1; i <= NF; i++) { if ($i == "budget") budget = $(i + 1) } delete cost } $1 == "level" && $3 == "cost" { level = $2; cost[level] = $4 + 0; if (level > 0 && ((level - 1) in cost) && cost[level] > cost[level - 1] + 1e-6 * (cost[level - 1] > 1 ? cost[level - 1] : 1)) rising++; plans++; for (i = 1; i <= NF; i++) { if ($i == "replication") replication = $(i + 1); if ($i == "bytes") bytes = $(i + 1) } if (replication + 0 > most) most = replication + 0; if (budget != "none" && bytes + 0 > budget + 0) over++ } $1 == "level" && $3 == "no" { none++ } END { print "units", units, "plans", plans + 0, "none", none + 0, "rising", rising + 0, "most replicated", most + 0, "over budget", over + 0 }' %t | FileCheck %s

// A 16-point fft on a 2x2 mesh (degree 2) priced with no budget: every level
// prices a plan that re-prices equal term by term (the pass fails otherwise),
// and no level is dearer than the one below it.
// CHECK: units 1 plans 3 none 0 rising 0

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @b16(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
