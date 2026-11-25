// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=pool widen-rounds=2" %s 2>&1 >/dev/null | FileCheck --check-prefix=POOL %s

// A 16-point fft on a 2x2 mesh with one link setting, 4 positions and top
// degree 2: four family masks of degree 2, each refined once per round over
// two rounds, so 8 solves. Each member is printed over its two slots, and
// ranked on the first family mask, in [0 1] out [0 1].
// POOL: remark: guide store: shape 0 degree 2 positions 4 settings 1 solves 8
// POOL-NEXT: round 1: members {{[1-9][0-9]*}}
// POOL-NEXT: round 2: members {{[1-9][0-9]*}}
// POOL-NEXT: member 0 round 1: {{[0-9.]+}}:
// Each member offered again at both slot orders joins no more: the pool
// keeps one member per plan up to a slot permutation.
// POOL: readmitted 0 of {{[1-9][0-9]*}}
// POOL-NEXT: ranked 0 member {{[0-9]+}} slots [{{0 1|1 0}}] cost {{[0-9.]+}} reprice {{[0-9.]+}}

// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=pool widen-rounds=2" %s 2>&1 >/dev/null | awk 'function swapped(plan, runs, n, i, parts, entries, out) { n = split(plan, runs, ";"); out = ""; for (i = 1; i <= n; i++) { split(runs[i], parts, ":"); split(parts[2], entries, ","); out = out (i > 1 ? ";" : "") parts[1] ":" entries[2] "," entries[1] } return out } / round [0-9]+: members / { last = $NF } / member [0-9]+ round / { members++; plan = $NF; other = swapped(plan); key = plan < other ? plan : other; if (seen[key]++) duplicates++ } / ranked [0-9]+ member / { ranked++; if ($(NF - 2) + 0 < cost) unsorted++; cost = $(NF - 2) + 0; reprice = $NF + 0 } / placement \[/ { placements++; if ($NF + 0 < reprice) cheaper++ } END { print "members", members, "last round", last, "ranked", ranked, "placements", placements, "duplicates", duplicates + 0, "unsorted", unsorted + 0, "cheaper", cheaper + 0 }' | FileCheck --check-prefix=PROPERTIES %s

// Properties of the pool rather than its plans:
// - the last round's count is the number of members printed;
// - every member placed on the first family mask re-prices equal term by
//   term (the pass fails otherwise), so each has a ranked line, followed by
//   both its placements;
// - no two members are equal up to swapping their two slots;
// - the ranking is cheapest first, and no placement of a member re-prices
//   below the one it is ranked at.
// PROPERTIES: members [[MEMBERS:[1-9][0-9]*]] last round [[MEMBERS]] ranked [[MEMBERS]] placements {{[0-9]+}} duplicates 0 unsorted 0 cheaper 0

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
