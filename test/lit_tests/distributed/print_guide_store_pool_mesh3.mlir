// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=pool widen-rounds=2" %s 2> %t.first >/dev/null
// RUN: awk '/ round [0-9]+: members / { last = $NF } / member [0-9]+ round / { members++ } / readmitted / { readmitted = $2 } / ranked [0-9]+ member / { ranked++; if ($(NF - 2) + 0 < cost) unsorted++; cost = $(NF - 2) + 0; reprice = $NF + 0 } / placement \[/ { placements++; if ($NF + 0 < reprice) cheaper++ } END { print "members", members, "last round", last, "ranked", ranked, "readmitted", readmitted, "unsorted", unsorted + 0, "cheaper", cheaper + 0 }' %t.first | FileCheck %s
// RUN: enzymexlamlir-opt --distributed-print-guide-store="stage=pool widen-rounds=2" %s 2> %t.second >/dev/null
// RUN: diff %t.first %t.second

// A 16-point fft on a 2x2x2 mesh, top degree 3, where refinement can find
// plans the seed rounds don't. Properties of the pool rather than its plans:
// - the last round's count is the number of members printed;
// - every member is legal on the first family mask and re-prices equal term
//   by term (the pass fails otherwise), so each has a ranked line;
// - no member offered again at any of its six slot orders joins;
// - the ranking is cheapest first, and no placement of a member re-prices
//   below the one it is ranked at;
// - two runs build the same pool and rank it alike.
// CHECK: members [[MEMBERS:[1-9][0-9]*]] last round [[MEMBERS]] ranked [[MEMBERS]] readmitted 0 unsorted 0 cheaper 0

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
