// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=degrees widen-rounds=2" %s 2> %t.first >/dev/null
// RUN: awk '/ degree [0-9]+ projected [0-9]+ members / { degree = $2; order[count++] = degree; projected[degree] = $4; members[degree] = $6; solves[degree] = $10 } / member [0-9]+ round [0-9]+: / { listed[degree]++; if ($4 + 0 == 0) round0[degree]++ } / readmitted [0-9]+ of / { readmitted[degree] = $2 } / ranked [0-9]+ member / { ranked[degree]++; reprice = $NF + 0 } / placement \[/ { if ($NF + 0 < reprice) cheaper[degree]++ } END { for (i = 0; i < count; i++) { d = order[i]; print "degree", d, "members", members[d], "listed", listed[d] + 0, "ranked", ranked[d] + 0, "projected", projected[d], "round0", round0[d] + 0, "grown", (members[d] + 0 >= projected[d] + 0), "readmitted", readmitted[d], "cheaper", cheaper[d] + 0, "solves", solves[d] } }' %t.first | FileCheck %s
// RUN: awk '/ degree [0-9]+ projected [0-9]+ members / { degree = $2; if (top == "") top = degree } / member [0-9]+ round [0-9]+: / { if (degree == 1) have[$NF] = 1; if (degree != top) next; runs = split($NF, run, ";"); for (slot = 1; slot <= top; slot++) { count = 0; for (r = 1; r <= runs; r++) { split(run[r], part, ":"); split(part[2], entry, ","); if (count > 0 && kept[count] == entry[slot]) end[count] = part[1]; else { count++; end[count] = part[1]; kept[count] = entry[slot] } } plan = ""; for (r = 1; r <= count; r++) plan = plan (r > 1 ? ";" : "") end[r] ":" kept[r]; want[plan] = 1 } } END { for (plan in want) if (!(plan in have)) missing++; for (plan in have) if (!(plan in want)) extra++; print "projections missing", missing + 0, "extra", extra + 0 }' %t.first | FileCheck --check-prefix=PROJECTED %s
// RUN: enzymexlamlir-opt --distributed-print-guide-store="stage=degrees widen-rounds=2" %s 2> %t.second >/dev/null
// RUN: diff %t.first %t.second

// A 16-point fft on a 2x2x2 mesh, top degree 3, so degree 2 is projected
// from the top pool and refined, and degree 1 is projected only. The awk
// prints one line per degree: its header's members, the member lines, the
// ranked lines, its header's projected count, the members of round 0,
// whether members >= projected, the readmitted count, the placements below
// their ranked one and its header's solves. Properties rather than plans:
// - every member is legal on the degree's first family mask and re-prices
//   equal term by term (the pass fails otherwise), so each has a ranked line;
// - no member offered again at any slot order joins;
// - the members of round 0 are the projected ones, and the refinement round
//   removes none;
// - no placement of a member re-prices below the one it is ranked at;
// - two runs build the same pools and rank them alike.
// CHECK: degree 3 members [[M3:[1-9][0-9]*]] listed [[M3]] ranked [[M3]] projected 0 round0 0 grown 1 readmitted 0 cheaper 0 solves {{[1-9][0-9]*}}
// CHECK-NEXT: degree 2 members [[M2:[1-9][0-9]*]] listed [[M2]] ranked [[M2]] projected [[P2:[1-9][0-9]*]] round0 [[P2]] grown 1 readmitted 0 cheaper 0 solves {{[1-9][0-9]*}}
// CHECK-NEXT: degree 1 members [[M1:[1-9][0-9]*]] listed [[M1]] ranked [[M1]] projected [[P1:[1-9][0-9]*]] round0 [[P1]] grown 1 readmitted 0 cheaper 0 solves 0

// Degree 1 is projected only, so its members are exactly the top members'
// projections onto one slot each, consecutive runs at one layout merged (none
// is canonicalized away, as one slot has one order).
// PROJECTED: projections missing 0 extra 0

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
