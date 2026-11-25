// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=degrees widen-rounds=2" %s 2> %t.first >/dev/null
// RUN: awk '/ degree [0-9]+ projected [0-9]+ members / { degree = $2; order[count++] = degree; projected[degree] = $4; members[degree] = $6; solves[degree] = $10 } / member [0-9]+ round [0-9]+: / { listed[degree]++; if ($4 + 0 == 0) round0[degree]++ } / readmitted [0-9]+ of / { readmitted[degree] = $2 } / ranked [0-9]+ member / { ranked[degree]++; reprice = $NF + 0 } / placement \[/ { if ($NF + 0 < reprice) cheaper[degree]++ } END { for (i = 0; i < count; i++) { d = order[i]; print "degree", d, "members", members[d], "listed", listed[d] + 0, "ranked", ranked[d] + 0, "projected", projected[d], "round0", round0[d] + 0, "grown", (members[d] + 0 >= projected[d] + 0), "readmitted", readmitted[d], "cheaper", cheaper[d] + 0, "solves", solves[d] } }' %t.first | FileCheck %s

// A 16-point fft on a 2x2 mesh, top degree 2, so its one lower degree, 1, is
// projected from the top pool and not refined. Its projected members are
// legal on the degree-1 stand-in, so each ranks and re-prices equal term by
// term (the pass fails otherwise). The awk summarizes each degree as in
// print_guide_store_degrees.mlir.
// CHECK: degree 2 members [[M2:[1-9][0-9]*]] listed [[M2]] ranked [[M2]] projected 0 round0 0 grown 1 readmitted 0 cheaper 0 solves {{[1-9][0-9]*}}
// CHECK-NEXT: degree 1 members [[M1:[1-9][0-9]*]] listed [[M1]] ranked [[M1]] projected [[M1]] round0 [[M1]] grown 1 readmitted 0 cheaper 0 solves 0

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
