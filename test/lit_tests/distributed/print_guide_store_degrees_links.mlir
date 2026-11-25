// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=degrees samples=2 links=true rounds=1 widen-rounds=0" %s 2> %t.first >/dev/null
// RUN: awk '/ degree [0-9]+ projected [0-9]+ members / { degree = $2; header[degree] = $8 } / setting [0-9]+: bandwidth / { listed[degree]++; if ($2 == "0:") { bandwidth = $6; latency = $11; bandwidth3 = $7; latency3 = $12 } else { if ($6 != bandwidth || $11 != latency) differs[degree]++; if ($7 != bandwidth3 || $12 != latency3) differs3++ } } END { print "top differs", (differs[3] > 0), "degree 2 listed", (listed[2] >= 2), (listed[2] == header[2]), "differs", differs[2] + 0, "extent 1 differs", differs3 + 0 }' %t.first | FileCheck %s
// RUN: enzymexlamlir-opt --distributed-print-guide-store="stage=degrees samples=2 links=true rounds=1 widen-rounds=0" %s 2> %t.second >/dev/null
// RUN: diff %t.first %t.second

// A 16-point fft on a 2x2x2 mesh whose three axes of extent 2 have different
// links, plus an axis 3 of extent 1 with its own link. The degree-2
// stand-ins keep the mask digits on axes 0 and 1, so axis 2 carries nothing
// there: every setting a degree-2 refinement runs at has the median link on
// axis 2, as setting 0 (the median link everywhere) has. At the top axis 2
// is not idle, so the draws keep their own links on axis 2, and with this
// shape's draws at least one differs from the median there. Axis 3 has no
// digits, so it is idle at every degree and every setting has the median
// link there. The awk counts, per degree, the settings whose axis 2 differs
// from setting 0's, and over all degrees those whose axis 3 does, and checks
// that degree 2 lists at least two settings, as many as its header counts.
// CHECK: top differs 1 degree 2 listed 1 1 differs 0 extent 1 differs 0

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
!p3 = !distributed.physical_comm_axis<1, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2, !p3] {axis_bandwidths = [1.0e10, 2.0e10, 4.0e10, 1.0e8], axis_latencies = [1.0e-6, 2.0e-6, 4.0e-6, 8.0e-6]}
func.func @c16(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:4 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2, !p3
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
