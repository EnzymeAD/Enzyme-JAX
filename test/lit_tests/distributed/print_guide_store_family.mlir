// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store %s 2>&1 >/dev/null | FileCheck --check-prefix=FAMILY %s

// A 16-point fft on a 2x2 mesh, both ends (2)(2)(2@0)(2@1): 4 positions, 2
// mask digits and no batch, so the released unit is the unit and its top
// degree is 2. The seed family fills the low half 0, 1 and the high half 3,
// 2: per degree, the low or the high fill at each end, in-end fill first.
// The fills' entries pair up and lie on the mask digits in in-end order, so
// a high in-end reads 2 3 and its out-end follows its partners.
// The mesh is uniform, so the median link and every draw are one setting.
// FAMILY: remark: guide store: shape 0 degree 2 positions 4 settings 1
// FAMILY-NEXT: family 1 in [0] out [0] settings 1
// FAMILY-NEXT: family 1 in [0] out [3] settings 1
// FAMILY-NEXT: family 1 in [3] out [0] settings 1
// FAMILY-NEXT: family 1 in [3] out [3] settings 1
// FAMILY-NEXT: family 2 in [0 1] out [0 1] settings 1
// FAMILY-NEXT: family 2 in [0 1] out [3 2] settings 1
// FAMILY-NEXT: family 2 in [2 3] out [1 0] settings 1
// FAMILY-NEXT: family 2 in [2 3] out [2 3] settings 1
// FAMILY-NOT: family {{[0-9]+}} in

// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="solve=true widen-rounds=2" %s 2>&1 >/dev/null | FileCheck --check-prefix=SOLVE %s

// Every family mask refined at its one setting, all through one pricing.
// Its stand-ins share the unit's op and differ in their ends, so the relayout
// memo can't be keyed by the op alone: the re-price inside every solve would
// catch a price read for another mask's ends. At degree 1 the stand-in cuts mesh
// digit 1 from the mask: every plan holds it replicated at every boundary,
// through materialization and the re-price.
// SOLVE: remark: guide store: shape 0 degree 2 positions 4 settings 1
// SOLVE-NEXT: family 1 in [0] out [0] settings 1
// SOLVE-NEXT: refine 1 in [0] out [0] setting 0: layouts {{[0-9]+}} rounds {{[0-9]+}} cost {{[0-9.]+}} -> {{[0-9.]+}}
// SOLVE-NEXT: family 1 in [0] out [3] settings 1
// SOLVE-NEXT: refine 1 in [0] out [3] setting 0: layouts
// SOLVE-NEXT: family 1 in [3] out [0] settings 1
// SOLVE-NEXT: refine 1 in [3] out [0] setting 0: layouts
// SOLVE-NEXT: family 1 in [3] out [3] settings 1
// SOLVE-NEXT: refine 1 in [3] out [3] setting 0: layouts
// SOLVE-NEXT: family 2 in [0 1] out [0 1] settings 1
// SOLVE-NEXT: refine 2 in [0 1] out [0 1] setting 0: layouts
// SOLVE-NEXT: family 2 in [0 1] out [3 2] settings 1
// SOLVE-NEXT: refine 2 in [0 1] out [3 2] setting 0: layouts
// SOLVE-NEXT: family 2 in [2 3] out [1 0] settings 1
// SOLVE-NEXT: refine 2 in [2 3] out [1 0] setting 0: layouts
// SOLVE-NEXT: family 2 in [2 3] out [2 3] settings 1
// SOLVE-NEXT: refine 2 in [2 3] out [2 3] setting 0: layouts

// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="solve=true widen-rounds=2" %s 2>&1 >/dev/null | awk '/refine/ { refines++; if ($NF + 0 > $(NF - 2) + 0) dearer++ } END { print "refines", refines, "dearer", dearer + 0 }' | FileCheck --check-prefix=NEVER-DEARER %s

// Widening never ends dearer than the seed's solve.
// NEVER-DEARER: refines 8 dearer 0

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
