// RUN: not enzymexlamlir-opt --distributed-manifest-units="flat-plan=6" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MALFORMED
// RUN: not enzymexlamlir-opt --distributed-manifest-units="flat-plan=6:-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LENGTH
// RUN: not enzymexlamlir-opt --distributed-manifest-units="flat-plan=3:1,5;6:1,0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OWN
// RUN: not enzymexlamlir-opt --distributed-manifest-units="flat-plan=6:-,- unit-plans=explored" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WITH-SOURCE
// RUN: not enzymexlamlir-opt --distributed-manifest-units="flat-plan=6:-,- unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WITH-GUIDE
// RUN: not enzymexlamlir-opt --distributed-manifest-units="unit-plans=guide finish-level=3" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEVEL
// RUN: not enzymexlamlir-opt --distributed-manifest-units="unit-plans=guide unit-budget-doublings=63" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DOUBLINGS
// RUN: not enzymexlamlir-opt --distributed-manifest-units="unit-plans=guide unit-budget-doublings=-1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REFUSED
// RUN: not enzymexlamlir-opt --distributed-search-lowering-pipeline="unit-plans=guide finish-level=3" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PIPELINE-LEVEL
// RUN: not enzymexlamlir-opt --distributed-search-lowering-pipeline="unit-plans=guide unit-budget-doublings=-1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PIPELINE-REFUSED

// Given flat plans and guide options the pass refuses on a 64-point fft on a
// 2x2 mesh (6 positions, 2 mask digits), one case per RUN line. A plan that
// doesn't fit the unit is an error at the unit's body op.

// A run with no layout.
// MALFORMED: error: distributed-manifest-units: malformed flat-plan '6'
// A layout of one position for two mask digits.
// LENGTH: error: the flat plan's run 0 has a layout of length 1; the unit has 2 mask digits
// LENGTH-NEXT: stablehlo.fft
// A run holding a position it consumes: run 0 consumes positions 0-2.
// OWN: error: the flat plan's run 0 holds position 1, which it consumes
// OWN-NEXT: stablehlo.fft
// A given plan beside a plan source other than the fixed one.
// WITH-SOURCE: error: distributed-manifest-units: flat-plan replaces the units' plan source, so it doesn't go with unit-plans=explored
// WITH-GUIDE: error: distributed-manifest-units: flat-plan replaces the units' plan source, so it doesn't go with unit-plans=guide

// The guide source's solve options out of range, and a byte budget below the
// unit's tile, which refuses every layout: an error at the unit naming the
// budget.
// LEVEL: error: distributed-manifest-units: finish-level 3 is neither 1 nor 2
// DOUBLINGS: error: distributed-manifest-units: unit-budget-doublings 63 is outside -62 to 62
// REFUSED: error: distributed-manifest-units: the unit's budget of {{[0-9]+}} bytes per device is below its unreplicated tile (unit-budget-doublings=-1)
// REFUSED-NEXT: distributed.DistributedKernel

// The lowering pipeline forwards its guide options to
// distributed-manifest-units.
// PIPELINE-LEVEL: error: distributed-manifest-units: finish-level 3 is neither 1 nor 2
// PIPELINE-REFUSED: error: distributed-manifest-units: the unit's budget of {{[0-9]+}} bytes per device is below its unreplicated tile (unit-budget-doublings=-1)

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @e1(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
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
  %f5 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 2 : <2>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 2 : <2>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l10 = distributed.DeviceLocalAxis 2 : <2>
  %f10 = axis.factor %l10 : !distributed.device_local_axis<2><2, 1>
  %s10 = axis.product (%f10 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l11 = distributed.DeviceLocalAxis 2 : <2>
  %f11 = axis.factor %l11 : !distributed.device_local_axis<2><2, 1>
  %s11 = axis.product (%f11 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 7, 8, 9, 10, 11]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>, %s10 : !axis.factor_group<2>, %s11 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 7, 8, 9, 10, 11]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
