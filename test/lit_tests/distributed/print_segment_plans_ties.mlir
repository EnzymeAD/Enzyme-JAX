// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=tblock,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TBLOCK
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=tblock,tblock,base,base,tblock,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=NESTED
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=block,base,base,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=UNTIED
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=block,base,base,base,base impose-ties=0,3" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=IMPOSED
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=plan=block,base,base,base,base|0,1 impose-ties=0,3" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=IMPOSED-PLAN
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=derivation=tblock,tblock,base,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=UNTIED-MATERIALIZES

// The stencil of print_general_plans_stencil.mlir and the 64-point fft of
// print_segment_plans.mlir, one per split. Each run's derivation is for one
// split and refused on the other, hence `not`.

// tblock declares its blocks one tie class: the two stencils of 2 steps
// share one derivation (and are one segment already).
// TBLOCK: remark: segment graph: derivation tblock(2 : i64)[base, base]
// TBLOCK: tie [0 1]

// Each block of 2 steps blocked again: tblock's tie at the top ties the two
// halves leaf by leaf, each inner tblock ties its own two leaves, and the
// classes sharing a term merge into one.
// NESTED: remark: segment graph: derivation tblock(2 : i64)[tblock(1 : i64)[base, base], tblock(1 : i64)[base, base]]
// NESTED: tie [0 1 2 3]
// NESTED-NOT: {{^ *tie }}

// Ties only narrow the search: a general plan materializes a derivation that
// blocks one tied half again and not the other. A segment plan refuses it
// (print_segment_plans_invalid.mlir).
// UNTIED-MATERIALIZES: remark: general plan: derivation tblock(2 : i64)[tblock(1 : i64)[base, base], base]

// The 64-point fft as two dfts of 8 (terms 0 and 3, of equal keys) across one
// relayout (term 2): two segments, and no tie from the block rule.
// UNTIED: segment 0: terms [0 1] tensors [0 1 2]
// UNTIED-NEXT: segment 1: terms [3] tensors [3 4]
// UNTIED-NOT: {{^ *tie }}

// A tie imposed on the two dfts merges their segments into one, so the
// relayout hands off from that segment to itself. The dfts' digits pair star
// by star on tensors 0 and 4 (term 0's input and output against term 3's,
// role digits by place, batch digits by their order): d0 with d5, d4 with d2,
// and batch d1 with batch d3.
// IMPOSED: segment 0: terms [0 1 3] tensors [0 1 2 3 4]
// IMPOSED-NEXT: star [d0 - - d5 -]
// IMPOSED-NEXT: star [d1 d1 d1 d3 d3]
// IMPOSED-NEXT: star [- d4 d4 - d2]
// IMPOSED-NOT: segment 1
// IMPOSED: handoff term 2: segment 0 -> segment 0
// IMPOSED: tie [0 3]

// One layout then holds the paired digits on both sides of the relayout:
// the star of d0 and the star of d1 put d0 and d1 on term 0's input, d5 and d3
// on term 3's.
// IMPOSED-PLAN: segment plan: block,base,base,base,base|0,1
// IMPOSED-PLAN: tensor 0 holds [d0 d1]
// IMPOSED-PLAN: tensor 3 holds [d5 d3]

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @tblock_ties_its_blocks(%a: tensor<64x32xf32>, %k: tensor<3x3xf32>) -> tensor<64x32xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 4} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  return %0 : tensor<64x32xf32>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @imposed_tie_across_relayout(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 7, 8, 2, 1, 9]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 7, 8, 2, 1, 9]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
