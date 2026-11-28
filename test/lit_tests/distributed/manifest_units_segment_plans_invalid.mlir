// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=segment-plan=block,base,base,base,base,base,base|-;-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SCAN
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=segment-plan=base|0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SCAN-ADMITS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=segment-plan=tblock,base,base|-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=STENCIL
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=segment-plan=b1,base,b2-break,base,base,base|-,-;-,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OTHER-KIND
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=segment-plan=block,base,base,base,base|7,13" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SEGMENTS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=segment-plan=block,base,base,base,base|0,13;9,15" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DFT-ADMITS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=segment-plan=block:x,base|-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MALFORMED
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=flat-plan=6:-,- segment-plan=base|-,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BOTH
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=segment-plan=base|-,- unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WITH-GUIDE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-search-lowering-pipeline=segment-plan=base|-,- unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WITH-GUIDE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=impose-ties=0,3" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TIES-ALONE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-manifest-units=segment-plan=base|-,- impose-ties=0,a" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TIES-MALFORMED

// Segment plans and options the manifest refuses, one case per RUN line.
//
// The checks read stderr with FileCheck. Each case needs its own pass options
// and a RUN line's options apply to every split, so -verify-diagnostics could
// not anchor each case's error at its own split (as
// print_segment_plans_invalid.mlir does). The comment above each function names
// the prefix of its case; what a plan does on the other splits isn't checked.
// The option errors come before any unit.
// WITH-GUIDE runs twice: on the pass, and through
// distributed-search-lowering-pipeline, which forwards segment-plan to it.

// SCAN: error: not yet implemented: lowering a segment plan whose derivation block(4 : i64)[base, base, base, base, base, base] isn't a chain of one-input, one-output terms: term 5 (scan_combine) has 2 inputs and 1 outputs
// SCAN-NEXT: distributed.Term "scan"
// SCAN-ADMITS: error: the scan term doesn't admit its assignment: (2@0 2 2 2)(2) -> (2@0 2 2 2)(2)
// SCAN-ADMITS-NEXT: distributed.Term "scan"
// STENCIL: error: not yet implemented: lowering a segment plan whose derivation tblock(2 : i64)[base, base] isn't a chain of one-input, one-output terms: term 0 (stencil) has 2 inputs and 1 outputs
// STENCIL-NEXT: distributed.Term "stencil"
// OTHER-KIND: error: derivation step 0 names rule `b1`, which dft
// OTHER-KIND-NEXT: stablehlo.fft
// SEGMENTS: error: the segment plan has 1 layouts, but its derivation has 2 segments
// SEGMENTS-NEXT: stablehlo.fft
// DFT-ADMITS: error: the dft term doesn't admit its assignment: (2@0 2 2)(2)(2)(2@1) -> (2 2 2)(2)(2)(2@1)
// DFT-ADMITS-NEXT: stablehlo.fft
// MALFORMED: error: distributed-manifest-units: malformed segment-plan 'block:x,base|-': the derivation step 'block:x' has a choice that isn't a number
// BOTH: error: distributed-manifest-units: flat-plan and segment-plan each give the units' plan: give at most one
// WITH-GUIDE: error: distributed-manifest-units: segment-plan replaces the units' plan source, so it doesn't go with unit-plans=guide
// TIES-ALONE: error: distributed-manifest-units: impose-ties goes only with segment-plan, whose skeleton it ties
// TIES-MALFORMED: error: distributed-manifest-units: malformed impose-ties '0,a': expected classes separated by `;`, each term indices separated by `,`

// For SCAN, the affine scan of 16 through block is no chain: its combine
// (term 5) reads the relayed totals and the block scan's output.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_scan_block_is_no_chain(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %l0 = distributed.DeviceLocalAxis 16 : <16>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<16><16, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<16>, 16, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<16>, %s1 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<16x2xf32>):
    %t = distributed.Term "scan"(%arg0) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<16x2xf32>) -> tensor<16x2xf32>
    distributed.DistributedYield (%t : tensor<16x2xf32>)
  } {distributed.derivation_unit}
  return %r : tensor<1x1xf32>
}

// -----

// For SCAN-ADMITS, the scan's base step holding its scanned dimension, which
// the scan's base case refuses.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_scan_base_holds_scanned_digit(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %l0 = distributed.DeviceLocalAxis 16 : <16>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<16><16, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<16>, 16, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<16>, %s1 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<16x2xf32>):
    %t = distributed.Term "scan"(%arg0) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<16x2xf32>) -> tensor<16x2xf32>
    distributed.DistributedYield (%t : tensor<16x2xf32>)
  } {distributed.derivation_unit}
  return %r : tensor<1x1xf32>
}

// -----

// For STENCIL, the stencil reads its data and its kernel, so even its blocks
// are two-input terms.
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @negative_stencil_blocks_are_no_chain(%a: tensor<1x1xf32>, %k: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %l0 = distributed.DeviceLocalAxis 8 : <8>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<8><8, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<3><3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l3 = distributed.DeviceLocalAxis 3 : <3>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<3><3, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %r = distributed.DistributedKernel (%a : tensor<1x1xf32>, %k : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<3>) {
  ^bb0(%arg0: tensor<8x8xf32>, %arg1: tensor<3x3xf32>):
    %t = distributed.Term "stencil"(%arg0, %arg1) roles <([i, j], [k, l])->([i, j]) {i=8, j=8, k=3, l=3}> params {radius = 1, steps = 4} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<8x8xf32>, tensor<3x3xf32>) -> tensor<8x8xf32>
    distributed.DistributedYield (%t : tensor<8x8xf32>)
  } {distributed.derivation_unit}
  return %r : tensor<1x1xf32>
}

// -----

// For OTHER-KIND, a plan of a sort derivation on a 64-point fft's unit.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @negative_fft_plan_of_sort_derivation(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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

// -----

// For SEGMENTS, a plan of one layout for an fft derivation of two segments.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @negative_fft_plan_missing_layout(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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

// -----

// For DFT-ADMITS, a plan whose first segment holds d0, the position its dft
// consumes, which the dft's base case refuses.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @negative_fft_dft_holds_consumed_digit(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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
