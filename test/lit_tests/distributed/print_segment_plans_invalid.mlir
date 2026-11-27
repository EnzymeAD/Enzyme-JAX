// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=plan=block,base,base,base,base|0,1;0,3" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OUTSIDE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=plan=block,base,base,base,base|0,0;3,5" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REPEATED
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=plan=block,base,base,base,base|0,1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SEGMENTS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=plan=block,base,base,base,base|0;3,5" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ENTRIES
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=plan=block,base,base,base,base|x,1;3,5" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MALFORMED
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=block,base,base,base,base impose-ties=0,1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=KEYS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=block,base,base,base,base impose-ties=0,2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RELAYOUT
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=block,base,base,base,base impose-ties=0,9" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RANGE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=block,base,base,base,base impose-ties=0,a" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TIES
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=base plan=base|-,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OPTIONS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=flat-plan=6:0,1 impose-ties=0,1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FLAT-TIES
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=tblock,tblock,base,base,base" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TIED-CHILDREN
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=plan=base|-,-,0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EXTENT
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=plan=base|0,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FROZEN
// RUN: not enzymexlamlir-opt --split-input-file --distributed-print-segment-plans %s -o /dev/null 2>&1 | FileCheck %s --check-prefixes=BATCH,UNITS,ORDERS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=mode=cost" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MODE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=atom-key=maybe" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ATOM-KEY
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=mode=price max-bytes=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MAX-BYTES
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=mode=price derivation=base" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRICE-PLAN
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=mode=price max-bytes=8 tile-doublings=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO-BUDGETS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=mode=price tile-doublings=-2147483648" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DOUBLINGS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=max-replicated=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DESCRIBE-BUDGET

// distributed-print-segment-plans rejects malformed or inconsistent options
// and units it can't represent yet, each with the reason. The errors are
// checked with FileCheck on stderr rather than -verify-diagnostics, as in
// print_general_plans_invalid.mlir: most depend on the run's options, which
// expected-error annotations can't tell apart. Each run reads every split; the
// checked error comes from the split it is about.
//
// Split 1 is the 64-point fft of print_segment_plans.mlir through two dfts of
// 8: segment 0 carries d0, d1, d4, d6, d7, d10, d12, d13 and d16, segment 1
// carries d2, d3, d5, d8, d9, d11, d14, d15 and d17, and the unit has two
// mask digits.

// OUTSIDE: error: layout 1 names plan digit 0, which no tensor of segment 1 carries
// REPEATED: error: layout 0 holds the star of plan digit 0 twice
// SEGMENTS: error: the segment plan has 1 layouts, but its derivation has 2 segments
// ENTRIES: error: layout 0 has 1 entries, but the unit has 2 mask digits
// MALFORMED: error: layout 0 has entry 'x': expected a plan digit or `-`
// KEYS: error: an imposed tie joins terms 0 and 1 of different keys: dft roles {{.*}} and twiddle roles
// RELAYOUT: error: an imposed tie names term 2, a relayout, which has no layout to share
// RANGE: error: an imposed tie names term 9, but the derivation has 4 terms
// TIES: error: malformed `impose-ties` '0,a': expected classes separated by `;`, each term indices separated by `,`
// OPTIONS: error: `derivation`, `plan` and `flat-plan` each give the derivation: give at most one
// FLAT-TIES: error: `impose-ties` doesn't go with `flat-plan`, whose conversion has no ties
// MODE: error: unknown `mode` 'cost': expected `describe` or `price`
// ATOM-KEY: error: unknown `atom-key` 'maybe': expected `on`, `off` or `check`
// MAX-BYTES: error: `max-bytes` is 0: give a byte count of at least 1
// PRICE-PLAN: error: `mode=price` prices a plan: give `plan` or `flat-plan`
// TWO-BUDGETS: error: `max-bytes` and `tile-doublings` each set the byte budget: give at most one
// DOUBLINGS: error: `tile-doublings` is -2147483648: give at most 62 doublings either way
// DESCRIBE-BUDGET: error: `max-bytes`, `max-replicated`, `tile-doublings` and `atom-key` go only with `mode=price`

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @negative_layouts_and_ties_three_runs(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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

// -----

// Split 2: a stencil of 4 steps. tblock ties its two blocks of 2 steps, so
// blocking one again but not the other is refused.
// TIED-CHILDREN: error: derivation step 0 (tblock(2 : i64)) ties its terms 0 and 1, but their derivations differ
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_tied_children_differ(%a: tensor<64x32xf32>, %k: tensor<3x3xf32>) -> tensor<64x32xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 4} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  return %0 : tensor<64x32xf32>
}

// -----

// Split 3: a sort of 12 on a mesh of axes 2, 2 and 3. A star's digit must
// have its mask digit's extent: d0 is of extent 2, mask digit 2 of 3.
// EXTENT: error: layout 0 holds plan digit 0 of extent 2 on mesh digit 2 of extent 3
!p0 = !distributed.physical_comm_axis<2, 6>
!p1 = !distributed.physical_comm_axis<2, 3>
!p2 = !distributed.physical_comm_axis<3, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
func.func @negative_star_extent_differs_from_mask_digit(%a: tensor<12xf32>) -> tensor<12xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=12}> : (tensor<12xf32>) -> tensor<12xf32>
  return %0 : tensor<12xf32>
}

// -----

// Split 4: a 16-point fft batched 2x2 whose mesh digit 0 holds batch
// dimension 0 at both ends, so it is frozen. Plan digit 0 is that batch digit:
// a layout may not name its star.
// FROZEN: error: layout 0 names plan digit 0, whose star has plan digit 0, the batch digit frozen on mesh digit 0

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
func.func @negative_star_holds_frozen_digit(%x: tensor<1x1x1xcomplex<f32>>) -> tensor<1x1x1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [6, 7, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x2x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [6, 7, 2, 3]] : unreduced_axes = []>]>} : (tensor<2x2x16xcomplex<f32>>) -> tensor<2x2x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<2x2x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1x1xcomplex<f32>>
}
}

// -----

// Split 5: the same unit, but the output holds batch dimension 1 on mesh
// digit 0: the batch digit can't stay where the contract holds it.
// BATCH: error: not yet implemented: a segment plan over a unit whose mesh digit 0 holds a batch digit on input 0 but not the same digit on output 0

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
func.func @negative_batch_digit_differs_on_output(%x: tensor<1x1x1xcomplex<f32>>) -> tensor<1x1x1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[1], [0], [6, 7, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x2x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [6, 7, 2, 3]] : unreduced_axes = []>]>} : (tensor<2x2x16xcomplex<f32>>) -> tensor<2x2x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<2x2x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1x1xcomplex<f32>>
}
}

// -----

// Split 6: two derivation units in one module.
// UNITS: error: expected at most one derivation unit, found 2

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
func.func @negative_two_derivation_units(%x: tensor<1x1x1xcomplex<f32>>) -> tensor<1x1x1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [6, 7, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x2x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [6, 7, 2, 3]] : unreduced_axes = []>]>} : (tensor<2x2x16xcomplex<f32>>) -> tensor<2x2x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<2x2x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  %z = distributed.DistributedKernel (%x : tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [6, 7, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg2: tensor<2x2x16xcomplex<f32>>):
    %g = stablehlo.fft %arg2, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [6, 7, 2, 3]] : unreduced_axes = []>]>} : (tensor<2x2x16xcomplex<f32>>) -> tensor<2x2x16xcomplex<f32>>
    distributed.DistributedYield (%g : tensor<2x2x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1x1xcomplex<f32>>
}
}

// -----

// Split 7: a sort of 6 whose contract holds its major 3 on a mesh axis of 3
// and keeps the minor 2 local, while its plan digits cut 6 as 2 then 3.
// ORDERS: error: not yet implemented: a segment plan whose input 0 dimension 0 cuts its contract digits and its plan digits in different orders
!p0 = !distributed.physical_comm_axis<3, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @negative_contract_and_plan_digits_in_different_orders(%x: tensor<1xf32>) -> tensor<1xf32> {
  %mesh:1 = distributed.GetPhysicalMeshAxes @mesh : !p0
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<3, 1><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<3, 1>, 3, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xf32>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<6xf32>):
    %t = distributed.Term "sort"(%arg) roles <([i])->([i]) {i=6}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<6xf32>) -> tensor<6xf32>
    distributed.DistributedYield (%t : tensor<6xf32>)
  } {distributed.derivation_unit}
  return %y : tensor<1xf32>
}
}
