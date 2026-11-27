// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=3:4,5;x" %s 2>&1 | FileCheck --check-prefix=MALFORMED %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=3:4;6:1,0" %s 2>&1 | FileCheck --check-prefix=LENGTH %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=3:4,9;6:1,0" %s 2>&1 | FileCheck --check-prefix=RANGE %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=3:4,4;6:1,0" %s 2>&1 | FileCheck --check-prefix=REPEATED %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=3:1,5;6:1,0" %s 2>&1 | FileCheck --check-prefix=OWN %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=3:4,5;3:1,0" %s 2>&1 | FileCheck --check-prefix=STILL %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=3:4,5;7:1,0" %s 2>&1 | FileCheck --check-prefix=PAST %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=3.1:4,5;6:1,0" %s 2>&1 | FileCheck --check-prefix=DIMENSIONS %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=3:4,5;5:1,0" %s 2>&1 | FileCheck --check-prefix=SHORT %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=3:4,5;6:1,0 layouts=4,5" %s 2>&1 | FileCheck --check-prefix=WITH-PLAN %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="layouts=" %s 2>&1 | FileCheck --check-prefix=EMPTY-LAYOUTS %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="layouts=4,5;x" %s 2>&1 | FileCheck --check-prefix=MALFORMED-LAYOUTS %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="layouts=4,5;1,1" %s 2>&1 | FileCheck --check-prefix=REPEATED-LAYOUT %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="layouts=4,5;1" %s 2>&1 | FileCheck --check-prefix=LAYOUT-LENGTH %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="layouts=4,5;1,6" %s 2>&1 | FileCheck --check-prefix=LAYOUT-RANGE %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="brute-force=true" %s 2>&1 | FileCheck --check-prefix=TOO-MANY-PLANS %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=6:-,- replicated=true" %s 2>&1 | FileCheck --check-prefix=WITH-PLAN %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=6:-,- max-bytes=512" %s 2>&1 | FileCheck --check-prefix=WITH-PLAN %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=6:-,- max-replicated=1" %s 2>&1 | FileCheck --check-prefix=WITH-PLAN %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="layouts=-,- replicated=true" %s 2>&1 | FileCheck --check-prefix=REPLICATED-WITH-LAYOUTS %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=6:--,0" %s 2>&1 | FileCheck --check-prefix=DOUBLE-DASH %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="layouts=-1,0" %s 2>&1 | FileCheck --check-prefix=NEGATIVE %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="max-bytes=-1" %s 2>&1 | FileCheck --check-prefix=NEGATIVE-BYTES %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="plan=6:-,- widen=1" %s 2>&1 | FileCheck --check-prefix=WITH-PLAN %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="layouts=4,5 brute-force=true widen=1" %s 2>&1 | FileCheck --check-prefix=WIDEN-WITH-BRUTE-FORCE %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="prune=sometimes" %s 2>&1 | FileCheck --check-prefix=UNKNOWN-PRUNE %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="relayout-key=sometimes" %s 2>&1 | FileCheck --check-prefix=UNKNOWN-RELAYOUT-KEY %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="tables=sometimes" %s 2>&1 | FileCheck --check-prefix=UNKNOWN-TABLES %s
// RUN: not enzymexlamlir-opt --distributed-print-flat-plans="term-key=sometimes" %s 2>&1 | FileCheck --check-prefix=UNKNOWN-TERM-KEY %s

// Plans and alphabets the pass refuses on a 64-point fft on a 2x2 mesh (6
// positions, 2 mask digits), one case per RUN line.

// A run that isn't <point>:<layout>.
// MALFORMED: error: malformed plan '3:4,5;x'
// A layout of one position for two mask digits.
// LENGTH: error: the flat plan's run 0 has a layout of length 1; the unit has 2 mask digits
// A position past the unit's six.
// RANGE: error: the flat plan's run 0 places mask digit 1 on position 9, past the unit's 6
// Two mask digits on one position.
// REPEATED: error: the flat plan's run 0 holds position 4 twice
// A run holding a position it consumes: run 0 consumes positions 0-2.
// OWN: error: the flat plan's run 0 holds position 1, which it consumes
// A run that consumes nothing.
// STILL: error: the flat plan's run 1 consumes nothing: it ends at 3
// A point past the dimension's positions.
// PAST: error: the flat plan's run 1 ends at 7, which doesn't grow from 3 within 6
// A point of two dimensions for a 1-D dft.
// DIMENSIONS: error: the flat plan's run 0 ends at a point of 2 dimensions; the unit's dft has 1
// A last run short of the full point.
// SHORT: error: the flat plan ends at 5, not at the full point 6
// An alphabet, or an option shaping or limiting one, beside a plan, which
// isn't solved.
// WITH-PLAN: error: `layouts`, `brute-force`, `replicated`, `max-bytes`, `max-replicated` and `widen` are for solving, so they don't go with `plan`
// An alphabet of no layouts.
// EMPTY-LAYOUTS: error: `layouts` is empty: give at least one layout
// A layout that isn't positions joined by `,`.
// MALFORMED-LAYOUTS: error: malformed layouts '4,5;x'
// Two mask digits on one position.
// REPEATED-LAYOUT: error: layout '1,1' of `layouts` holds position 1 twice
// A layout of one position for two mask digits.
// LAYOUT-LENGTH: error: layout [1] of `layouts` doesn't fit the unit: it has 2 mask digits and 6 positions
// A position past the unit's six.
// LAYOUT-RANGE: error: layout [1 6] of `layouts` doesn't fit the unit: it has 2 mask digits and 6 positions
// Brute force over the 30 injective layouts, far above 2000 plans.
// TOO-MANY-PLANS: error: brute force over more than 2000 flat plans: give a smaller `layouts`
// `replicated` beside a given alphabet, which it doesn't widen.
// REPLICATED-WITH-LAYOUTS: error: `replicated` widens the default alphabet, so it doesn't go with `layouts`
// A replicated entry is one `-`.
// DOUBLE-DASH: error: malformed plan '6:--,0'
// A position is unsigned.
// NEGATIVE: error: malformed layouts '-1,0'
// A byte budget below zero.
// NEGATIVE-BYTES: error: `max-bytes` is -1: give a byte count of at least 0
// Widening beside brute force, whose cap the widened alphabet would exceed.
// WIDEN-WITH-BRUTE-FORCE: error: `widen` grows the alphabet past what `brute-force` covers, so they don't go together
// A prune mode other than on, off and check.
// UNKNOWN-PRUNE: error: unknown `prune` 'sometimes': expected `on`, `off` or `check`
// A relayout-key mode other than on, off and check.
// UNKNOWN-RELAYOUT-KEY: error: unknown `relayout-key` 'sometimes': expected `on`, `off` or `check`
// A tables mode other than on, off and check.
// UNKNOWN-TABLES: error: unknown `tables` 'sometimes': expected `on`, `off` or `check`
// A term-key mode other than on, off and check.
// UNKNOWN-TERM-KEY: error: unknown `term-key` 'sometimes': expected `on`, `off` or `check`

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @e3(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f4 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 7, 8, 9, 4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 7, 8, 9, 4, 5]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
