// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="flat-plan=3:4,5;6:1,0" %s > %t.ends.flat
// RUN: enzymexlamlir-opt --verify-each "--distributed-manifest-units=segment-plan=block,base,base,base,base|7,13;9,15" %s > %t.ends.segment
// RUN: diff %t.ends.flat %t.ends.segment
// RUN: FileCheck %s --check-prefix=ENDS --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Collective --implicit-check-not=distributed.DistributedKernel < %t.ends.segment
// RUN: enzymexlamlir-opt --verify-each "--distributed-manifest-units=segment-plan=block,base,base,base,base|7,13 impose-ties=0,3" %s > %t.tied.segment
// RUN: diff %t.ends.flat %t.tied.segment
// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="flat-plan=2:4,5;4:-,5;6:-,-" %s > %t.replicated.flat
// RUN: enzymexlamlir-opt --verify-each "--distributed-manifest-units=segment-plan=block:1,base,base,base,block,base,base,base,base|20,21;-,17;-,-" %s > %t.replicated.segment
// RUN: diff %t.replicated.flat %t.replicated.segment
// RUN: FileCheck %s --check-prefix=REPLICATED --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Collective --implicit-check-not=distributed.DistributedKernel < %t.replicated.segment

// A segment plan converted from a flat plan (the text
// distributed-print-segment-plans prints for `flat-plan=P`) lowers to the
// same IR as the flat plan P, on a 64-point fft whose input (2@0)(2)(2)(2)
// (2)(2@1) holds [0 5] and whose output is local. Each pair of RUN lines
// lowers one plan both ways and diffs the whole outputs, deliberately: the
// property is that the two lower exactly alike. The checks then say what the
// lowering is.

// Two runs at [4 5] and [1 0]: the enter edge into the first kernel, the
// change's relayout (term 2) between the runs, and the leave edge to the
// local output. The end edges carry term indices 4 and 5.
// ENDS-LABEL: func.func @fft64_held_input
// ENDS-SAME: (%[[X:[a-z0-9]+]]:
// ENDS: %[[ENTER:.*]] = distributed.Collective %[[X]]
// ENDS-NEXT: %[[ENTERED:.*]] = distributed.Await %[[ENTER]] {distributed.derivation_term = array<i64: 0, 4>}
// ENDS-NEXT: %[[K0:.*]] = distributed.DistributedKernel (%[[ENTERED]] :
// ENDS: %[[K1:.*]] = distributed.DistributedKernel (%[[K0]] :
// ENDS: %[[CHANGE:.*]] = distributed.Collective %[[K1]]
// ENDS-NEXT: %[[CHANGED:.*]] = distributed.Await %[[CHANGE]] {distributed.derivation_term = array<i64: 0, 2>}
// ENDS-NEXT: %[[K2:.*]] = distributed.DistributedKernel (%[[CHANGED]] :
// ENDS: %[[LEAVE:.*]] = distributed.Collective %[[K2]]
// ENDS-NEXT: %[[LEFT:.*]] = distributed.Await %[[LEAVE]] {distributed.derivation_term = array<i64: 0, 5>}
// ENDS-NEXT: return %[[LEFT]]

// A tie imposed on the two dfts (terms 0 and 3, as
// print_segment_plans_ties.mlir imposes it) makes one segment, whose stars
// pair d7 with d9 and d13 with d15. The plan holding the stars of d7 and d13
// then places every tensor as the two-run plan above does, and lowers to the
// same IR: impose-ties reads a plan's stars as the print pass printed them.

// Three runs whose later layouts replicate mask digits (`-`), ending
// all-replicated, which the local output already is: an enter edge, a change
// edge after each run's dft and twiddle (terms 2 and 5), and no leave edge.
// REPLICATED-LABEL: func.func @fft64_held_input
// REPLICATED: distributed.Collective
// REPLICATED-NEXT: distributed.Await {{.*}} {distributed.derivation_term = array<i64: 0, 7>}
// REPLICATED-COUNT-2: distributed.DistributedKernel
// REPLICATED: distributed.Collective
// REPLICATED-NEXT: distributed.Await {{.*}} {distributed.derivation_term = array<i64: 0, 2>}
// REPLICATED-COUNT-2: distributed.DistributedKernel
// REPLICATED: distributed.Collective
// REPLICATED-NEXT: distributed.Await {{.*}} {distributed.derivation_term = array<i64: 0, 5>}
// REPLICATED-NEXT: %[[LAST:.*]] = distributed.DistributedKernel
// REPLICATED: return %[[LAST]]

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @fft64_held_input(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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
