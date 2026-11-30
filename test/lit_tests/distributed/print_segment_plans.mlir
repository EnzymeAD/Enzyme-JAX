// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=derivation=block:3,base,base,base,block,base,base,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DESCRIBE
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=flat-plan=1:1,2;3:0,3;6:1,2" %s 2>&1 >/dev/null | FileCheck %s --check-prefixes=FLAT,HOLDINGS
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=flat-plan=1:2,3;3:0,4;6:-,2" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=MOVING
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=plan=block:3,base,base,base,block,base,base,base,base|1,10;4,7;12,3" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=HOLDINGS

// The 64-point fft unit of print_flat_plans_three_runs.mlir on a 2x2 mesh,
// through the three-run block derivation that flat plan nests: three
// segments, one per run, each with its dft, joined by the two relayouts, which
// are the only handoffs. The unit's two ends are on the first and last, and
// list the contract digits each mask digit holds there.
// DESCRIBE: remark: segment graph: derivation block(array<i64: 2>)[base, base, base, block(array<i64: 4>)[base, base, base, base]]
// DESCRIBE-NEXT: mask digits [0 1] frozen []
// DESCRIBE-NEXT: segment 0: terms [0 1] tensors [0 1 2]
// DESCRIBE-NEXT: segment 1: terms [3 4] tensors [3 4 5]
// DESCRIBE-NEXT: segment 2: terms [6] tensors [6 7]
// DESCRIBE-NEXT: handoff term 2: segment 0 -> segment 1
// DESCRIBE-NEXT: handoff term 5: segment 1 -> segment 2
// DESCRIBE-NEXT: end input 0 = tensor 0: segment 0 contract [0.1 0.2]
// DESCRIBE-NEXT: end output 0 = tensor 7: segment 2 contract [0.4 0.3]
// DESCRIBE-NOT: {{^ *tie }}
// Lineage follows each digit through the dfts too, whose transformed dimension
// keeps its digits in place (alignedDimensions), so each class spans all three
// runs rather than stopping at a dft.
// DESCRIBE: lineage [d0 d4 d5]
// DESCRIBE-NEXT: lineage [d1 d3 d6 d8]
// DESCRIBE-NEXT: lineage [d2 d7 d9 d17]
// DESCRIBE-NEXT: lineage [d10 d12 d13 d15]
// DESCRIBE-NEXT: lineage [d11 d14 d16 d21]
// DESCRIBE-NEXT: lineage [d18 d19 d20 d22]

// The flat plan 1:1,2;3:0,3;6:1,2 as a segment plan, and its text form fed
// back as `plan`: both print the same text and the holdings
// print-general-plans prices for that flat plan
// (print_general_plans_dft_three_runs.mlir). Each run's tensors hold its
// layout's positions, so a run's dft and twiddle share one holding. Every
// tensor node's holding and both ends agree with the flat plan's, and its ends
// move nothing.
// FLAT: remark: segment graph:
// HOLDINGS: segment plan: block:3,base,base,base,block,base,base,base,base|1,10;4,7;12,3
// HOLDINGS: tensor 0 holds [d1 d10]
// HOLDINGS-NEXT: tensor 1 holds [d1 d10]
// HOLDINGS-NEXT: tensor 2 holds [d1 d10]
// HOLDINGS-NEXT: tensor 3 holds [d4 d7]
// HOLDINGS-NEXT: tensor 4 holds [d4 d7]
// HOLDINGS-NEXT: tensor 5 holds [d4 d7]
// HOLDINGS-NEXT: tensor 6 holds [d12 d3]
// HOLDINGS-NEXT: tensor 7 holds [d12 d3]
// FLAT-NEXT: end input 0: contract [[IN:.*]] tensor [[IN]]{{$}}
// FLAT-NEXT: end output 0: contract [[OUT:.*]] tensor [[OUT]]{{$}}
// FLAT: segment plan agrees with flat plan

// `plan` alone gives the derivation (the HOLDINGS run above): the default of
// `derivation` doesn't count against it.

// A flat plan whose first layout differs from the contract's input and whose
// last replicates a mask digit the output holds agrees too, ends included.
// MOVING: end input 0: contract (2 2@0 2@1 2 2 2) tensor (2 2 2@0 2@1 2 2)
// MOVING-NEXT: end output 0: contract (2 2 2 2@1 2@0 2) tensor (2 2 2 2@1 2 2)
// MOVING: segment plan agrees with flat plan

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @segments_and_flat_plan_agreement_three_runs(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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
