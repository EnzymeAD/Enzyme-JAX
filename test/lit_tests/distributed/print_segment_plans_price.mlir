// RUN: enzymexlamlir-opt "--distributed-print-flat-plans=plan=1:1,2;3:0,3;6:1,2" "--distributed-print-segment-plans=mode=price flat-plan=1:1,2;3:0,3;6:1,2" %s 2>&1 >/dev/null | FileCheck %s --check-prefixes=STILL,KNOWN
// RUN: enzymexlamlir-opt "--distributed-print-flat-plans=plan=1:1,2;3:0,3;6:1,2" "--distributed-print-segment-plans=mode=price flat-plan=1:1,2;3:0,3;6:1,2 atom-key=check" %s 2>&1 >/dev/null | FileCheck %s --check-prefixes=STILL,KNOWN
// RUN: enzymexlamlir-opt "--distributed-print-flat-plans=plan=1:2,3;3:0,4;6:-,2" "--distributed-print-segment-plans=mode=price flat-plan=1:2,3;3:0,4;6:-,2" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=MOVING
// RUN: enzymexlamlir-opt "--distributed-print-flat-plans=plan=1:2,3;3:0,4;6:-,2" "--distributed-print-segment-plans=mode=price flat-plan=1:2,3;3:0,4;6:-,2 atom-key=check" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=MOVING
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:3,base,base,base,block,base,base,base,base|1,10;4,7;12,3 max-bytes=64" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=BYTES
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:3,base,base,base,block,base,base,base,base|1,10;4,7;12,3 max-bytes=64 atom-key=check" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=BYTES
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:3,base,base,base,block,base,base,base,base|1,10;4,-;12,3 max-replicated=0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=REPLICATED
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:3,base,base,base,block,base,base,base,base|1,10;4,-;12,3 max-replicated=0 atom-key=check" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=REPLICATED
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:3,base,base,base,block,base,base,base,base|0,10;4,7;12,3" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LOCALIZE
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:3,base,base,base,block,base,base,base,base|0,10;4,7;12,3 atom-key=check" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LOCALIZE
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:3,base,base,base,block,base,base,base,base|1,10;4,7;12,3 tile-doublings=0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TILE
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:3,base,base,base,block,base,base,base,base|1,10;4,-;12,3 tile-doublings=0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TILE-REPLICATED

// Segment-plan prices of the 64-point fft unit of print_segment_plans.mlir on
// a 2x2 mesh, through its three-run block derivation. Each case runs with the
// ledger's canonical keys and again under atom-key=check, which prices every
// ledger hit by its positional key too and fails on a difference.

// A flat plan and its segment plan price alike, term by term through the
// same assignments, when the ends move nothing: the flat print's total is the
// segment print's.
// STILL: remark: flat plan: runs 3 cost [[TOTAL:[0-9.]+]]
// STILL: segment price: total [[TOTAL]] terms [[TOTAL]] ends 0.000

// Once a plan is priced, the ledger knows every atom, so the estimate is the
// price, min-sum tables read at the plan's labels agree with it, and pricing
// it again meets no atom for the first time. Min-sum over the plan's layout
// and its one-digit clearings is the minimum by enumeration (else an error).
// KNOWN: estimate before {{[0-9.]+}} after [[TOTAL]]
// KNOWN-NEXT: estimate violations
// KNOWN-NEXT: tables at the plan [[TOTAL]]
// KNOWN-NEXT: min-sum [[MINIMUM:[0-9.]+]] enumeration [[MINIMUM]]
// KNOWN-NEXT: again: total [[TOTAL]] first-time atoms 0

// A flat plan whose first layout differs from the contract's input and whose
// last replicates a mask digit the output holds prices alike too, ends
// included: each end costs what the flat print's enter and leave cost.
// MOVING: remark: flat plan: runs 3 cost [[TOTAL:[0-9.]+]]
// MOVING: enter [1 2] -> [2 3] cost [[ENTER:[0-9.]+]]
// MOVING: leave [- 2] -> [1 2] cost [[LEAVE:[0-9.]+]]
// MOVING: segment price: total [[TOTAL]]
// MOVING-NEXT: end input 0 cost [[ENTER]]
// MOVING: end output 0 cost [[LEAVE]]

// Every tensor node of this plan holds 128 bytes per device (its peak, as the
// flat print reports for the same plan), so 64 bytes refuses it.
// BYTES: segment price: refused: segment 0 holds 128 bytes of a tensor per device, over the budget's 64

// Leaving the second mask digit unheld in segment 1 is over a budget that
// replicates nothing.
// REPLICATED: segment price: refused: segment 1 leaves 1 mask digits unheld on a tensor, over the budget's 0

// d0 is the digit the first run's dft transforms (position 0), which its
// base case reads locally: holding it is refused, whatever the budget.
// LOCALIZE: segment price: refused: segment 0: term 0 (dft) doesn't admit

// The unit's unreplicated tile is its 64 complex<f32> (512 bytes) over both
// mask digits, 128 bytes: the plan, which holds both everywhere, fits that
// budget, and one that leaves a mask digit unheld in segment 1 doesn't.
// TILE: budget: max bytes 128
// TILE-NEXT: segment price: total
// TILE-REPLICATED: budget: max bytes 128
// TILE-REPLICATED-NEXT: segment price: refused: segment 1 holds 256 bytes

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @dft_prices_as_flat_plan_three_runs(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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
