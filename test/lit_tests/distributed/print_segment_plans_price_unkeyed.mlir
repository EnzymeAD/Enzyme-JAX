// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:5,block:1,base,base,base,base,base,base,base|-,-;-,7;-,11" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=KNOWN --implicit-check-not=error
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:5,block:1,base,base,base,base,base,base,base|-,-;-,7;-,11 atom-key=check" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=KNOWN --implicit-check-not=error
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:5,block:1,base,base,base,base,base,base,base|-,-;-,7;-,11" %s 2>%t.same-place >/dev/null
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block:5,block:1,base,base,base,base,base,base,base|-,-;-,7;-,4" %s 2>%t.other-place >/dev/null
// RUN: cat %t.same-place %t.other-place | FileCheck %s --check-prefix=PAYS

// Segment-plan prices of a 24-point fft unit on a 3x2 mesh, through a nested
// block derivation whose handoff term 5 relays dimension 0 (extent 12) from
// [d6(3) d7(2) d13(2)] to [d4(2) d11(2) d14(3)]: two factorings, so the atom
// ledger keeps the relayout under its exact key, not an atom key.

// Once the plan is priced the ledger knows its unkeyed relayout too, so the
// estimate is the price and pricing it again meets no atom for the first time.
// KNOWN: tensor 5 holds [- d7]
// KNOWN: tensor 6 holds [- d11]
// KNOWN: segment price: total [[TOTAL:[0-9.]+]]
// KNOWN: estimate before {{[0-9.]+}} after [[TOTAL]]
// KNOWN: again: total [[TOTAL]] first-time atoms 0

// Mask digit 1 holds place 0.1 on both sides of the handoff, d7 (stride 2) and
// d11 (stride 3): different digits, so the handoff's estimate pays for it, as
// it does when the output side holds d4 at place 0.0 instead. The rest of the
// two plans estimates alike (d4 and d11 are both extent-2 digits the last dft
// transforms), so their estimates before pricing agree.
// PAYS: estimate before [[BEFORE:[0-9.]+]] after
// PAYS: estimate before [[BEFORE]] after

!p0 = !distributed.physical_comm_axis<3, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
// A 24-point fft over an all-local contract cut to the derivation's primes.
func.func @price_unkeyed_relayout_nested_fft(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<3><3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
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
  %l7 = distributed.DeviceLocalAxis 3 : <3>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<3><3, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 5, 6, 7]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<3>) {
  ^bb0(%arg: tensor<24xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [24] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 5, 6, 7]] : unreduced_axes = []>]>} : (tensor<24xcomplex<f32>>) -> tensor<24xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<24xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
