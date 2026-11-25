// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="plan=3:4,5;6:1,0" %s 2>&1 >/dev/null | FileCheck --check-prefix=ENDS %s

// A 64-point fft whose input (2@0)(2)(2)(2)(2)(2@1) holds the first position
// the dft consumes, and whose output is local: no derivation reads this
// contract as its first term's input. A flat plan relays the input to its
// first layout before the derivation, and its last layout to the local output
// after it. An output that holds nothing prints as no position per mask digit.
// ENDS: remark: flat plan: runs 2 cost {{[0-9.]+}}
// ENDS-NEXT: mask digits [0 1] in [0 5] out [- -]
// ENDS-NEXT: enter [0 5] -> [4 5] cost {{[0-9.]+}}
// ENDS-NEXT: run 0 to 3 at [4 5] cost {{[0-9.]+}}
// ENDS-NEXT: change [4 5] -> [1 0] cost {{[0-9.]+}}
// ENDS-NEXT: run 1 to 6 at [1 0] cost {{[0-9.]+}}
// ENDS-NEXT: leave [1 0] -> [- -] cost {{[0-9.]+}}
// ENDS-NEXT: derivation block(array<i64: 8>)[base, base, base, base]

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
