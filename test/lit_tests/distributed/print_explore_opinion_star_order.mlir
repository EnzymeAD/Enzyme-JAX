// RUN: enzymexlamlir-opt --verify-each --distributed-print-explore="opinion=true proposals=true" %s 2>&1 >/dev/null | FileCheck %s

// The pieces of one star agree in prime order. The input axis reads [3][2^2]
// and the output axis [2^2][3], so the application's slots, which pair pieces of
// the input and output by their star, pair each 3 with the 3 and each 2 with
// a 2, whichever way the rule cuts the axis.
// CHECK: opinion axis 0: [3][2^2]
// CHECK-NEXT: opinion axis 1: [2^2][3]
// CHECK: slots of block(array<i64: 3>)
// CHECK-NEXT: slot 0: in 0:3@4 out 1:3@1
// CHECK-NEXT: slot 1: in 0:2@2 out 1:2@6
// CHECK-NEXT: slot 2: in 0:2@1 out 1:2@3
// CHECK: slots of block(array<i64: 6>)
// CHECK-NEXT: slot 0: in 0:3@4 out none
// CHECK-NEXT: slot 1: in 0:2@2 out none
// CHECK-NEXT: slot 2: in 0:2@1 out 1:2@6
// CHECK-NEXT: slot 3: in none out 1:2@3
// CHECK-NEXT: slot 4: in none out 1:3@1
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @fft12(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !p0
  %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 3 : <3>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<3><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 12 : <12>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<12><12, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<12>, 12, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 2, 0]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<12>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2, 0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
