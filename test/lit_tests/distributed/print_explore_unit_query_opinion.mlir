// RUN: enzymexlamlir-opt --verify-each --distributed-print-explore="opinion=true frontier=true unit-query=true check-u=true" %s 2>&1 >/dev/null | FileCheck %s

// A unit whose input axis has the symbols [3][2][2], the last a mesh factor,
// is explored under the opinion [3][2^2], which is not its axis's canonical
// reading [2^2][3]. The key's held sub-digit, the unit query and the checked
// prices all address the opinion's sub-digits.
// CHECK: remark: explore key of dft roles {{.*}}{i=12, j=12}
// CHECK: mesh digit 0: extent 2 in 0:2@1 out none
// CHECK-NEXT: opinion axis 0: [3][2^2]
// CHECK-NEXT: opinion axis 1: [2^2][3]
// CHECK: check-u: checked
// CHECK: unit query
// CHECK: lookup: plan [[BEST:[0-9]+]] price [[PRICE:[0-9.e+-]+]]
// CHECK: frontier {{[1-4]}}
// CHECK: plan [[BEST]]:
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
