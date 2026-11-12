// RUN: enzymexlamlir-opt --verify-each --distributed-print-charges="opinion=true" %s 2>&1 >/dev/null | FileCheck %s

// With `opinion=true` a derivation unit's body op is charged under the prime
// opinion its kernel's slots give its axes. An input axis of symbols [17][64]
// has the 2s of its last symbol at strides 1 to 32, which blame supports; the
// output axis, one symbol of 1088, reads [2^6][17].
// CHECK: remark: charges of dft roles {{.*}}{i=1088, j=1088}
// CHECK-NEXT: opinion axis 0: [17][2^6]
// CHECK-NEXT: opinion axis 1: [2^6][17]
// CHECK: supported:{{.*}}in/0:2@32 {{.*}}in/0:2@16 {{.*}}in/0:2@8 {{.*}}in/0:2@4 {{.*}}in/0:2@2 {{.*}}in/0:2@1{{ }}
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @symbols_17_64_in_1088_out(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %l0 = distributed.DeviceLocalAxis 17 : <17>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<17><17, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<17>, 17, 1>)
  %l1 = distributed.DeviceLocalAxis 64 : <64>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<64><64, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<64>, 64, 1>)
  %l2 = distributed.DeviceLocalAxis 1088 : <1088>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<1088><1088, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<1088>, 1088, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<17>, %s1 : !axis.factor_group<64>, %s2 : !axis.factor_group<1088>) {
  ^bb0(%arg: tensor<1088xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [1088] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2]] : unreduced_axes = []>]>} : (tensor<1088xcomplex<f32>>) -> tensor<1088xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<1088xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
