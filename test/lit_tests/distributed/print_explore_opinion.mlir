// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="opinion=true" %s 2>&1 >/dev/null | FileCheck %s

// The prime opinion of a unit's operator axes, read from its kernel's slots and
// reported with `opinion=true`. A symbol is a factor of a slot; adjacent runs of
// one prime are written `p^k`.

// An axis whose symbols are [17][64] reads as [17][2^6], where the same axis as
// one symbol of 1088 reads [2^6][17]. The unit's input and output axes are
// different axes of its operator, each with its own reading.
// CHECK: remark: explore key of dft roles {{.*}}{i=1088, j=1088}
// CHECK: opinion axis 0: [17][2^6]
// CHECK-NEXT: opinion axis 1: [2^6][17]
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

// -----

// Axes cut at different symbol borders but into the same primes read the same:
// [4][8] and [32] are both [2^5], so units on them share a key.
// CHECK: remark: explore key of dft roles {{.*}}{i=32, j=32}
// CHECK: opinion axis 0: [2^5]
// CHECK-NEXT: opinion axis 1: [2^5]
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @symbols_4_8(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<8><8, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2, 3]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}

// -----

// CHECK: remark: explore key of dft roles {{.*}}{i=32, j=32}
// CHECK: opinion axis 0: [2^5]
// CHECK-NEXT: opinion axis 1: [2^5]
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @symbols_32(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %l0 = distributed.DeviceLocalAxis 32 : <32>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<32><32, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<32>, 32, 1>)
  %l1 = distributed.DeviceLocalAxis 32 : <32>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<32><32, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<32>, 32, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<32>, %s1 : !axis.factor_group<32>) {
  ^bb0(%arg: tensor<32xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [32] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>} : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<32xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}

// -----

// A mixed symbol of 12 puts its 2s at the top, [2^2][3]. Symbols [3][4] keep
// their own order instead, [3][2^2].
// CHECK: remark: explore key of dft roles {{.*}}{i=12, j=12}
// CHECK: opinion axis 0: [2^2][3]
// CHECK-NEXT: opinion axis 1: [3][2^2]
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @symbol_12_in_3_4_out(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %l0 = distributed.DeviceLocalAxis 12 : <12>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<12><12, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<12>, 12, 1>)
  %l1 = distributed.DeviceLocalAxis 3 : <3>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<3><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<12>, %s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}

// -----

// An op outside a derivation unit has no symbols, so it reads canonically: the
// prime factors of its extents, nondecreasing.
// CHECK: remark: explore key of dft roles {{.*}}{i=12, j=12}
// CHECK: opinion axis 0: [2^2][3]
// CHECK-NEXT: opinion axis 1: [2^2][3]
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @no_unit(%a: tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [12] {distributed.term_assignment = {mesh = @mesh2, digits = [array<i64: 0, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 3>], layout = [array<i64: 0, 0>]}],
    outputs = [{dims = [array<i64: 2, 2, 3>], layout = [array<i64: 0, 0>]}]}} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
  return %0 : tensor<12xcomplex<f32>>
}
