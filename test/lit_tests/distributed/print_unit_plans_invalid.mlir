// RUN: enzymexlamlir-opt --split-input-file --verify-each --verify-diagnostics --distributed-print-unit-plans %s -o /dev/null
// RUN: not enzymexlamlir-opt --verify-each --split-input-file --distributed-print-kernel-costs=unit-plans=fixed %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CACHED

// A 64-point fft whose most major input digit is held. Every block step
// transforms an input's major digits first, so no derivation keeps that digit
// shardable and no frontier string dominates the contract. Priced twice, the
// unit is rejected once and then found rejected in the cache (CACHED).
// CACHED-COUNT-2: error: kernel can't be priced: {{.*}}no derivation of dft admits this contract
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft64_held_major_input_digit(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 16 : <16>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<16><16, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<16>, 16, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 32 : <32>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<32><32, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<32>, 32, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[3, 4]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<16>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<32>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    // expected-error@+1 {{no derivation of dft admits this contract: 0:[c0=2], 1:[L=16], 2:[L=2], 3:[L=2], 4:[L=32]}}
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 4]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  %z = distributed.DistributedKernel (%y : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[3, 4]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<16>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<32>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    // expected-error@+1 {{no derivation of dft admits this contract: 0:[c0=2], 1:[L=16], 2:[L=2], 3:[L=2], 4:[L=32]}}
    %g = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 4]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%g : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %z : tensor<1xcomplex<f32>>
}

// -----

// A batch dimension of 4 that the contract's input cuts as 2*2 and its output
// as 4: the shared batch axis refines to the finer cut, and the output's single
// digit lines up with no refined axis, so the contract is rejected.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft_batch_cut_differently(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %la = distributed.DeviceLocalAxis 2 : <2>
  %fa = axis.factor %la : !distributed.device_local_axis<2><2, 1>
  %sa = axis.product (%fa : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %lb = distributed.DeviceLocalAxis 2 : <2>
  %fb = axis.factor %lb : !distributed.device_local_axis<2><2, 1>
  %sb = axis.product (%fb : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %lc = distributed.DeviceLocalAxis 4 : <4>
  %fc = axis.factor %lc : !distributed.device_local_axis<4><4, 1>
  %sc = axis.product (%fc : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %ld = distributed.DeviceLocalAxis 4 : <4>
  %fd = axis.factor %ld : !distributed.device_local_axis<4><4, 1>
  %sd = axis.product (%fd : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %le = distributed.DeviceLocalAxis 4 : <4>
  %fe = axis.factor %le : !distributed.device_local_axis<4><4, 1>
  %se = axis.product (%fe : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[3], [4]] : unreduced_axes = []>]>
    axes (%sa : !axis.factor_group<2>, %sb : !axis.factor_group<2>, %sc : !axis.factor_group<4>, %sd : !axis.factor_group<4>, %se : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x4xcomplex<f32>>):
    // expected-error@+1 {{the unit's contract digits don't line up with its operator's refined axes}}
    %f = stablehlo.fft %arg, type = FFT, length = [4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [4]] : unreduced_axes = []>]>} : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x4xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// A scan of 6 that reads 3*2 with the 2 held and writes 3*2 unheld holds one
// axis by different mesh digits, which a fixed plan can't read on its key.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @scan_held_and_unheld_cuts_differ(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 3 : <3>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<3><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 3 : <3>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<3><3, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[3, 4], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<3>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<6x2xf32>):
    // expected-error@+1 {{the unit's contract holds one operator axis by different mesh digits}}
    %t = distributed.Term "scan"(%arg) roles <([i, j])->([i, j]) {i=6, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 4], [2]] : unreduced_axes = []>]>} : (tensor<6x2xf32>) -> tensor<6x2xf32>
    distributed.DistributedYield (%t : tensor<6x2xf32>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xf32>
}
}
