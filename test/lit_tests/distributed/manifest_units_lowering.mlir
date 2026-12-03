// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-search-lowering-pipeline=unit-plans=fixed %s | FileCheck %s --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective

// The search's lowering pipeline manifests a derivation unit before refining
// slots, and lowers its term kernels and edges per device: a 4x8 fft, length
// [8], with its input local and its output held by both mesh digits (fixed
// plan: dft, twiddle, identity relayout, dft, twiddle, relayout, dft). Every
// term lowers through its kind's base case, and the one relayout that moves
// something becomes the slice of a replicated tile.
// CHECK-LABEL: func.func @fft2d_held_output
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [2] {{.*}} : (tensor<2x2x4x2xcomplex<f32>>)
// CHECK: stablehlo.cosine
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [2] {{.*}} : (tensor<2x2x4x2xcomplex<f32>>)
// CHECK: stablehlo.cosine
// CHECK: stablehlo.dynamic_slice %{{.*}} sizes = [1, 2, 1, 4]
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [2] {{.*}} : (tensor<4x2xcomplex<f32>>)
// CHECK: return

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_held_output(%g: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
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
  %f5 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %f6 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %in1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %out1 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<4>, %in1 : !axis.factor_group<8>) : tensor<4x8xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<4>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// A fully local 4x8 fft, length [4, 8]: the base string admits the contract, so
// the unit lowers as the operator itself, one fft with no twiddle or data
// movement.
// CHECK-LABEL: func.func @fft2d_local
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [4, 8] {{.*}} : (tensor<4x8xcomplex<f32>>)
// CHECK-NOT: stablehlo.cosine
// CHECK: return

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_local(%g: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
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
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) : tensor<4x8xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [4, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  %r = distributed.CastLocalToGlobal %y axes (%s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// A 64-point fft on the 16-device mesh (axes of extent 4) with its output held
// by both mesh axes. The plan is placed on prime mesh digits, so the term
// kernels carry sub-factor slots of each axis, and each relayout that moves
// something becomes slices at two-way digits, one dynamic_slice per run of
// them: the edge between the unit's boundary and the first term kernel is an
// identity.
// CHECK-LABEL: func.func @fft64_held_output_4x4
// The edge from the unit's boundary to the first term kernel moves nothing.
// CHECK-NOT: stablehlo.{{(dynamic_slice|slice|all_to_all|all_gather|collective_permute)}}
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [2]
// CHECK: stablehlo.dynamic_slice {{.*}}sizes = [2, 1, 1, 2, 1, 1]
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [2]
// CHECK: return

!p0 = !distributed.physical_comm_axis<4, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
distributed.PhysicalMesh @mesh16 device_target "cpu" axes [!p0, !p1]
func.func @fft64_held_output_4x4(%g: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh16 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 64 : <64>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<64><64, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<64>, 64, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p0, 4, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!p1, 4, 1>)
  %out = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>, %f2 : !axis.axis_factor<!p0, 4, 1>, %f3 : !axis.axis_factor<!p1, 4, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<64>) : tensor<64xcomplex<f32>> -> tensor<1xcomplex<f32>>
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<64>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2, 3]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  %r = distributed.CastLocalToGlobal %y axes (%out : !axis.factor_group<64>) : tensor<1xcomplex<f32>> -> tensor<64xcomplex<f32>>
  return %r : tensor<64xcomplex<f32>>
}

