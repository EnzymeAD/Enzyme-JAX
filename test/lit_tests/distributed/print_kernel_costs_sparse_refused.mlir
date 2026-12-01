// Under unit-plans=sparse, a unit refuses a contract segment plans can't
// express: it can't plan there, as below its tile, so a plan search counts the
// plan infeasible rather than a bad candidate. Each split has two kernels of
// one unit.

// distributed-print-kernel-costs caches the refusal like any rejection, so the
// second kernel is a cache hit.
// RUN: not enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs="unit-plans=sparse" --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s

// distributed-manifest-units reports it as the unit's refusal, not as a plan
// that can't be derived, and doesn't name the budget, which isn't the cause.
// RUN: not enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --distributed-manifest-units="unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MANIFEST
// MANIFEST-NOT: can't be derived

// A 16-point fft unit on a 2x2x2 mesh whose output holds batch dimension 1 on
// mesh digit 0 where its input holds dimension 0 (as in
// print_segment_plans_invalid.mlir), which getDerivationUnit can't express.
// CHECK: error: kernel can't be priced: {{.*}}not yet implemented: a segment plan over a unit whose mesh digit 0 holds a batch digit on input 0 but not the same digit on output 0
// CHECK: error: kernel can't be priced: {{.*}}not yet implemented: a segment plan over a unit whose mesh digit 0 holds a batch digit on input 0 but not the same digit on output 0
// CHECK: 1 kernel-query-hits
// CHECK: 1 kernel-query-misses
// MANIFEST: error: distributed-manifest-units: {{.*}}not yet implemented: a segment plan over a unit whose mesh digit 0 holds a batch digit on input 0 but not the same digit on output 0{{$}}
// MANIFEST-NOT: can't be derived

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
func.func @refused_batch_digit_differs_on_output(%x: tensor<1x1x1xcomplex<f32>>) -> (tensor<1x1x1xcomplex<f32>>, tensor<1x1x1xcomplex<f32>>) {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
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
  %y = distributed.DistributedKernel (%x : tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[1], [0], [6, 7, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x2x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [6, 7, 2, 3]] : unreduced_axes = []>]>} : (tensor<2x2x16xcomplex<f32>>) -> tensor<2x2x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<2x2x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  %z = distributed.DistributedKernel (%x : tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[1], [0], [6, 7, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x2x16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [6, 7, 2, 3]] : unreduced_axes = []>]>} : (tensor<2x2x16xcomplex<f32>>) -> tensor<2x2x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<2x2x16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y, %z : tensor<1x1x1xcomplex<f32>>, tensor<1x1x1xcomplex<f32>>
}
}

// -----

// A 12-point fft unit on a 3x2 mesh that cuts the transformed dimension 3
// then 4, major first, in a different order from its plan digits (as in
// print_sparse_derivation_invalid.mlir), so no skeleton has its boundaries.
// CHECK: error: kernel can't be priced: {{.*}}not yet implemented: a segment plan whose input 0 dimension 0 cuts its contract digits and its plan digits in different orders
// CHECK: error: kernel can't be priced: {{.*}}not yet implemented: a segment plan whose input 0 dimension 0 cuts its contract digits and its plan digits in different orders
// CHECK: 1 kernel-query-hits
// CHECK: 1 kernel-query-misses
// MANIFEST: error: distributed-manifest-units: {{.*}}not yet implemented: a segment plan whose input 0 dimension 0 cuts its contract digits and its plan digits in different orders{{$}}
// MANIFEST-NOT: can't be derived

!p0 = !distributed.physical_comm_axis<3, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @refused_cut_order(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<3, 2><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<3, 2>, 3, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  %z = distributed.DistributedKernel (%y : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %z : tensor<1xcomplex<f32>>
}
}
