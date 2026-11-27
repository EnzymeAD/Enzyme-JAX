// distributed-print-kernel-costs under unit-plans=sparse fails loudly on a
// unit the sparse deriver doesn't implement, and doesn't cache the failure as
// a rejection of the unit: a case the deriver can't handle says nothing
// about the unit, so a second kernel of the same unit is derived again. The
// two kernels are 12-point fft units on a 3x2 mesh that cut the transformed
// dimension 3 then 4, major first, in a different order from their plan
// digits, which segment plans don't implement (as in
// print_sparse_derivation_invalid.mlir).
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs="unit-plans=sparse" --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s
// CHECK: error: kernel can't be priced: {{.*}}not yet implemented: every skeleton of the unit is refused
// CHECK: error: kernel can't be priced: {{.*}}not yet implemented: every skeleton of the unit is refused
// CHECK: 0 kernel-query-hits
// CHECK: 2 kernel-query-misses

!p0 = !distributed.physical_comm_axis<3, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @unimplemented_cut_order(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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
