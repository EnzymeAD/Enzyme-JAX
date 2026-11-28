// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --verify-each "--distributed-print-kernel-costs=dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COST
// RUN: cat %t.dir/kernel-*.mlir | FileCheck %s --check-prefix=LOCAL
// RUN: cat %t.dir/term-kernel-*.mlir | FileCheck %s --check-prefix=CUT

// distributed-print-kernel-costs prices a term kernel carrying
// distributed.kernel_chunk as one chunk along that device-local factor, on a
// copy of the mesh with a chunk axis holding it, by the path that prices the
// kernel whole: a local term through the Shardy carrier, one kernel module
// (LOCAL), and a term that communicates through its cut at its collectives
// (CUT), each collective priced at the chunk's payload on the real mesh.
//
// Both kernels' slots are a mesh digit on the mesh's one axis (2 devices),
// holding dimension 0, and a device-local factor of 2, the chunk digit,
// listed major in dimension 1 before a local remainder. On the chunk mesh the
// real axis has id stride 2 and the chunk axis id stride 1.

// A twiddle of 2 x 8: the global index along dimension 1 is 4 * chunk +
// position, so the chunk coordinate reaches the twiddle's exponent at stride
// 4.
// COST: remark: kernel cost {{.*}} slots [d0:2][d1:2]{{$}}
// LOCAL-LABEL: func.func @kernel(
// LOCAL-SAME: %[[ARG:.*]]: tensor<1x4xcomplex<f32>>, %[[ID:.*]]: tensor<ui32>) -> tensor<1x4xcomplex<f32>>
// LOCAL-DAG: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// LOCAL-DAG: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// LOCAL-DAG: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i64>
// LOCAL: %[[DEVICE:.*]] = stablehlo.convert %[[ID]]
// LOCAL-NEXT: %[[QUOTIENT0:.*]] = stablehlo.divide %[[DEVICE]], %[[TWO]]
// LOCAL-NEXT: %[[HELD:.*]] = stablehlo.remainder %[[QUOTIENT0]], %[[TWO]]
// LOCAL-NEXT: %[[QUOTIENT1:.*]] = stablehlo.divide %[[DEVICE]], %[[ONE]]
// LOCAL-NEXT: %[[CHUNK:.*]] = stablehlo.remainder %[[QUOTIENT1]], %[[TWO]]
// LOCAL: stablehlo.multiply %[[CHUNK]], %[[FOUR]]
// LOCAL: stablehlo.cosine %{{.*}} : tensor<1x4xf32>
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @main() {
  return
}
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
%f0 = axis.factor %p0 : !p0 <2, 1>
%held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
%l1 = distributed.DeviceLocalAxis 2 : <2>
%f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
%local = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<(1.0, 0.0)> : tensor<1x4xcomplex<f32>>
%r = distributed.DistributedKernel (%x : tensor<1x4xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
  -> (tensor<1x4xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
  axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<2>) {
^bb0(%arg0: tensor<2x8xcomplex<f32>>):
  %t = distributed.Term "twiddle"(%arg0) roles <([i, j])->([i, j]) {i=2, j=8}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
  distributed.DistributedYield (%t : tensor<2x8xcomplex<f32>>)
} {distributed.kernel_chunk = {slot = 1, factor = 0}}

// A held srt_swap of 2 x 4 along dimension 0: its all-gather names the chunk
// axis as a digit that stays put, and the run after it reads the gathered
// chunk beside the device's parity, which is a run of its own.
// COST: remark: kernel cost {{.*}} slots [d0:2][d1:2]{{$}}
// CUT: func.func @kernel(%{{.*}}: tensor<1x2x2xf32>, %{{.*}}: tensor<1x2xi1>) -> tensor<1x2xf32>
// CUT: stablehlo.minimum %{{.*}}, %{{.*}} : tensor<1x2xf32>
%y = stablehlo.constant dense<1.0> : tensor<1x2xf32>
%s = distributed.DistributedKernel (%y : tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
  -> (tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
  axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<2>) {
^bb0(%arg0: tensor<2x4xf32>):
  %t = distributed.Term "srt_swap"(%arg0) roles <([i, j])->([i, j]) {i=2, j=4}> params {descending = true} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<2x4xf32>) -> tensor<2x4xf32>
  distributed.DistributedYield (%t : tensor<2x4xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0}}
