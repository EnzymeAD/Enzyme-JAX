// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --verify-each "--distributed-print-kernel-costs=dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COST
// RUN: ls %t.dir | count 1
// RUN: cat %t.dir/*.mlir | FileCheck %s --check-prefix=MODULE

// distributed-print-kernel-costs prices a kernel carrying
// distributed.kernel_chunk as one chunk along that device-local factor: lowered
// alone, through the Shardy carrier, on a copy of the mesh with a chunk axis
// holding the factor. The chunk's slots name the factor as a mesh digit.
//
// The kernel adds an iota along its one dimension of 8 to its argument. The
// dimension lists a mesh digit on the mesh's one axis (2 devices), then the
// chunked device-local factor of 2, then a local remainder of 2, so the global
// index of a device's element is 4 * device + 2 * chunk + position. The iota
// is held along its own dimension, so its base case builds that index from
// the decoded coordinates: on the chunk mesh the real axis has id stride 2 and
// the chunk axis id stride 1, and the kernel reads its coordinates from the
// partition id argument, id * 2 + chunk.
// COST: remark: kernel cost {{.*}} slots [d0:2][d1:2]{{$}}
// MODULE-LABEL: func.func @kernel(
// MODULE-SAME: %[[ARG:.*]]: tensor<2xf32>, %[[ID:.*]]: tensor<ui32>) -> tensor<2xf32>
// MODULE-DAG: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// MODULE-DAG: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// MODULE-DAG: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i64>
// MODULE: %[[DEVICE:.*]] = stablehlo.convert %[[ID]]
// MODULE-NEXT: %[[QUOTIENT0:.*]] = stablehlo.divide %[[DEVICE]], %[[TWO]]
// MODULE-NEXT: %[[HELD:.*]] = stablehlo.remainder %[[QUOTIENT0]], %[[TWO]]
// MODULE-NEXT: %[[QUOTIENT1:.*]] = stablehlo.divide %[[DEVICE]], %[[ONE]]
// MODULE-NEXT: %[[CHUNK:.*]] = stablehlo.remainder %[[QUOTIENT1]], %[[TWO]]
// MODULE-NEXT: stablehlo.multiply %[[HELD]], %[[FOUR]]
// MODULE: stablehlo.multiply %[[CHUNK]], %[[TWO]]
// MODULE: stablehlo.iota dim = 0 : tensor<2xi64>
// MODULE: stablehlo.add %[[ARG]], %{{.*}} : tensor<2xf32>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
func.func @main() {
  return
}
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
%r = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %c = stablehlo.iota dim = 0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  %s = stablehlo.add %arg, %c {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0}}
