// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --verify-each "--distributed-print-kernel-costs=dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COST
// RUN: ls %t.dir | count 1
// RUN: cat %t.dir/*.mlir | FileCheck %s --check-prefix=MODULE

// A kernel chunk whose last factor gives only its major part: one slot of
// device-local factors 2 and 4, chunked at 4 from the 2. The 2 is taken
// whole and the major 2 of the 4; the minor 2 stays device-local, the slot's
// next factor after both chunk-axis factors. The kernel adds an iota, so the
// global index shows each digit's stride: 16 * device + 8 * major chunk +
// 4 * minor chunk + the local 2 and 2.
// COST: remark: kernel cost {{.*}} slots [d0:2][d1:2 d2:2 L2]{{$}}
// MODULE-LABEL: func.func @kernel(
// MODULE-SAME: %{{.*}}: tensor<4xf32>, %[[ID:.*]]: tensor<ui32>) -> tensor<4xf32>
// MODULE-DAG: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// MODULE-DAG: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// MODULE-DAG: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i64>
// MODULE-DAG: %[[EIGHT:.*]] = stablehlo.constant dense<8> : tensor<i64>
// MODULE-DAG: %[[SIXTEEN:.*]] = stablehlo.constant dense<16> : tensor<i64>
// MODULE: %[[DEVICE:.*]] = stablehlo.convert %[[ID]]
// MODULE-NEXT: %[[QUOTIENT0:.*]] = stablehlo.divide %[[DEVICE]], %[[FOUR]]
// MODULE-NEXT: %[[HELD:.*]] = stablehlo.remainder %[[QUOTIENT0]], %[[TWO]]
// MODULE-NEXT: %[[QUOTIENT1:.*]] = stablehlo.divide %[[DEVICE]], %[[TWO]]
// MODULE-NEXT: %[[MAJOR:.*]] = stablehlo.remainder %[[QUOTIENT1]], %[[TWO]]
// MODULE-NEXT: %[[QUOTIENT2:.*]] = stablehlo.divide %[[DEVICE]], %[[ONE]]
// MODULE-NEXT: %[[MINOR:.*]] = stablehlo.remainder %[[QUOTIENT2]], %[[TWO]]
// MODULE-NEXT: stablehlo.multiply %[[HELD]], %[[SIXTEEN]]
// MODULE: stablehlo.multiply %[[MAJOR]], %[[EIGHT]]
// MODULE: stablehlo.multiply %[[MINOR]], %[[FOUR]]
// MODULE: stablehlo.iota dim = 0 : tensor<4xi64>
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
func.func @main() {
  return
}
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
%f2 = axis.factor %p0 : !p0 <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!p0, 2, 1>)
%axis_8 = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
%l8_major = axis.factor %axis_8 : !distributed.device_local_axis<8> <2, 4>
%l8_minor = axis.factor %axis_8 : !distributed.device_local_axis<8> <4, 1>
%slot_8 = axis.product (%l8_major : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 4>, %l8_minor : !axis.axis_factor<!distributed.device_local_axis<8>, 4, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
%r = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_8 : !axis.factor_group<8>) {
^bb0(%arg: tensor<32xf32>):
  %c = stablehlo.iota dim = 0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<32xf32>
  %s = stablehlo.add %arg, %c {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<32xf32>
  distributed.DistributedYield (%s : tensor<32xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0, extents = array<i64: 4>}}
