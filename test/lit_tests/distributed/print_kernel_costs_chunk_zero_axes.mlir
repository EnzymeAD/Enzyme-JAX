// RUN: enzymexlamlir-opt --verify-each --distributed-print-kernel-costs %s -o /dev/null 2>&1 | FileCheck %s

// A kernel on a mesh with no axes, chunked along its one device-local factor:
// the chunk mesh's only axis is the chunk axis, whose link values the copy
// supplies though nothing reads them.
// CHECK: remark: kernel cost {{.*}} slots [d0:2]{{$}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [] {axis_bandwidths = [], axis_latencies = [], device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
func.func @main() {
  return
}
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<4xf32>
%r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 0, factor = 0}}
