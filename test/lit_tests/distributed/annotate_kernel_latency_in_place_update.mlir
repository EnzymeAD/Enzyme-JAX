// RUN: enzymexlamlir-opt --split-input-file --distributed-annotate-kernel-latency %s | FileCheck %s

// annotate-kernel-latency prices a lowered program's kernels as the search
// prices them, so a dynamic_update_slice of an argument whose buffer the block
// reads nowhere after it is in place (overwritableArguments,
// KernelCostQuery.h). F = M = 100 per ns: in place the update moves
// 2 * 128 = 256 bytes, as a copy 1160 (kernel_cost_query_in_place_update.mlir).

// The buffer is another kernel's result that nothing else reads: in place.
// CHECK-LABEL: func.func @update_kernel_result
// CHECK: stablehlo.dynamic_update_slice {{.*}}distributed.latency = 2.560000e+00
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

func.func @update_kernel_result(%a: tensor<8x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
  %n = distributed.DistributedKernel (%a : tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>):
    %x = stablehlo.negate %b : tensor<8x16xf32>
    distributed.DistributedYield (%x : tensor<8x16xf32>)
  }
  %w = distributed.DistributedKernel (%n : tensor<8x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %y = stablehlo.dynamic_update_slice %b, %v, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    distributed.DistributedYield (%y : tensor<8x16xf32>)
  }
  return %w : tensor<8x16xf32>
}

// -----

// The program returns the original buffer too, so the update copies it.
// CHECK-LABEL: func.func @negative_update_of_returned_buffer
// CHECK: stablehlo.dynamic_update_slice {{.*}}distributed.latency = 1.160000e+01
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

func.func @negative_update_of_returned_buffer(%a: tensor<8x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  %n = distributed.DistributedKernel (%a : tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>):
    %x = stablehlo.negate %b : tensor<8x16xf32>
    distributed.DistributedYield (%x : tensor<8x16xf32>)
  }
  %w = distributed.DistributedKernel (%n : tensor<8x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %y = stablehlo.dynamic_update_slice %b, %v, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    distributed.DistributedYield (%y : tensor<8x16xf32>)
  }
  return %w, %n : tensor<8x16xf32>, tensor<8x16xf32>
}
