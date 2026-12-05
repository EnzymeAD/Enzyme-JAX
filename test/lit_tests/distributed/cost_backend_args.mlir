// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-annotate-kernel-latency %s | FileCheck %s

// The in-house backend reads its rates from the mesh's cost_backend_args as
// it would from device_flops and device_mem_bandwidth: F = 1 FLOP/ns and
// M = 10 bytes/ns give annotate_kernel_latency.mlir's prices:
//   - dot_general 2x4 . 4x3: 48 flops, 104 bytes, so 48ns;
//   - add on 2x3: 6 flops, 72 bytes, so 7.2ns.
// The optimistic estimate's table is carried without being read.
// CHECK-LABEL: func.func @arguments_set_rates
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 4.800000e+01 : f64}
// CHECK: stablehlo.add {{.*}} {distributed.latency = 7.200000e+00 : f64}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {flops = 1.0e9, memory_bandwidth = 1.0e10}, cost_backend_optimistic = {flops = 5.0e9}}
func.func @arguments_set_rates(%x: tensor<2x4xf32>, %w: tensor<4x3xf32>) -> tensor<2x3xf32> {
  %r = distributed.DistributedKernel (%x : tensor<2x4xf32>, %w : tensor<4x3xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<2x3xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<2x4xf32>, %b: tensor<4x3xf32>):
    %d = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
    %s = stablehlo.add %d, %d : tensor<2x3xf32>
    distributed.DistributedYield (%s : tensor<2x3xf32>)
  }
  return %r : tensor<2x3xf32>
}

// -----

// An argument overrides the mesh attribute it stands for, and may be an
// integer: flops = 2e9 halves the dot to 24ns, while the add stays
// memory-bound at the mesh's M (7.2ns).
// CHECK-LABEL: func.func @arguments_override_mesh_rates
// CHECK: stablehlo.dot_general {{.*}} {distributed.latency = 2.400000e+01 : f64}
// CHECK: stablehlo.add {{.*}} {distributed.latency = 7.200000e+00 : f64}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10, cost_backend_args = {flops = 2000000000 : i64}}
func.func @arguments_override_mesh_rates(%x: tensor<2x4xf32>, %w: tensor<4x3xf32>) -> tensor<2x3xf32> {
  %r = distributed.DistributedKernel (%x : tensor<2x4xf32>, %w : tensor<4x3xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<2x3xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<2x4xf32>, %b: tensor<4x3xf32>):
    %d = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
    %s = stablehlo.add %d, %d : tensor<2x3xf32>
    distributed.DistributedYield (%s : tensor<2x3xf32>)
  }
  return %r : tensor<2x3xf32>
}

// -----

// An argument the in-house backend doesn't know is diagnosed.
// expected-error @below {{unknown in-house cost backend argument 'tflops' (known: flops, memory_bandwidth, model, launch, ceiling)}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {tflops = 1.0e9}}
func.func @negative_unknown_argument(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<4xf32>):
    %s = stablehlo.add %a, %a : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// A rate that isn't a number is diagnosed.
// expected-error @below {{in-house cost backend argument 'flops' must be a number above 0, got "fast"}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {flops = "fast"}}
func.func @negative_rate_of_wrong_type(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<4xf32>):
    %s = stablehlo.add %a, %a : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// A rate of 0 is diagnosed.
// expected-error @below {{in-house cost backend argument 'memory_bandwidth' must be a number above 0, got 0.000000e+00 : f64}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {memory_bandwidth = 0.0}}
func.func @negative_rate_not_positive(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<4xf32>):
    %s = stablehlo.add %a, %a : tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}
