// RUN: enzymexlamlir-opt --verify-diagnostics --distributed-print-compute-cost %s -o /dev/null

// distributed-print-compute-cost prices stablehlo.sort by its compares: each
// row along the sorted dimension, of extent n, takes n log2(n), so a sort of a
// tensor of E elements costs E * log2(n) flops. Bytes are operand plus result
// bytes, and the comparator body is not costed. F = M = 100 per ns (see
// compute_cost_roofline.mlir), so time = max(flops/100, bytes/100).
//
//   sort 1024 f32: flops = 1024 * 10 = 10240, bytes = 4096 * 2 = 8192,
//     time = 102.4, compute bound
//   sort 4x256 f32 along dimension 1: flops = 1024 * 8 = 8192, bytes = 8192,
//     time = 81.92
//
// Total = 102.4 + 81.92 = 184.32 over 2 ops.

// expected-remark @below {{compute cost: total=184.32 over 1 kernels, 2 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @main(%a: tensor<1024xf32>, %b: tensor<4x256xf32>) -> (tensor<1024xf32>, tensor<4x256xf32>) {
    %o:2 = distributed.DistributedKernel (%a : tensor<1024xf32>, %b : tensor<4x256xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024xf32>, tensor<4x256xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%xa: tensor<1024xf32>, %xb: tensor<4x256xf32>):
      // expected-remark @below {{flops=10240 bytes=8192 time=102.4}}
      %sa = "stablehlo.sort"(%xa) ({
      ^bb0(%l: tensor<f32>, %r: tensor<f32>):
        %c = stablehlo.compare LT, %l, %r : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %c : tensor<i1>
      }) {dimension = 0 : i64} : (tensor<1024xf32>) -> tensor<1024xf32>
      // expected-remark @below {{flops=8192 bytes=8192 time=81.92}}
      %sb = "stablehlo.sort"(%xb) ({
      ^bb0(%l: tensor<f32>, %r: tensor<f32>):
        %c = stablehlo.compare LT, %l, %r : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %c : tensor<i1>
      }) {dimension = 1 : i64} : (tensor<4x256xf32>) -> tensor<4x256xf32>
      distributed.DistributedYield (%sa : tensor<1024xf32>, %sb : tensor<4x256xf32>)
    }
    return %o#0, %o#1 : tensor<1024xf32>, tensor<4x256xf32>
  }
}
