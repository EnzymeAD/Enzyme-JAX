// RUN: enzymexlamlir-opt --verify-diagnostics --distributed-print-compute-cost %s -o /dev/null
// RUN: enzymexlamlir-opt --distributed-print-compute-cost="flops=1.0e6 mem-bandwidth=1.0e6" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FAST

// distributed-print-compute-cost reports the per-op roofline of the ops in
// each distributed kernel body: time = max(flops / F, bytes / M), with bytes
// the operand and result bytes (ComputeCost.h). This pass's own numbers are
// left as plain floats (collective step durations round to integer
// nanoseconds; see CollectiveCost.h's Units note), so the arithmetic
// below is exact. The mesh declares device_flops = 1.0e11 FLOP/s and
// device_mem_bandwidth = 1.0e11 bytes/s (SI, Ops.td); converted to this
// model's internal FLOP/ns and bytes/ns (MeshCostMetadata.cpp divides by
// 1e9), that is F = 100 and M = 100.
//
//   dot_general 8x16 . 16x4 -> 8x4, f32:
//     flops = 2 * 32 * 16 = 1024, bytes = (128 + 64 + 32) * 4 = 896
//     time = max(10.24, 8.96) = 10.24, compute bound
//   add of two 8x4 f32 -> 8x4 f32:
//     flops = 32, bytes = 3 * 128 = 384, time = max(0.32, 3.84) = 3.84,
//     memory bound
//   compare of two 8x4 f32 -> 8x4 i1 (1 byte per element):
//     flops = 32, bytes = 2 * 128 + 32 = 288, time = 2.88
//   exponential 8x4 f32: a transcendental, weight 1 per element:
//     flops = 32, bytes = 256, time = 2.56
//   reshape: free, so it is costed at zero and not reported as unknown
//   count_leading_zeros 4 x i32: not in the table, so bytes only:
//     flops = 0, bytes = 2 * 16 = 32, time = 0.32, counted as unknown
//   the DistributedYield terminator is not costed
//
// A second kernel holds legacy dots, which contract the lhs's last
// dimension:
//   dot 8x16 . 16 -> 8, f32:
//     flops = 2 * 8 * 16 = 256, bytes = (128 + 16 + 8) * 4 = 608
//     time = max(2.56, 6.08) = 6.08, memory bound
//   dot 16 . 16x4 -> 4, f32, a vector lhs:
//     flops = 2 * 4 * 16 = 128, bytes = (16 + 64 + 4) * 4 = 336, time = 3.36
//   dot 16 . 16 -> scalar, f32:
//     flops = 2 * 1 * 16 = 32, bytes = (16 + 16 + 1) * 4 = 132, time = 1.32
//
// A third kernel holds slices, which read only what they keep and so are
// charged twice their result's bytes, not their operand's:
//   slice 8x16 -> 2x16, f32: bytes = 2 * 128 = 256, time = 2.56
//   dynamic_slice 8x16 -> 2x16, f32, with two i32 start indices:
//     bytes = 256 likewise, time = 2.56
//
// Total = 10.24 + 3.84 + 2.88 + 2.56 + 0 + 0.32 + 6.08 + 3.36 + 1.32 + 2.56 +
// 2.56 = 35.72 over 11 ops. With the flops and mem-bandwidth options set to
// 1e6, which override the mesh, every time shrinks by 1e4 (0.003572 in total).
// FAST: compute cost: total=0.003572

// expected-remark @below {{compute cost: total=35.72 over 3 kernels, 11 ops (unknown: 1, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @main(%a: tensor<8x16xf32>, %b: tensor<16x4xf32>, %i: tensor<4xi32>) -> (tensor<32xf32>, tensor<4xi32>) {
    %r:2 = distributed.DistributedKernel (%a : tensor<8x16xf32>, %b : tensor<16x4xf32>, %i : tensor<4xi32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<32xf32>, tensor<4xi32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    ^bb0(%x: tensor<8x16xf32>, %y: tensor<16x4xf32>, %z: tensor<4xi32>):
      // expected-remark @below {{flops=1024 bytes=896 time=10.24}}
      %d = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x4xf32>) -> tensor<8x4xf32>
      // expected-remark @below {{flops=32 bytes=384 time=3.84}}
      %s = stablehlo.add %d, %d : tensor<8x4xf32>
      // expected-remark @below {{flops=32 bytes=288 time=2.88}}
      %c = stablehlo.compare GT, %s, %d : (tensor<8x4xf32>, tensor<8x4xf32>) -> tensor<8x4xi1>
      // expected-remark @below {{flops=32 bytes=256 time=2.56}}
      %e = stablehlo.exponential %s : tensor<8x4xf32>
      // expected-remark @below {{flops=0 bytes=0 time=0}}
      %f = stablehlo.reshape %e : (tensor<8x4xf32>) -> tensor<32xf32>
      // expected-remark @below {{flops=0 bytes=32 time=0.32 (unknown op)}}
      %n = stablehlo.count_leading_zeros %z : tensor<4xi32>
      distributed.DistributedYield (%f : tensor<32xf32>, %n : tensor<4xi32>)
    }
    return %r#0, %r#1 : tensor<32xf32>, tensor<4xi32>
  }

  func.func @legacy_dot(%a: tensor<8x16xf32>, %v: tensor<16xf32>, %w: tensor<16x4xf32>) -> (tensor<8xf32>, tensor<4xf32>, tensor<f32>) {
    %r:3 = distributed.DistributedKernel (%a : tensor<8x16xf32>, %v : tensor<16xf32>, %w : tensor<16x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<8xf32>, tensor<4xf32>, tensor<f32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      axes () {
    ^bb0(%x: tensor<8x16xf32>, %y: tensor<16xf32>, %z: tensor<16x4xf32>):
      // expected-remark @below {{flops=256 bytes=608 time=6.08}}
      %d = stablehlo.dot %x, %y : (tensor<8x16xf32>, tensor<16xf32>) -> tensor<8xf32>
      // expected-remark @below {{flops=128 bytes=336 time=3.36}}
      %e = stablehlo.dot %y, %z : (tensor<16xf32>, tensor<16x4xf32>) -> tensor<4xf32>
      // expected-remark @below {{flops=32 bytes=132 time=1.32}}
      %s = stablehlo.dot %y, %y : (tensor<16xf32>, tensor<16xf32>) -> tensor<f32>
      distributed.DistributedYield (%d : tensor<8xf32>, %e : tensor<4xf32>, %s : tensor<f32>)
    }
    return %r#0, %r#1, %r#2 : tensor<8xf32>, tensor<4xf32>, tensor<f32>
  }

  func.func @slices(%a: tensor<8x16xf32>, %i: tensor<i32>) -> (tensor<2x16xf32>, tensor<2x16xf32>) {
    %r:2 = distributed.DistributedKernel (%a : tensor<8x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<2x16xf32>, tensor<2x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%x: tensor<8x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %s = stablehlo.slice %x [2:4, 0:16] : (tensor<8x16xf32>) -> tensor<2x16xf32>
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %d = stablehlo.dynamic_slice %x, %j, %j, sizes = [2, 16] : (tensor<8x16xf32>, tensor<i32>, tensor<i32>) -> tensor<2x16xf32>
      distributed.DistributedYield (%s : tensor<2x16xf32>, %d : tensor<2x16xf32>)
    }
    return %r#0, %r#1 : tensor<2x16xf32>, tensor<2x16xf32>
  }
}
