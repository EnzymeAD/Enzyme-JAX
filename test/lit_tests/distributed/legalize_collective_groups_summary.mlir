// RUN: enzymexlamlir-opt --distributed-legalize-collective-groups=summary %s -o /dev/null 2>&1 | FileCheck %s

// With summary, distributed-legalize-collective-groups counts the
// collectives it rewrote and left, collective_permutes included, and the
// number of collective_permutes seen. The mesh is trn2.48xlarge's
// (legalize_collective_groups.mlir).

// CHECK: warning: distributed-legalize-collective-groups: left all_gather whose group the runtime does not run: a group is no product of mesh digits
// CHECK: warning: distributed-legalize-collective-groups: left collective_permute whose pairs the runtime does not run: its pairs do not send to every device
// CHECK: remark: distributed-legalize-collective-groups: rewrote 1, left 2, permutes 1
module @summary attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<2x8xf32>) -> (tensor<2x32xf32>, tensor<2x32xf32>, tensor<2x8xf32>) {
    %rewritten = "stablehlo.all_gather"(%x) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 8, 16, 24], [1, 9, 17, 25], [2, 10, 18, 26], [3, 11, 19, 27], [4, 12, 20, 28], [5, 13, 21, 29], [6, 14, 22, 30], [7, 15, 23, 31], [32, 40, 48, 56], [33, 41, 49, 57], [34, 42, 50, 58], [35, 43, 51, 59], [36, 44, 52, 60], [37, 45, 53, 61], [38, 46, 54, 62], [39, 47, 55, 63]]> : tensor<16x4xi64>, use_global_device_ids}> : (tensor<2x8xf32>) -> tensor<2x32xf32>
    %left = "stablehlo.all_gather"(%x) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, replica_groups = dense<[[0, 8, 16, 25], [1, 9, 17, 24], [2, 10, 18, 26], [3, 11, 19, 27], [4, 12, 20, 28], [5, 13, 21, 29], [6, 14, 22, 30], [7, 15, 23, 31], [32, 40, 48, 56], [33, 41, 49, 57], [34, 42, 50, 58], [35, 43, 51, 59], [36, 44, 52, 60], [37, 45, 53, 61], [38, 46, 54, 62], [39, 47, 55, 63]]> : tensor<16x4xi64>, use_global_device_ids}> : (tensor<2x8xf32>) -> tensor<2x32xf32>
    %permuted = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 8], [8, 0]]> : tensor<2x2xi64>}> : (tensor<2x8xf32>) -> tensor<2x8xf32>
    return %rewritten, %left, %permuted : tensor<2x32xf32>, tensor<2x32xf32>, tensor<2x8xf32>
  }
}
