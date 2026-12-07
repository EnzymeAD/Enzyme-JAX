// RUN: enzymexlamlir-opt --split-input-file --distributed-legalize-collective-groups --verify-diagnostics %s | FileCheck %s

// distributed-legalize-collective-groups rewrites a per-device program's
// collective whose group the mesh's runtime does not run into one collective
// per digit of that group. A digit the runtime does not run on its own is
// carried by its enclosing ring, as distributed-lower-collectives carries it
// (lower_collectives_off_ring.mlir). The trn2.48xlarge mesh has chip rows
// (id stride 16) and chip columns (id stride 4) on rings of 4 and 4 cores per
// chip on a switch.

// An all-gather over {0, 8, 16, 24}, rows {0, 1} by columns {0, 2}: the
// strided column digit, the minor one, is gathered first over the column ring
// keeping its coset; then the linked row pair. New channels start above the
// module's largest, 5.
// CHECK-LABEL: module @gather_trn2_two_axes
// CHECK: %[[RING:.*]] = "stablehlo.all_gather"
// CHECK-SAME: all_gather_dim = 1
// CHECK-SAME: handle = 6, type = 1
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
// CHECK-SAME: -> tensor<2x32xf32>
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %[[RING]] : (tensor<2x32xf32>) -> tensor<2x1x2x2x8xf32>
// CHECK: %[[KEPT:.*]] = stablehlo.dynamic_slice %[[SPLIT]], {{.*}} sizes = [2, 1, 2, 1, 8]
// CHECK: %[[COLUMNS:.*]] = stablehlo.reshape %[[KEPT]] : (tensor<2x1x2x1x8xf32>) -> tensor<2x16xf32>
// CHECK: %[[ROWS:.*]] = "stablehlo.all_gather"(%[[COLUMNS]])
// CHECK-SAME: handle = 7, type = 1
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16], [1, 17],
// CHECK-SAME: -> tensor<2x32xf32>
// CHECK: return %[[ROWS]]
module @gather_trn2_two_axes attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<2x8xf32>) -> tensor<2x32xf32> {
    %r = "stablehlo.all_gather"(%x) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>, replica_groups = dense<[[0, 8, 16, 24], [1, 9, 17, 25], [2, 10, 18, 26], [3, 11, 19, 27], [4, 12, 20, 28], [5, 13, 21, 29], [6, 14, 22, 30], [7, 15, 23, 31], [32, 40, 48, 56], [33, 41, 49, 57], [34, 42, 50, 58], [35, 43, 51, 59], [36, 44, 52, 60], [37, 45, 53, 61], [38, 46, 54, 62], [39, 47, 55, 63]]> : tensor<16x4xi64>, use_global_device_ids}> : (tensor<2x8xf32>) -> tensor<2x32xf32>
    return %r : tensor<2x32xf32>
  }
}

// -----

// An all-gather over the stride-2 pair digit of a ring of 8: four cosets, two
// above and two below the gathered digit.
// CHECK-LABEL: module @gather_ring_two_cosets_each_side
// CHECK: %[[RING:.*]] = "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %[[RING]] : (tensor<24xf32>) -> tensor<2x2x2x3xf32>
// CHECK: stablehlo.dynamic_slice %[[SPLIT]], {{.*}} sizes = [1, 2, 1, 3]
// CHECK-NOT: stablehlo.all_gather
module @gather_ring_two_cosets_each_side attributes {mhlo.num_partitions = 8 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main(%x: tensor<3xf32>) -> tensor<6xf32> {
    %r = "stablehlo.all_gather"(%x) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 2], [1, 3], [4, 6], [5, 7]]> : tensor<4x2xi64>, use_global_device_ids}> : (tensor<3xf32>) -> tensor<6xf32>
    return %r : tensor<6xf32>
  }
}

// -----

// A variadic all-reduce over the whole row ring by columns {0, 2}: per
// operand, one all-reduce over the row ring and one over the column ring on
// one slot per coset, the add's identity in the other.
// CHECK-LABEL: module @all_reduce_trn2_variadic
// CHECK: func.func @main(%[[X:.*]]: tensor<4xf32>, %[[Y:.*]]: tensor<2x3xf32>)
// CHECK: %[[XROWS:.*]] = "stablehlo.all_reduce"(%[[X]])
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16, 32, 48], [1, 17, 33, 49],
// CHECK: stablehlo.add
// CHECK: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
// CHECK: }) : (tensor<2x4xf32>) -> tensor<2x4xf32>
// CHECK: stablehlo.dynamic_slice
// CHECK: "stablehlo.all_reduce"(%[[Y]])
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16, 32, 48],
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12],
// CHECK: }) : (tensor<2x2x3xf32>) -> tensor<2x2x3xf32>
module @all_reduce_trn2_variadic attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4xf32>, %y: tensor<2x3xf32>) -> (tensor<4xf32>, tensor<2x3xf32>) {
    %r:2 = "stablehlo.all_reduce"(%x, %y) <{channel_handle = #stablehlo.channel_handle<handle = 7, type = 1>, replica_groups = dense<[[0, 8, 16, 24, 32, 40, 48, 56], [1, 9, 17, 25, 33, 41, 49, 57], [2, 10, 18, 26, 34, 42, 50, 58], [3, 11, 19, 27, 35, 43, 51, 59], [4, 12, 20, 28, 36, 44, 52, 60], [5, 13, 21, 29, 37, 45, 53, 61], [6, 14, 22, 30, 38, 46, 54, 62], [7, 15, 23, 31, 39, 47, 55, 63]]> : tensor<8x8xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>, tensor<2x3xf32>) -> (tensor<4xf32>, tensor<2x3xf32>)
    return %r#0, %r#1 : tensor<4xf32>, tensor<2x3xf32>
  }
}

// -----

// A reduce-scatter over {0, 8, 16, 24}: the row pair, the major digit, is
// scattered first; then the strided column digit over the column ring on one
// slot per coset.
// CHECK-LABEL: module @reduce_scatter_trn2_two_axes
// CHECK: %[[ROWS:.*]] = "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16], [1, 17],
// CHECK-SAME: scatter_dimension = 1
// CHECK: -> tensor<3x4xf32>
// CHECK: %[[SLOT:.*]] = stablehlo.reshape %[[ROWS]] : (tensor<3x4xf32>) -> tensor<3x1x2x1x2xf32>
// CHECK: %[[SLOTS:.*]] = stablehlo.dynamic_update_slice %{{.*}}, %[[SLOT]]
// CHECK: %[[FLAT:.*]] = stablehlo.reshape %[[SLOTS]] : (tensor<3x1x2x2x2xf32>) -> tensor<3x8xf32>
// CHECK: "stablehlo.reduce_scatter"(%[[FLAT]])
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
// CHECK: -> tensor<3x2xf32>
module @reduce_scatter_trn2_two_axes attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<3x8xf32>) -> tensor<3x2xf32> {
    %r = "stablehlo.reduce_scatter"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, replica_groups = dense<[[0, 8, 16, 24], [1, 9, 17, 25], [2, 10, 18, 26], [3, 11, 19, 27], [4, 12, 20, 28], [5, 13, 21, 29], [6, 14, 22, 30], [7, 15, 23, 31], [32, 40, 48, 56], [33, 41, 49, 57], [34, 42, 50, 58], [35, 43, 51, 59], [36, 44, 52, 60], [37, 45, 53, 61], [38, 46, 54, 62], [39, 47, 55, 63]]> : tensor<16x4xi64>, scatter_dimension = 1 : i64, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<3x8xf32>) -> tensor<3x2xf32>
    return %r : tensor<3x2xf32>
  }
}

// -----

// An all-to-all over the whole row ring by columns {0, 2}, split dimension 0
// and concat dimension 1: the split dimension becomes [rows, columns, rest]
// and two unit dimensions go before the concat dimension. The row ring
// exchanges directly; the column digit on its ring, one slot per coset.
// CHECK-LABEL: module @all_to_all_trn2_two_axes
// CHECK: %[[DIGITS:.*]] = stablehlo.reshape %{{.*}} : (tensor<16x3xf32>) -> tensor<4x2x2x1x1x3xf32>
// CHECK: %[[ROWS:.*]] = "stablehlo.all_to_all"(%[[DIGITS]])
// CHECK-SAME: concat_dimension = 3
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16, 32, 48],
// CHECK-SAME: split_count = 4 : i64, split_dimension = 0
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: concat_dimension = 4
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12],
// CHECK-SAME: split_count = 4 : i64, split_dimension = 1
// CHECK: stablehlo.dynamic_slice
// CHECK: stablehlo.reshape %{{.*}} -> tensor<2x24xf32>
module @all_to_all_trn2_two_axes attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<16x3xf32>) -> tensor<2x24xf32> {
    %r = "stablehlo.all_to_all"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, concat_dimension = 1 : i64, replica_groups = dense<[[0, 8, 16, 24, 32, 40, 48, 56], [1, 9, 17, 25, 33, 41, 49, 57], [2, 10, 18, 26, 34, 42, 50, 58], [3, 11, 19, 27, 35, 43, 51, 59], [4, 12, 20, 28, 36, 44, 52, 60], [5, 13, 21, 29, 37, 45, 53, 61], [6, 14, 22, 30, 38, 46, 54, 62], [7, 15, 23, 31, 39, 47, 55, 63]]> : tensor<8x8xi64>, split_count = 8 : i64, split_dimension = 0 : i64}> : (tensor<16x3xf32>) -> tensor<2x24xf32>
    return %r : tensor<2x24xf32>
  }
}

// -----

// An all-to-all over {0, 1, 4, 5}, two digits of one ring of 8, splitting and
// concatenating one dimension: the stride-4 digit is exchanged over the ring
// on one slot per coset, the linked pair directly, each on its own block.
// CHECK-LABEL: module @all_to_all_ring_same_dimension
// CHECK: stablehlo.reshape %{{.*}} : (tensor<4x3xf32>) -> tensor<2x2x1x3xf32>
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: concat_dimension = 0
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3, 4, 5, 6, 7]]>
// CHECK-SAME: split_dimension = 0
// CHECK: stablehlo.dynamic_slice
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: concat_dimension = 1
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1], [2, 3], [4, 5], [6, 7]]>
// CHECK-SAME: split_dimension = 1
module @all_to_all_ring_same_dimension attributes {mhlo.num_partitions = 8 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main(%x: tensor<4x3xf32>) -> tensor<4x3xf32> {
    %r = "stablehlo.all_to_all"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, concat_dimension = 0 : i64, replica_groups = dense<[[0, 1, 4, 5], [2, 3, 6, 7]]> : tensor<2x4xi64>, split_count = 4 : i64, split_dimension = 0 : i64}> : (tensor<4x3xf32>) -> tensor<4x3xf32>
    return %r : tensor<4x3xf32>
  }
}

// -----

// A group the runtime runs (rows {0, 1} by columns {0, 1}, a ring of four
// chips) is left as it is.
// CHECK-LABEL: module @negative_admitted_trn2
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 16, 20],
// CHECK-NOT: stablehlo.all_gather
module @negative_admitted_trn2 attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<8xf32>) -> tensor<32xf32> {
    %r = "stablehlo.all_gather"(%x) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 4, 16, 20], [1, 5, 17, 21], [2, 6, 18, 22], [3, 7, 19, 23], [8, 12, 24, 28], [9, 13, 25, 29], [10, 14, 26, 30], [11, 15, 27, 31], [32, 36, 48, 52], [33, 37, 49, 53], [34, 38, 50, 54], [35, 39, 51, 55], [40, 44, 56, 60], [41, 45, 57, 61], [42, 46, 58, 62], [43, 47, 59, 63]]> : tensor<16x4xi64>, use_global_device_ids}> : (tensor<8xf32>) -> tensor<32xf32>
    return %r : tensor<32xf32>
  }
}

// -----

// Without collective_groups every group is run: the off-ring all-gather of
// @gather_trn2_two_axes is left as it is.
// CHECK-LABEL: module @negative_no_collective_groups
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 8, 16, 24],
// CHECK-NOT: stablehlo.all_gather
module @negative_no_collective_groups attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"]}
  func.func @main(%x: tensor<2x8xf32>) -> tensor<2x32xf32> {
    %r = "stablehlo.all_gather"(%x) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>, replica_groups = dense<[[0, 8, 16, 24], [1, 9, 17, 25], [2, 10, 18, 26], [3, 11, 19, 27], [4, 12, 20, 28], [5, 13, 21, 29], [6, 14, 22, 30], [7, 15, 23, 31], [32, 40, 48, 56], [33, 41, 49, 57], [34, 42, 50, 58], [35, 43, 51, 59], [36, 44, 52, 60], [37, 45, 53, 61], [38, 46, 54, 62], [39, 47, 55, 63]]> : tensor<16x4xi64>, use_global_device_ids}> : (tensor<2x8xf32>) -> tensor<2x32xf32>
    return %r : tensor<2x32xf32>
  }
}

// -----

// A group listing its members out of ascending order is left as it is, with
// a warning: no order of its digits lists it.
// CHECK-LABEL: module @negative_descending_members
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[8, 0, 24, 16],
// CHECK-NOT: stablehlo.all_gather
module @negative_descending_members attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<2x8xf32>) -> tensor<2x32xf32> {
    // expected-warning @+1 {{its groups do not all list their devices as one product of their digits}}
    %r = "stablehlo.all_gather"(%x) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>, replica_groups = dense<[[8, 0, 24, 16], [1, 9, 17, 25], [2, 10, 18, 26], [3, 11, 19, 27], [4, 12, 20, 28], [5, 13, 21, 29], [6, 14, 22, 30], [7, 15, 23, 31], [32, 40, 48, 56], [33, 41, 49, 57], [34, 42, 50, 58], [35, 43, 51, 59], [36, 44, 52, 60], [37, 45, 53, 61], [38, 46, 54, 62], [39, 47, 55, 63]]> : tensor<16x4xi64>, use_global_device_ids}> : (tensor<2x8xf32>) -> tensor<2x32xf32>
    return %r : tensor<2x32xf32>
  }
}

// -----

// An all-gather whose groups list the column digit before the row digit,
// {0, 16, 8, 24}: the row digit, last in the listing, is gathered first, so
// the shards end up in the listing's order.
// CHECK-LABEL: module @gather_trn2_column_major_listing
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16], [1, 17],
// CHECK: %[[RING:.*]] = "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
// CHECK: stablehlo.dynamic_slice
// CHECK-NOT: stablehlo.all_gather
module @gather_trn2_column_major_listing attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<2x8xf32>) -> tensor<2x32xf32> {
    %r = "stablehlo.all_gather"(%x) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>, replica_groups = dense<[[0, 16, 8, 24], [1, 17, 9, 25], [2, 18, 10, 26], [3, 19, 11, 27], [4, 20, 12, 28], [5, 21, 13, 29], [6, 22, 14, 30], [7, 23, 15, 31], [32, 48, 40, 56], [33, 49, 41, 57], [34, 50, 42, 58], [35, 51, 43, 59], [36, 52, 44, 60], [37, 53, 45, 61], [38, 54, 46, 62], [39, 55, 47, 63]]> : tensor<16x4xi64>, use_global_device_ids}> : (tensor<2x8xf32>) -> tensor<2x32xf32>
    return %r : tensor<2x32xf32>
  }
}

// -----

// An all-reduce over the same groups, which may list its members in any
// order: one all-reduce per digit.
// CHECK-LABEL: module @all_reduce_trn2_column_major_listing
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16], [1, 17],
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
module @all_reduce_trn2_column_major_listing attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 16, 8, 24], [1, 17, 9, 25], [2, 18, 10, 26], [3, 19, 11, 27], [4, 20, 12, 28], [5, 21, 13, 29], [6, 22, 14, 30], [7, 23, 15, 31], [32, 48, 40, 56], [33, 49, 41, 57], [34, 50, 42, 58], [35, 51, 43, 59], [36, 52, 44, 60], [37, 53, 45, 61], [38, 54, 46, 62], [39, 55, 47, 63]]> : tensor<16x4xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
    return %r : tensor<4xf32>
  }
}

// -----

// Groups on different digits, each one the runtime runs (row pairs, then
// column pairs), are left as they are, without a warning.
// CHECK-LABEL: module @negative_admitted_mixed_digits
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16], [1, 17],
// CHECK-NOT: stablehlo.all_reduce
module @negative_admitted_mixed_digits attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 16], [1, 17], [2, 18], [3, 19], [4, 20], [5, 21], [6, 22], [7, 23], [8, 24], [9, 25], [10, 26], [11, 27], [12, 28], [13, 29], [14, 30], [15, 31], [32, 36], [33, 37], [34, 38], [35, 39], [40, 44], [41, 45], [42, 46], [43, 47], [48, 52], [49, 53], [50, 54], [51, 55], [56, 60], [57, 61], [58, 62], [59, 63]]> : tensor<32x2xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
    return %r : tensor<4xf32>
  }
}

// -----

// An all-gather whose groups, {0, 1, 8, 9, 2, 3, 10, 11}, list the core
// digit's two halves on either side of the column digit: one all-gather per
// prime digit, the least significant (core stride 1) first.
// CHECK-LABEL: module @gather_trn2_split_core_listing
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1], [2, 3],
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
// CHECK: stablehlo.dynamic_slice
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 2], [1, 3],
// CHECK-NOT: stablehlo.all_gather
module @gather_trn2_split_core_listing attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<2x8xf32>) -> tensor<2x64xf32> {
    %r = "stablehlo.all_gather"(%x) <{all_gather_dim = 1 : i64, channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>, replica_groups = dense<[[0, 1, 8, 9, 2, 3, 10, 11], [4, 5, 12, 13, 6, 7, 14, 15], [16, 17, 24, 25, 18, 19, 26, 27], [20, 21, 28, 29, 22, 23, 30, 31], [32, 33, 40, 41, 34, 35, 42, 43], [36, 37, 44, 45, 38, 39, 46, 47], [48, 49, 56, 57, 50, 51, 58, 59], [52, 53, 60, 61, 54, 55, 62, 63]]> : tensor<8x8xi64>, use_global_device_ids}> : (tensor<2x8xf32>) -> tensor<2x64xf32>
    return %r : tensor<2x64xf32>
  }
}

// -----

// A swap of two whole rings is one cycle, exchanged over rows, columns, rows.
// CHECK-LABEL: module @permute_swap_rows_and_columns
// CHECK: func.func @main(%[[X:.*]]: tensor<4x8xf32>)
// CHECK: %[[FLAT:.*]] = stablehlo.reshape %[[X]] : (tensor<4x8xf32>) -> tensor<32xf32>
// CHECK: %[[SCRATCH:.*]] = stablehlo.reshape %[[FLAT]] : (tensor<32xf32>) -> tensor<4x8xf32>
// CHECK: %[[ROWS:.*]] = "stablehlo.all_to_all"(%[[SCRATCH]])
// CHECK-SAME: handle = 4, type = 1
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16, 32, 48], [1, 17, 33, 49],
// CHECK: %[[COLUMNS:.*]] = "stablehlo.all_to_all"(%[[ROWS]])
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
// CHECK: "stablehlo.all_to_all"(%[[COLUMNS]])
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16, 32, 48], [1, 17, 33, 49],
// CHECK-NOT: stablehlo.collective_permute
// CHECK: return
module @permute_swap_rows_and_columns attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 0], [1, 1], [2, 2], [3, 3], [4, 16], [5, 17], [6, 18], [7, 19], [8, 32], [9, 33], [10, 34], [11, 35], [12, 48], [13, 49], [14, 50], [15, 51], [16, 4], [17, 5], [18, 6], [19, 7], [20, 20], [21, 21], [22, 22], [23, 23], [24, 36], [25, 37], [26, 38], [27, 39], [28, 52], [29, 53], [30, 54], [31, 55], [32, 8], [33, 9], [34, 10], [35, 11], [36, 24], [37, 25], [38, 26], [39, 27], [40, 40], [41, 41], [42, 42], [43, 43], [44, 56], [45, 57], [46, 58], [47, 59], [48, 12], [49, 13], [50, 14], [51, 15], [52, 28], [53, 29], [54, 30], [55, 31], [56, 44], [57, 45], [58, 46], [59, 47], [60, 60], [61, 61], [62, 62], [63, 63]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// A core-pair swap with the strided column digit runs the column on slots once.
// CHECK-LABEL: module @permute_swap_core_and_strided_column
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1], [2, 3],
// CHECK-SAME: (tensor<2x16xf32>) -> tensor<2x16xf32>
// CHECK: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
// CHECK-SAME: (tensor<4x16xf32>) -> tensor<4x16xf32>
// CHECK: stablehlo.dynamic_slice
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1], [2, 3],
// CHECK-NOT: stablehlo.all_to_all
// CHECK-NOT: stablehlo.collective_permute
// CHECK: return
module @permute_swap_core_and_strided_column attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 0], [1, 8], [2, 2], [3, 10], [4, 4], [5, 12], [6, 6], [7, 14], [8, 1], [9, 9], [10, 3], [11, 11], [12, 5], [13, 13], [14, 7], [15, 15], [16, 16], [17, 24], [18, 18], [19, 26], [20, 20], [21, 28], [22, 22], [23, 30], [24, 17], [25, 25], [26, 19], [27, 27], [28, 21], [29, 29], [30, 23], [31, 31], [32, 32], [33, 40], [34, 34], [35, 42], [36, 36], [37, 44], [38, 38], [39, 46], [40, 33], [41, 41], [42, 35], [43, 43], [44, 37], [45, 45], [46, 39], [47, 47], [48, 48], [49, 56], [50, 50], [51, 58], [52, 52], [53, 60], [54, 54], [55, 62], [56, 49], [57, 57], [58, 51], [59, 59], [60, 53], [61, 61], [62, 55], [63, 63]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// A cycle of three digits takes four exchanges, the cheapest (core) at both ends.
// CHECK-LABEL: module @permute_three_cycle
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1], [2, 3],
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16], [1, 17],
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1], [2, 3],
// CHECK-NOT: stablehlo.all_to_all
// CHECK-NOT: stablehlo.collective_permute
// CHECK: return
module @permute_three_cycle attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 0], [1, 8], [2, 2], [3, 10], [4, 4], [5, 12], [6, 6], [7, 14], [8, 16], [9, 24], [10, 18], [11, 26], [12, 20], [13, 28], [14, 22], [15, 30], [16, 1], [17, 9], [18, 3], [19, 11], [20, 5], [21, 13], [22, 7], [23, 15], [24, 17], [25, 25], [26, 19], [27, 27], [28, 21], [29, 29], [30, 23], [31, 31], [32, 32], [33, 40], [34, 34], [35, 42], [36, 36], [37, 44], [38, 38], [39, 46], [40, 48], [41, 56], [42, 50], [43, 58], [44, 52], [45, 60], [46, 54], [47, 62], [48, 33], [49, 41], [50, 35], [51, 43], [52, 37], [53, 45], [54, 39], [55, 47], [56, 49], [57, 57], [58, 51], [59, 59], [60, 53], [61, 61], [62, 55], [63, 63]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// A linked cycle stays a permute; an unlinked one in the same op becomes exchanges.
// CHECK-LABEL: module @permute_linked_and_unlinked_cycles
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 2], [1, 3],
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16, 32, 48], [1, 17, 33, 49],
// CHECK: "stablehlo.all_to_all"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 2], [1, 3],
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: tensor<64x2xi64>
// CHECK-NOT: stablehlo.all_to_all
// CHECK-NOT: stablehlo.collective_permute
// CHECK: return
module @permute_linked_and_unlinked_cycles attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 0], [1, 4], [2, 32], [3, 36], [4, 1], [5, 5], [6, 33], [7, 37], [8, 8], [9, 12], [10, 40], [11, 44], [12, 9], [13, 13], [14, 41], [15, 45], [16, 16], [17, 20], [18, 48], [19, 52], [20, 17], [21, 21], [22, 49], [23, 53], [24, 24], [25, 28], [26, 56], [27, 60], [28, 25], [29, 29], [30, 57], [31, 61], [32, 2], [33, 6], [34, 34], [35, 38], [36, 3], [37, 7], [38, 35], [39, 39], [40, 10], [41, 14], [42, 42], [43, 46], [44, 11], [45, 15], [46, 43], [47, 47], [48, 18], [49, 22], [50, 50], [51, 54], [52, 19], [53, 23], [54, 51], [55, 55], [56, 26], [57, 30], [58, 58], [59, 62], [60, 27], [61, 31], [62, 59], [63, 63]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// A shift by one around the column ring is linked and stays unchanged.
// CHECK-LABEL: module @negative_permute_linked_shift
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: handle = 3, type = 1
// CHECK-NOT: stablehlo.all_to_all
module @negative_permute_linked_shift attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 4], [1, 5], [2, 6], [3, 7], [4, 8], [5, 9], [6, 10], [7, 11], [8, 12], [9, 13], [10, 14], [11, 15], [12, 0], [13, 1], [14, 2], [15, 3], [16, 20], [17, 21], [18, 22], [19, 23], [20, 24], [21, 25], [22, 26], [23, 27], [24, 28], [25, 29], [26, 30], [27, 31], [28, 16], [29, 17], [30, 18], [31, 19], [32, 36], [33, 37], [34, 38], [35, 39], [36, 40], [37, 41], [38, 42], [39, 43], [40, 44], [41, 45], [42, 46], [43, 47], [44, 32], [45, 33], [46, 34], [47, 35], [48, 52], [49, 53], [50, 54], [51, 55], [52, 56], [53, 57], [54, 58], [55, 59], [56, 60], [57, 61], [58, 62], [59, 63], [60, 48], [61, 49], [62, 50], [63, 51]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// Pipeline-style sends from each row to the row two away close into no cycles.
// CHECK-LABEL: module @negative_permute_open_pairs
// CHECK: "stablehlo.collective_permute"
// CHECK-NOT: stablehlo.all_to_all
module @negative_permute_open_pairs attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    // expected-warning @+1 {{its pairs do not close into cycles}}
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 32], [1, 33], [2, 34], [3, 35], [4, 36], [5, 37], [6, 38], [7, 39], [8, 40], [9, 41], [10, 42], [11, 43], [12, 44], [13, 45], [14, 46], [15, 47], [16, 48], [17, 49], [18, 50], [19, 51], [20, 52], [21, 53], [22, 54], [23, 55], [24, 56], [25, 57], [26, 58], [27, 59], [28, 60], [29, 61], [30, 62], [31, 63]]> : tensor<32x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// A shift by two around the column ring is a shift over its stride-2 digit, two links.
// CHECK-LABEL: module @negative_permute_column_shift_two
// CHECK: "stablehlo.collective_permute"
// CHECK-NOT: stablehlo.all_to_all
module @negative_permute_column_shift_two attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    // expected-warning @+1 {{its shift over the digit (axis 1, stride 2, extent 2) is no single link}}
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 8], [1, 9], [2, 10], [3, 11], [4, 12], [5, 13], [6, 14], [7, 15], [8, 0], [9, 1], [10, 2], [11, 3], [12, 4], [13, 5], [14, 6], [15, 7], [16, 24], [17, 25], [18, 26], [19, 27], [20, 28], [21, 29], [22, 30], [23, 31], [24, 16], [25, 17], [26, 18], [27, 19], [28, 20], [29, 21], [30, 22], [31, 23], [32, 40], [33, 41], [34, 42], [35, 43], [36, 44], [37, 45], [38, 46], [39, 47], [40, 32], [41, 33], [42, 34], [43, 35], [44, 36], [45, 37], [46, 38], [47, 39], [48, 56], [49, 57], [50, 58], [51, 59], [52, 60], [53, 61], [54, 62], [55, 63], [56, 48], [57, 49], [58, 50], [59, 51], [60, 52], [61, 53], [62, 54], [63, 55]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// A wraparound shift over rows, columns and cores moves over columns and cores, then rows.
// CHECK-LABEL: module @shift_wraparound_rows_columns_cores
// CHECK: func.func @main(%[[X:.*]]: tensor<4x8xf32>)
// CHECK: %[[INNER:.*]] = "stablehlo.collective_permute"(%[[X]])
// CHECK-SAME: tensor<64x2xi64>
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<0>
// CHECK: %[[COLUMN_ENTERED:.*]] = stablehlo.compare EQ, %{{.*}}, %[[ZERO]]
// CHECK: %[[ENTERED:.*]] = stablehlo.and %[[COLUMN_ENTERED]], %{{.*}}
// CHECK: %[[CARRIED:.*]] = "stablehlo.collective_permute"(%[[INNER]])
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 16], [16, 32], [32, 48], [48, 0]]> : tensor<4x2xi64>
// CHECK: %[[RESULT:.*]] = stablehlo.select %[[ENTERED]], %[[CARRIED]], %[[INNER]]
// CHECK: return %[[RESULT]]
module @shift_wraparound_rows_columns_cores attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 12], [12, 13], [13, 14], [14, 15], [15, 16], [16, 17], [17, 18], [18, 19], [19, 20], [20, 21], [21, 22], [22, 23], [23, 24], [24, 25], [25, 26], [26, 27], [27, 28], [28, 29], [29, 30], [30, 31], [31, 32], [32, 33], [33, 34], [34, 35], [35, 36], [36, 37], [37, 38], [38, 39], [39, 40], [40, 41], [41, 42], [42, 43], [43, 44], [44, 45], [45, 46], [46, 47], [47, 48], [48, 49], [49, 50], [50, 51], [51, 52], [52, 53], [53, 54], [54, 55], [55, 56], [56, 57], [57, 58], [58, 59], [59, 60], [60, 61], [61, 62], [62, 63], [63, 0]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}
// -----

// A shift down over a core digit, rows, columns and the other core digit takes two runs.
// CHECK-LABEL: module @shift_split_core_digit_down
// CHECK: func.func @main(%[[X:.*]]: tensor<4x8xf32>)
// CHECK: %[[INNER:.*]] = "stablehlo.collective_permute"(%[[X]])
// CHECK-SAME: tensor<64x2xi64>
// CHECK: %[[THREE:.*]] = stablehlo.constant dense<3>
// CHECK: %[[COLUMN_ENTERED:.*]] = stablehlo.compare EQ, %{{.*}}, %[[THREE]]
// CHECK: %[[ONE:.*]] = stablehlo.constant dense<1>
// CHECK: %[[CORE_ENTERED:.*]] = stablehlo.compare EQ, %{{.*}}, %[[ONE]]
// CHECK: %[[ENTERED:.*]] = stablehlo.and %[[COLUMN_ENTERED]], %[[CORE_ENTERED]]
// CHECK: %[[CARRIED:.*]] = "stablehlo.collective_permute"(%[[INNER]])
// CHECK-SAME: source_target_pairs = dense<{{\[}}[13, 63], [15, 61], [29, 13], [31, 15], [45, 29], [47, 31], [61, 45], [63, 47]]> : tensor<8x2xi64>
// CHECK: %[[RESULT:.*]] = stablehlo.select %[[ENTERED]], %[[CARRIED]], %[[INNER]]
// CHECK: return %[[RESULT]]
module @shift_split_core_digit_down attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 63], [1, 0], [2, 61], [3, 2], [4, 1], [5, 4], [6, 3], [7, 6], [8, 5], [9, 8], [10, 7], [11, 10], [12, 9], [13, 12], [14, 11], [15, 14], [16, 13], [17, 16], [18, 15], [19, 18], [20, 17], [21, 20], [22, 19], [23, 22], [24, 21], [25, 24], [26, 23], [27, 26], [28, 25], [29, 28], [30, 27], [31, 30], [32, 29], [33, 32], [34, 31], [35, 34], [36, 33], [37, 36], [38, 35], [39, 38], [40, 37], [41, 40], [42, 39], [43, 42], [44, 41], [45, 44], [46, 43], [47, 46], [48, 45], [49, 48], [50, 47], [51, 50], [52, 49], [53, 52], [54, 51], [55, 54], [56, 53], [57, 56], [58, 55], [59, 58], [60, 57], [61, 60], [62, 59], [63, 62]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}
// -----

// A shift over three rings takes one run per ring, each predicate adding a digit.
// CHECK-LABEL: module @shift_three_rings
// CHECK: func.func @main(%[[X:.*]]: tensor<4x8xf32>)
// CHECK: %[[CORES:.*]] = "stablehlo.collective_permute"(%[[X]])
// CHECK-SAME: tensor<64x2xi64>
// CHECK: %[[CORE_ENTERED:.*]] = stablehlo.compare EQ
// CHECK: %[[COLUMNS:.*]] = "stablehlo.collective_permute"(%[[CORES]])
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 4], [4, 8], [8, 12], [12, 0], [16, 20],
// CHECK-SAME: tensor<16x2xi64>
// CHECK: %[[TWO_RUNS:.*]] = stablehlo.select %[[CORE_ENTERED]], %[[COLUMNS]], %[[CORES]]
// CHECK: %[[COLUMN_ENTERED:.*]] = stablehlo.compare EQ
// CHECK: %[[ENTERED:.*]] = stablehlo.and %[[CORE_ENTERED]], %[[COLUMN_ENTERED]]
// CHECK: %[[ROWS:.*]] = "stablehlo.collective_permute"(%[[COLUMNS]])
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 16], [16, 32], [32, 48], [48, 0]]> : tensor<4x2xi64>
// CHECK: %[[RESULT:.*]] = stablehlo.select %[[ENTERED]], %[[ROWS]], %[[TWO_RUNS]]
// CHECK: return %[[RESULT]]
module @shift_three_rings attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "ring"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 12], [12, 13], [13, 14], [14, 15], [15, 16], [16, 17], [17, 18], [18, 19], [19, 20], [20, 21], [21, 22], [22, 23], [23, 24], [24, 25], [25, 26], [26, 27], [27, 28], [28, 29], [29, 30], [30, 31], [31, 32], [32, 33], [33, 34], [34, 35], [35, 36], [36, 37], [37, 38], [38, 39], [39, 40], [40, 41], [41, 42], [42, 43], [43, 44], [44, 45], [45, 46], [46, 47], [47, 48], [48, 49], [49, 50], [50, 51], [51, 52], [52, 53], [53, 54], [54, 55], [55, 56], [56, 57], [57, 58], [58, 59], [59, 60], [60, 61], [61, 62], [62, 63], [63, 0]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// A shift over columns and cores is one link per pair, so the rule runs it unchanged.
// CHECK-LABEL: module @negative_shift_linked_columns_cores
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: handle = 3, type = 1
// CHECK-NOT: stablehlo.collective_permute
module @negative_shift_linked_columns_cores attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 12], [12, 13], [13, 14], [14, 15], [15, 0], [16, 17], [17, 18], [18, 19], [19, 20], [20, 21], [21, 22], [22, 23], [23, 24], [24, 25], [25, 26], [26, 27], [27, 28], [28, 29], [29, 30], [30, 31], [31, 16], [32, 33], [33, 34], [34, 35], [35, 36], [36, 37], [37, 38], [38, 39], [39, 40], [40, 41], [41, 42], [42, 43], [43, 44], [44, 45], [45, 46], [46, 47], [47, 32], [48, 49], [49, 50], [50, 51], [51, 52], [52, 53], [53, 54], [54, 55], [55, 56], [56, 57], [57, 58], [58, 59], [59, 60], [60, 61], [61, 62], [62, 63], [63, 48]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}
// -----

// Without wraparound links a later run, the column ring's wrap, is no single link.
// CHECK-LABEL: module @negative_shift_no_column_wraparound
// CHECK: "stablehlo.collective_permute"
// CHECK-SAME: handle = 3, type = 1
// CHECK-NOT: stablehlo.collective_permute
module @negative_shift_no_column_wraparound attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {wraparound_pairs = false}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    // expected-warning @+1 {{its shift over the digit (axis 1, stride 1, extent 4) is no single link}}
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 12], [12, 13], [13, 14], [14, 15], [15, 16], [16, 17], [17, 18], [18, 19], [19, 20], [20, 21], [21, 22], [22, 23], [23, 24], [24, 25], [25, 26], [26, 27], [27, 28], [28, 29], [29, 30], [30, 31], [31, 32], [32, 33], [33, 34], [34, 35], [35, 36], [36, 37], [37, 38], [38, 39], [39, 40], [40, 41], [41, 42], [42, 43], [43, 44], [44, 45], [45, 46], [46, 47], [47, 48], [48, 49], [49, 50], [50, 51], [51, 52], [52, 53], [53, 54], [54, 55], [55, 56], [56, 57], [57, 58], [58, 59], [59, 60], [60, 61], [61, 62], [62, 63], [63, 0]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// A swap of devices 0 and 20, two rings apart, neither permutes nor shifts digits.
// CHECK-LABEL: module @negative_permute_diagonal_swap
// CHECK: "stablehlo.collective_permute"
// CHECK-NOT: stablehlo.all_to_all
module @negative_permute_diagonal_swap attributes {mhlo.num_partitions = 64 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    // expected-warning @+1 {{its pairs neither permute nor shift mesh digits}}
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 20], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6], [7, 7], [8, 8], [9, 9], [10, 10], [11, 11], [12, 12], [13, 13], [14, 14], [15, 15], [16, 16], [17, 17], [18, 18], [19, 19], [20, 0], [21, 21], [22, 22], [23, 23], [24, 24], [25, 25], [26, 26], [27, 27], [28, 28], [29, 29], [30, 30], [31, 31], [32, 32], [33, 33], [34, 34], [35, 35], [36, 36], [37, 37], [38, 38], [39, 39], [40, 40], [41, 41], [42, 42], [43, 43], [44, 44], [45, 45], [46, 46], [47, 47], [48, 48], [49, 49], [50, 50], [51, 51], [52, 52], [53, 53], [54, 54], [55, 55], [56, 56], [57, 57], [58, 58], [59, 59], [60, 60], [61, 61], [62, 62], [63, 63]]> : tensor<64x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// A swap with the strided digit of a line has no ring to carry its exchange.
// CHECK-LABEL: module @negative_permute_line
// CHECK: "stablehlo.collective_permute"
// CHECK-NOT: stablehlo.all_to_all
module @negative_permute_line attributes {mhlo.num_partitions = 16 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["line", "switch"], collective_groups = {}}
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    // expected-warning @+1 {{no ring the runtime runs encloses its digit (axis 0, stride 2, extent 2)}}
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 0], [1, 8], [2, 2], [3, 10], [4, 4], [5, 12], [6, 6], [7, 14], [8, 1], [9, 9], [10, 3], [11, 11], [12, 5], [13, 13], [14, 7], [15, 15]]> : tensor<16x2xi64>}> : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}
