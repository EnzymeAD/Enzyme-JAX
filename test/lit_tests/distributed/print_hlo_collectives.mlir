// RUN: enzymexlamlir-opt --split-input-file --distributed-print-hlo-collectives %s -o /dev/null 2>&1 | FileCheck %s

// distributed-print-hlo-collectives decodes each StableHLO collective's
// device ids onto the mesh's digits (axis, stride within the axis, extent)
// and prices it through the planner. The mesh is 2 x 4 devices: axis 0 of
// extent 2 at id stride 4 (10 bytes/ns), axis 1 of extent 4 at id stride 1
// (100 bytes/ns), 1000 ns per round on both and a 5000 ns launch. The
// expected durations are those of distributed-print-primitive-footprints for
// the same step, with bandwidths=10,100 latency=1000, so they are not
// recomputed by this pass. Every payload is tensor<1024xf32>, 4096 bytes.

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10, 1.0e11], axis_latencies = [1.0e-6, 1.0e-6], launch_latency = 5.0e-6}

// One-axis groups on the fast axis: all-reduce over 4 on axis 1 (footprint
// 7082).
// CHECK-LABEL: remark: all_reduce groups 2 digits [(1, 1, 4)] bytes 4096 latency 7082 steps [all-reduce axis1.x4 7082]
func.func @one_axis_fast(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1, 2, 3], [4, 5, 6, 7]]> : tensor<2x4xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// One-axis groups on the slow axis, members at id stride 4: all-gather over 2
// on axis 0 (footprint 6410).
// CHECK-LABEL: remark: all_gather groups 4 digits [(0, 1, 2)] bytes 4096 latency 6410 steps [all-gather axis0.x2 6410]
func.func @one_axis_slow(%x: tensor<1024xf32>) -> tensor<2048xf32> {
  %r = "stablehlo.all_gather"(%x) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 4], [1, 5], [2, 6], [3, 7]]> : tensor<4x2xi64>, use_global_device_ids}> : (tensor<1024xf32>) -> tensor<2048xf32>
  return %r : tensor<2048xf32>
}

// A sub-axis digit: members 2 apart on axis 1, the digit of stride 2 and
// extent 2. Reduce-scatter over 2 on axis 1 (footprint 6020).
// CHECK-LABEL: remark: reduce_scatter groups 4 digits [(1, 2, 2)] bytes 4096 latency 6020 steps [reduce-scatter axis1.x2 6020]
func.func @sub_axis_digit(%x: tensor<1024xf32>) -> tensor<512xf32> {
  %r = "stablehlo.reduce_scatter"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 0>, replica_groups = dense<[[0, 2], [1, 3], [4, 6], [5, 7]]> : tensor<4x2xi64>, scatter_dimension = 0 : i64, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<512xf32>
  return %r : tensor<512xf32>
}

// A group over both axes is planned as a chain: all-reduce over 2 on axis 0
// (footprint 6410), then over 4 on axis 1 (7082). The planner finds it
// cheaper here than reduce-scattering over the fast axis first (7031 + 6102
// + 7031).
// CHECK-LABEL: remark: all_reduce groups 1 digits [(0, 1, 2), (1, 1, 4)] bytes 4096 latency 13492 steps [all-reduce axis0.x2 6410, all-reduce axis1.x4 7082]
func.func @multi_axis_chain(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 4, type = 0>, replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// A channel without use_global_device_ids is cross-replica-and-partition: the
// one replica's group spans every partition, so it prices as the chain above.
// CHECK-LABEL: remark: all_reduce groups 1 digits [(0, 1, 2), (1, 1, 4)] bytes 4096 latency 13492
func.func @replica_group_all_partitions(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 5, type = 0>, replica_groups = dense<0> : tensor<1x1xi64>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// Without a channel the op is cross-replica, and with one replica each device
// is alone: nothing moves.
// CHECK-LABEL: remark: all_reduce groups 8 digits [] bytes 4096 latency 0 steps []
func.func @cross_replica_alone(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{replica_groups = dense<0> : tensor<1x1xi64>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// Groups of one op on different digits, as Alpa's pipeline padding writes
// them: two pairs on the slow axis and two on the fast one. The op takes the
// slower group's price, all-reduce over 2 on axis 0 (footprint 6410).
// CHECK-LABEL: remark: all_reduce groups 4 digits [(0, 1, 2)] bytes 4096 latency 6410 steps [all-reduce axis0.x2 6410]
func.func @mixed_groups(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 6, type = 0>, replica_groups = dense<[[2, 3], [0, 4], [6, 7], [1, 5]]> : tensor<4x2xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// A group that is no digit product (0, 1, 2 and 5 vary over three values of
// axis 1 and two of axis 0) is one footprint of its size on the slowest axis
// it varies on: all-reduce over 4 on axis 0 (footprint 7819).
// CHECK-LABEL: remark: all_reduce groups 2 digits [] irregular bytes 4096 latency 7819 steps [all-reduce axis0.x4 7819]
func.func @irregular_group(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 7, type = 0>, replica_groups = dense<[[0, 1, 2, 5], [3, 4, 6, 7]]> : tensor<2x4xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// All-to-all over 4 on axis 1 (footprint 7041).
// CHECK-LABEL: remark: all_to_all groups 2 digits [(1, 1, 4)] bytes 4096 latency 7041 steps [all-to-all axis1.x4 7041]
func.func @all_to_all(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_to_all"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 8, type = 0>, concat_dimension = 0 : i64, replica_groups = dense<[[0, 1, 2, 3], [4, 5, 6, 7]]> : tensor<2x4xi64>, split_count = 4 : i64, split_dimension = 0 : i64}> : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// A shift along axis 1 changes every device's axis-1 coordinate and no other:
// permute footprint over axis 1 with change fraction 1 (6041).
// CHECK-LABEL: remark: collective_permute groups 0 digits [(1, 1, 4)] bytes 4096 latency 6041 steps [permute axis1.x4 6041]
func.func @permute_one_axis(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 9, type = 1>, source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4]]> : tensor<8x2xi64>}> : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// Swapping each device with the one differing on both axes crosses both:
// permute footprint over axes 0 and 1, change fractions 1 and 1 (7410).
// CHECK-LABEL: remark: collective_permute groups 0 digits [(0, 1, 2), (1, 1, 4)] bytes 4096 latency 7410 steps [permute axis0.x2 axis1.x4 7410]
func.func @permute_two_axes(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 10, type = 1>, source_target_pairs = dense<[[0, 5], [5, 0], [1, 4], [4, 1], [2, 7], [7, 2], [3, 6], [6, 3]]> : tensor<8x2xi64>}> : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// Without a channel a permute's pairs name replicas, and with one replica
// nothing moves.
// CHECK-LABEL: remark: collective_permute groups 0 digits [] bytes 4096 latency 0 steps []
func.func @permute_without_channel(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.collective_permute"(%x) <{source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// -----

// An irregular group is priced on whichever axis it varies on is slowest for
// the footprint, rounds included. Here axis 1 has a tenth of axis 0's
// bandwidth but axis 0's rounds take 100 us, so the 16-byte all-reduce over 4
// is slowest on axis 0: recursive doubling, 5000 + 2 * 100000 = 205000 ns
// (on axis 1 it would be 5000 + 2 * 1000 + 3 = 7003).
// CHECK-LABEL: remark: all_reduce groups 2 digits [] irregular bytes 16 latency 205000 steps [all-reduce axis0.x4 205000]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e11, 1.0e10], axis_latencies = [1.0e-4, 1.0e-6], launch_latency = 5.0e-6}

func.func @irregular_slowest_by_rounds(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1, 2, 5], [3, 4, 6, 7]]> : tensor<2x4xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// Several digits of one axis. The mesh is 2 x 8 devices: axis 0 of extent 2
// at id stride 8, axis 1 of extent 8 at id stride 1, so device 8 * a + b has
// coordinate b on axis 1. Every payload is tensor<1024xf32>, 4096 bytes.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 8>, !distributed.physical_comm_axis<8, 1>] {axis_bandwidths = [1.0e10, 1.0e11], axis_latencies = [1.0e-6, 1.0e-6], launch_latency = 5.0e-6}

// Coordinates {0, 1, 4, 5} of axis 1 are the product of its digits of stride
// 4 and of stride 1, extent 2 each, listed major first. The planner takes
// both atoms in one all-reduce step. The group of base 2 is listed first,
// so the remark (the first of equally slow groups) shows a base other than 0.
// CHECK-LABEL: remark: all_reduce groups 4 digits [(1, 4, 2), (1, 1, 2)] bytes 4096
// CHECK-SAME:  steps [all-reduce axis1.x2 axis1.x2 {{[0-9]+}}]
func.func @two_digits_one_axis(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[2, 6, 3, 7], [0, 4, 1, 5], [8, 12, 9, 13], [10, 14, 11, 15]]> : tensor<4x4xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// Digits that touch, of stride 1 and 2 on axis 1, read as their one coarser
// digit of stride 1 and extent 4.
// CHECK-LABEL: remark: all_reduce groups 4 digits [(1, 1, 4)] bytes 4096
func.func @touching_digits_one_axis(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]> : tensor<4x4xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// Two digits of axis 1 in a product with the whole of axis 0: digits by axis,
// then major first within axis 1. The chain gathers axis 0, then both digits
// of axis 1.
// CHECK-LABEL: remark: all_gather groups 2 digits [(0, 1, 2), (1, 4, 2), (1, 1, 2)] bytes 4096
// CHECK-SAME:  steps [all-gather axis0.x2 {{[0-9]+}}, all-gather axis1.x2 axis1.x2 {{[0-9]+}}]
func.func @split_axis_with_whole_axis(%x: tensor<1024xf32>) -> tensor<8192xf32> {
  %r = "stablehlo.all_gather"(%x) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 3, type = 0>, replica_groups = dense<[[0, 1, 4, 5, 8, 9, 12, 13], [2, 3, 6, 7, 10, 11, 14, 15]]> : tensor<2x8xi64>, use_global_device_ids}> : (tensor<1024xf32>) -> tensor<8192xf32>
  return %r : tensor<8192xf32>
}

// Coordinates {0, 1, 3, 4} are progressions of stride 1 and 3, but no digits
// of the axis: stride 3 doesn't nest with the digit of stride 1 and extent 2.
// CHECK-LABEL: remark: all_reduce groups 4 digits [] irregular
func.func @negative_progressions_not_digits(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 4, type = 0>, replica_groups = dense<[[0, 1, 3, 4], [2, 5, 6, 7], [8, 9, 11, 12], [10, 13, 14, 15]]> : tensor<4x4xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// Coordinates {1, 2, 5, 6} have the offsets of the digits of stride 4 and 1,
// but their base 1 is not 0 on the digit of stride 1.
// CHECK-LABEL: remark: all_reduce groups 4 digits [] irregular
func.func @negative_base_off_digit_boundary(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 5, type = 0>, replica_groups = dense<[[1, 2, 5, 6], [0, 3, 4, 7], [9, 10, 13, 14], [8, 11, 12, 15]]> : tensor<4x4xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// -----

// Digits must start and end at the axis's prime-digit boundaries. The mesh is
// one axis of 12 devices, cut at strides 1, 3 and 6 (prime digits of extent
// 3, 2 and 2). Every payload is tensor<1024xf32>, 4096 bytes.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<12, 1>] {axis_bandwidths = [1.0e10], axis_latencies = [1.0e-6], launch_latency = 5.0e-6}

// Coordinates {0, 1, 2, 6, 7, 8} are the digits of stride 6 and extent 2 and
// of stride 1 and extent 3, both on boundaries.
// CHECK-LABEL: remark: all_reduce groups 2 digits [(0, 6, 2), (0, 1, 3)] bytes 4096
// CHECK-SAME:  steps [all-reduce axis0.x2 axis0.x3 {{[0-9]+}}]
func.func @two_digits_on_prime_boundaries(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1, 2, 6, 7, 8], [3, 4, 5, 9, 10, 11]]> : tensor<2x6xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}

// Coordinates {0, 1, 6, 7} are the digits of stride 6 and of stride 1, extent
// 2 each, but the latter ends at 2, which is no boundary.
// CHECK-LABEL: remark: all_reduce groups 3 digits [] irregular
func.func @negative_digit_off_prime_boundary(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11]]> : tensor<3x4xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  return %r : tensor<1024xf32>
}
