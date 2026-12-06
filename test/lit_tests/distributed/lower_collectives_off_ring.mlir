// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-lower-collectives %s | FileCheck %s

// On a mesh with collective_groups, distributed-lower-collectives emits a step
// whose group the runtime does not run over the whole ring the group lies on
// (CollectiveCost.h, "Groups the runtime does not run"). The ring's members
// are [high, group, low]: the digits above the step's, the step's own and
// those below it. Each device decodes its own (high, low), its coset, from
// partition_id, and:
//   - an all-gather gathers over the ring and keeps its coset's shards;
//   - an all-reduce, reduce-scatter or all-to-all puts its data in its
//     coset's slot, the reduction's identity elsewhere, runs over the ring and
//     keeps its coset's slot;
//   - a permute between unlinked chips runs as all-to-alls through a scratch
//     split of the payload (Realization::Exchanges).
// The decomposer prices these forms (print_collective_plan_off_ring.mlir).

// An all-gather over the strided pair {0, 2} of a ring of 4: gathered over the
// ring, the coset's two shards kept.
// CHECK-LABEL: module @gather_strided_pair
// CHECK: %[[LOW:.*]] = stablehlo.remainder
// CHECK: %[[RING:.*]] = "stablehlo.all_gather"
// CHECK-SAME: all_gather_dim = 0
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3]]> : tensor<1x4xi64>
// CHECK-SAME: -> tensor<4x8xf32>
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %[[RING]] : (tensor<4x8xf32>) -> tensor<1x2x2x1x8xf32>
// CHECK: stablehlo.dynamic_slice %[[SPLIT]], %{{.*}}, %{{.*}}, %[[LOW]], %{{.*}}, %{{.*}}, sizes = [1, 2, 1, 1, 8]
// CHECK-SAME: -> tensor<1x2x1x1x8xf32>
module @gather_strided_pair {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<16xf32> 0
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %lhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<4> to tensor<16xf32> on %meshp : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16xf32>> -> tensor<16xf32>
}

// -----

// An all-gather over the middle pair digit of a ring of 8 (stride 2): four
// cosets, two above and two below the gathered digit.
// CHECK-LABEL: module @gather_two_cosets_each_side
// CHECK: %[[RING:.*]] = "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %[[RING]] : (tensor<8x8xf32>) -> tensor<2x2x2x1x8xf32>
// CHECK: stablehlo.dynamic_slice %[[SPLIT]], {{.*}} sizes = [1, 2, 1, 1, 8]
module @gather_two_cosets_each_side {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<8, 1>
  %d4 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %d2 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %d1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<16xf32> 0
  %meshp = axis.product (%d4 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %d2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %d1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%d2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %lhs1 = axis.product (%d4 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>)
  %rhs1 = axis.product (%d4 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>)
  %lhs2 = axis.product (%d1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %rhs2 = axis.product (%d1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs3 = axis.product (%d2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<8> to tensor<16xf32> on %meshp : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16xf32>> -> tensor<16xf32>
}

// -----

// An all-gather over the stride-2 and stride-4 digits of a ring of 8 into one
// tile dimension, stride 2 major: the group {0, 2, 4, 6} is strided, so the
// ring's members are kept in ring order and transposed to the tile's order.
// CHECK-LABEL: module @gather_two_digits_minor_first
// CHECK: %[[RING:.*]] = "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3, 4, 5, 6, 7]]>
// CHECK: stablehlo.dynamic_slice {{.*}} sizes = [1, 4, 1, 1, 8]
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %{{.*}} : (tensor<4x8xf32>) -> tensor<2x2x1x8xf32>
// CHECK: stablehlo.transpose %[[SPLIT]], dims = [1, 0, 2, 3]
module @gather_two_digits_minor_first {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<8, 1>
  %d4 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %d2 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %d1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<32xf32> 0
  %meshp = axis.product (%d4 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %d2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %d1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%d2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %d4 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<32xf32>, 0> <32, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 32, 1>)
  %lhs1 = axis.product (%d1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %rhs1 = axis.product (%d1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%d2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %rep4 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x4 = axis.factor %rep4 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%x4 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs3 = axis.product (%d4 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<32>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<32>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<8> to tensor<32xf32> on %meshp : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<32xf32>> -> tensor<32xf32>
}

// -----

// A max over the strided pair: one slot per coset, -inf in the other, reduced
// over the ring.
// CHECK-LABEL: module @all_reduce_strided_pair
// CHECK: %[[LOW:.*]] = stablehlo.remainder
// CHECK: %[[OWN:.*]] = stablehlo.reshape %{{.*}} : (tensor<1x8xf32>) -> tensor<1x1x1x1x8xf32>
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<0xFF800000> : tensor<1x1x2x1x8xf32>
// CHECK: %[[SLOTS:.*]] = stablehlo.dynamic_update_slice %[[FILL]], %[[OWN]], %{{[^,]*}}, %{{[^,]*}}, %[[LOW]],
// CHECK: %[[FLAT:.*]] = stablehlo.reshape %[[SLOTS]] : (tensor<1x1x2x1x8xf32>) -> tensor<2x8xf32>
// CHECK: %[[SUM:.*]] = "stablehlo.all_reduce"(%[[FLAT]])
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3]]>
// CHECK: stablehlo.maximum
// CHECK: %[[BACK:.*]] = stablehlo.reshape %[[SUM]] : (tensor<2x8xf32>) -> tensor<1x1x2x1x8xf32>
// CHECK: stablehlo.dynamic_slice %[[BACK]], %{{[^,]*}}, %{{[^,]*}}, %[[LOW]], %{{.*}} sizes = [1, 1, 1, 1, 8]
module @all_reduce_strided_pair {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %red = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %lhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<4> to tensor<8xf32> on %meshp : !axis.factor_group<4> reduces (%red : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %r = stablehlo.maximum %a, %b : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// A reduce-scatter over the strided pair: the coset's two pieces in its slot
// of the ring's four, zero elsewhere, scattered over the ring.
// CHECK-LABEL: module @reduce_scatter_strided_pair
// CHECK: %[[LOW:.*]] = stablehlo.remainder
// CHECK: %[[FILL:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<1x2x2x1x4xf32>
// CHECK: %[[SLOTS:.*]] = stablehlo.dynamic_update_slice %[[FILL]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[LOW]],
// CHECK: %[[FLAT:.*]] = stablehlo.reshape %[[SLOTS]] : (tensor<1x2x2x1x4xf32>) -> tensor<4x4xf32>
// CHECK: "stablehlo.reduce_scatter"(%[[FLAT]])
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3]]>
// CHECK-SAME: scatter_dimension = 0
module @reduce_scatter_strided_pair {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %red = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %x2 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %lhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<8>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<4> to tensor<4xf32> on %meshp : !axis.factor_group<4> reduces (%red : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %r = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// An all-to-all over the strided pair at a large payload, where it beats the
// gather and slice: the coset's two chunks in its slot of the ring's four,
// exchanged over the ring, the coset's two received chunks kept.
// CHECK-LABEL: module @all_to_all_strided_pair
// CHECK: %[[LOW:.*]] = stablehlo.remainder
// CHECK: %[[SLOTS:.*]] = stablehlo.dynamic_update_slice %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[LOW]],
// CHECK: %[[FLAT:.*]] = stablehlo.reshape %[[SLOTS]] : (tensor<1x2x2x1x524288x1xf32>) -> tensor<4x524288x1xf32>
// CHECK: %[[EXCHANGED:.*]] = "stablehlo.all_to_all"(%[[FLAT]])
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3]]>
// CHECK-SAME: split_count = 4
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %[[EXCHANGED]] : (tensor<1x524288x4xf32>) -> tensor<1x524288x1x2x2x1xf32>
// CHECK: stablehlo.dynamic_slice %[[SPLIT]], %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[LOW]], %{{.*}} sizes = [1, 524288, 1, 2, 1, 1]
module @all_to_all_strided_pair {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<1048576x1xf32> 0
  %ti1 = axis.getaxis tensor<1048576x1xf32> 1
  %to0 = axis.getaxis tensor<524288x2xf32> 0
  %to1 = axis.getaxis tensor<524288x2xf32> 1
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<1048576x1xf32>, 0> <1048576, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<1048576x1xf32>, 0>, 1048576, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<524288x2xf32>, 0> <524288, 1>
  %rhs0 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %x2 : !axis.axis_factor<!axis.shape_axis<tensor<524288x2xf32>, 0>, 524288, 1>)
  %lhs1 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %x3 = axis.factor %to1 : !axis.shape_axis<tensor<524288x2xf32>, 1> <2, 1>
  %rhs1 = axis.product (%x3 : !axis.axis_factor<!axis.shape_axis<tensor<524288x2xf32>, 1>, 2, 1>)
  %lhs2 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs2 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<1048576>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<1048576>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<1048576x1xf32>
  %h = distributed.Collective %in : tensor<1048576x1xf32> on %meshp : !axis.factor_group<4> to tensor<524288x2xf32> on %meshp : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<524288x2xf32>> -> tensor<524288x2xf32>
}

// -----

// trn2.48xlarge (chip rows and columns rings of 4, 4 cores per chip): an
// all-gather over {0, 8, 16, 24}, rows {0, 1} by columns {0, 2}. The row pair
// is linked and gathers as it is; the column pair gathers over the column ring
// and keeps its coset. The two steps stay separate calls.
// CHECK-LABEL: module @gather_trn2_two_axes
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16], [1, 17],
// CHECK-SAME: -> tensor<2x8xf32>
// CHECK: %[[RING:.*]] = "stablehlo.all_gather"
// CHECK-SAME: all_gather_dim = 1
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
// CHECK-SAME: -> tensor<2x4x8xf32>
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %[[RING]] : (tensor<2x4x8xf32>) -> tensor<2x1x2x2x1x8xf32>
// CHECK: stablehlo.dynamic_slice %[[SPLIT]], {{.*}} sizes = [2, 1, 2, 1, 1, 8]
// CHECK-NOT: stablehlo.all_gather
module @gather_trn2_two_axes {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 16> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 16> <2, 1>
  %chi = axis.factor %p1 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %clo = axis.factor %p1 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %core = axis.factor %p2 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<32xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %core : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<32xf32>, 0> <32, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 32, 1>)
  %lhs1 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 2>)
  %rhs1 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 2>)
  %lhs2 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %rhs2 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %lhs3 = axis.product (%core : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %rhs3 = axis.product (%core : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs4 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs4 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 1>)
  %rep4 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x4 = axis.factor %rep4 : !distributed.replication_axis<2> <2, 1>
  %lhs5 = axis.product (%x4 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs5 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4, %lhs5 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4, %rhs5 : [!axis.factor_group<32>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<32>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<64> to tensor<32xf32> on %meshp : !axis.factor_group<64> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<32xf32>> -> tensor<32xf32>
}

// -----

// A gather over a linked row pair by the whole column ring runs as it is: its
// two steps are one all_gather over the product group.
// CHECK-LABEL: module @negative_gather_trn2_row_pair_by_column
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12, 16, 20, 24, 28], [1, 5, 9, 13, 17, 21, 25, 29],
// CHECK-NOT: stablehlo.all_gather
// CHECK-NOT: stablehlo.dynamic_slice
module @negative_gather_trn2_row_pair_by_column {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 16> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 16> <2, 1>
  %col = axis.factor %p1 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %core = axis.factor %p2 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<64xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 1>, %col : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %core : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 1>, %col : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<64xf32>, 0> <64, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<64xf32>, 0>, 64, 1>)
  %lhs1 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 2>)
  %rhs1 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 2>)
  %lhs2 = axis.product (%core : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %rhs2 = axis.product (%core : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs3 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 1>)
  %rep4 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %x4 = axis.factor %rep4 : !distributed.replication_axis<4> <4, 1>
  %lhs4 = axis.product (%x4 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %rhs4 = axis.product (%col : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<64>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<4>] [!axis.factor_group<64>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<4>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<64> to tensor<64xf32> on %meshp : !axis.factor_group<64> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<64xf32>> -> tensor<64xf32>
}

// -----

// With multi_axis_groups = false the same gather is one all_gather per axis.
// CHECK-LABEL: module @gather_trn2_row_pair_by_column_single_axis_groups
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16], [1, 17],
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13],
// CHECK-NOT: stablehlo.dynamic_slice
module @gather_trn2_row_pair_by_column_single_axis_groups {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "switch"], collective_groups = {multi_axis_groups = false}}
  func.func @main() { return }
  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 16> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 16> <2, 1>
  %col = axis.factor %p1 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %core = axis.factor %p2 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<64xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 1>, %col : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %core : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 1>, %col : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<64xf32>, 0> <64, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<64xf32>, 0>, 64, 1>)
  %lhs1 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 2>)
  %rhs1 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 2>)
  %lhs2 = axis.product (%core : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %rhs2 = axis.product (%core : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs3 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 16>, 2, 1>)
  %rep4 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %x4 = axis.factor %rep4 : !distributed.replication_axis<4> <4, 1>
  %lhs4 = axis.product (%x4 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %rhs4 = axis.product (%col : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<64>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<4>] [!axis.factor_group<64>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<4>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<64> to tensor<64xf32> on %meshp : !axis.factor_group<64> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<64xf32>> -> tensor<64xf32>
}

// -----

// A permute swapping the row and column pair digits of a 4x4 torus: three
// all-to-alls through a scratch split of the payload, over the row pair, the
// column pair and the row pair.
// CHECK-LABEL: module @permute_swap_row_and_column_pairs
// CHECK-NOT: stablehlo.collective_permute
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %{{.*}} : (tensor<8xf32>) -> tensor<2x4xf32>
// CHECK: %[[ROW:.*]] = "stablehlo.all_to_all"(%[[SPLIT]])
// CHECK-SAME: concat_dimension = 0
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4], [1, 5],
// CHECK-SAME: split_count = 2 : i64, split_dimension = 0
// CHECK: %[[COLUMN:.*]] = "stablehlo.all_to_all"(%[[ROW]])
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1], [2, 3],
// CHECK: "stablehlo.all_to_all"(%[[COLUMN]])
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4], [1, 5],
// CHECK-NOT: stablehlo.collective_permute
module @permute_swap_row_and_column_pairs {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %chi = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %clo = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %lhs1 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %rhs1 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %lhs2 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs2 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %lhs3 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %rhs3 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %lhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<16> to tensor<8xf32> on %meshp : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// A permute between linked rows stays one collective_permute.
// CHECK-LABEL: module @negative_permute_swap_within_row_ring
// CHECK: "stablehlo.collective_permute"
// CHECK-NOT: stablehlo.all_to_all
module @negative_permute_swap_within_row_ring {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %chi = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %clo = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %lhs1 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %rhs1 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %lhs2 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %rhs2 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %lhs3 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs3 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %lhs4 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs4 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<16> to tensor<8xf32> on %meshp : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// A payload of 7 elements is padded to a multiple of the digits' extent for
// the scratch split, and cut back afterwards.
// CHECK-LABEL: module @permute_swap_padded
// CHECK: stablehlo.pad %{{.*}}, low = [0], high = [1], interior = [0] : (tensor<7xf32>, tensor<f32>) -> tensor<8xf32>
// CHECK-COUNT-3: "stablehlo.all_to_all"
// CHECK: stablehlo.slice %{{.*}} [0:7] : (tensor<8xf32>) -> tensor<7xf32>
module @permute_swap_padded {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %chi = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %clo = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<7xf32> 0
  %to0 = axis.getaxis tensor<7xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<7xf32>, 0> <7, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<7xf32>, 0>, 7, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<7xf32>, 0> <7, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<7xf32>, 0>, 7, 1>)
  %lhs1 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %rhs1 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %lhs2 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs2 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %lhs3 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %rhs3 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %lhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<7>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<7>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<7xf32>
  %h = distributed.Collective %in : tensor<7xf32> on %meshp : !axis.factor_group<16> to tensor<7xf32> on %meshp : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<7xf32>> -> tensor<7xf32>
}

// -----

// One permute step holding two cycles, a swap of extent-2 digits on two rings
// and one of extent-4 digits of a ring and a switch axis: each cycle's
// exchanges read the scratch digit at its own extent.
// CHECK-LABEL: module @permute_two_cycles_of_different_extents
// CHECK-COUNT-3: "stablehlo.all_to_all"{{.*}} : (tensor<2x4xi32>) -> tensor<2x4xi32>
// CHECK: stablehlo.reshape %{{.*}} : (tensor<2x4xi32>) -> tensor<4x2xi32>
// CHECK-COUNT-3: "stablehlo.all_to_all"{{.*}} : (tensor<4x2xi32>) -> tensor<4x2xi32>
// CHECK-NOT: stablehlo.collective_permute
module @permute_two_cycles_of_different_extents {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 32>, !distributed.physical_comm_axis<2, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring", "ring", "switch"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1, %p2, %p3 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 32>, !distributed.physical_comm_axis<2, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 32> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 32> <2, 1>
  %col = axis.factor %p1 : !distributed.physical_comm_axis<2, 16> <2, 1>
  %x = axis.factor %p2 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %y = axis.factor %p3 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %ti0 = axis.getaxis tensor<8xi32> 0
  %to0 = axis.getaxis tensor<8xi32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 32>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 32>, 2, 1>, %col : !axis.axis_factor<!distributed.physical_comm_axis<2, 16>, 2, 1>, %x : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %y : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi32>, 0> <8, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xi32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<8xi32>, 0> <8, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<8xi32>, 0>, 8, 1>)
  %lhs1 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 32>, 2, 1>)
  %rhs1 = axis.product (%col : !axis.axis_factor<!distributed.physical_comm_axis<2, 16>, 2, 1>)
  %lhs2 = axis.product (%col : !axis.axis_factor<!distributed.physical_comm_axis<2, 16>, 2, 1>)
  %rhs2 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 32>, 2, 1>)
  %lhs3 = axis.product (%x : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %rhs3 = axis.product (%y : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %lhs4 = axis.product (%y : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %rhs4 = axis.product (%x : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %lhs5 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 32>, 2, 2>)
  %rhs5 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 32>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4, %lhs5 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4, %rhs5 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xi32>
  %h = distributed.Collective %in : tensor<8xi32> on %meshp : !axis.factor_group<128> to tensor<8xi32> on %meshp : !axis.factor_group<128> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xi32>> -> tensor<8xi32>
}

// -----

// A complex payload is padded with its own first element.
// CHECK-LABEL: module @permute_swap_padded_complex
// CHECK: %[[FIRST:.*]] = stablehlo.slice %[[FLAT:[^ ]*]] [0:1]
// CHECK: %[[VALUE:.*]] = stablehlo.reshape %[[FIRST]] : (tensor<1xcomplex<f32>>) -> tensor<complex<f32>>
// CHECK: stablehlo.pad %[[FLAT]], %[[VALUE]], low = [0], high = [1], interior = [0]
module @permute_swap_padded_complex {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %chi = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %clo = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<3xcomplex<f32>> 0
  %to0 = axis.getaxis tensor<3xcomplex<f32>> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<3xcomplex<f32>>, 0> <3, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<3xcomplex<f32>>, 0>, 3, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<3xcomplex<f32>>, 0> <3, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<3xcomplex<f32>>, 0>, 3, 1>)
  %lhs1 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %rhs1 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %lhs2 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs2 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %lhs3 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %rhs3 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %lhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<3>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<3>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<3xcomplex<f32>>
  %h = distributed.Collective %in : tensor<3xcomplex<f32>> on %meshp : !axis.factor_group<16> to tensor<3xcomplex<f32>> on %meshp : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<3xcomplex<f32>>> -> tensor<3xcomplex<f32>>
}
