// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-lower-collectives --verify-each %s | FileCheck %s

// Collectives whose decomposition has a step over several atoms of one physical
// axis (grouped steps, on by default): the step is one StableHLO collective whose
// replica groups cover the product of the atoms' extents. Every module here but
// @gather_three_atoms_cycled (one 8-device axis of three atoms) is on one
// 4-device axis of two atoms (stride 2, then stride 1).

// Two atoms of one axis are gathered by one all_gather over all four devices. The two digits land adjacent and in step order, ahead of the tile digit, so the gather grows dimension 0 in place and no transpose follows.
// CHECK-LABEL: module @gather_two_atoms {
// CHECK: %[[GATHERED:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 0 : i64{{.*}}replica_groups = dense<{{\[\[}}0, 1, 2, 3{{\]\]}}>{{.*}}: (tensor<1x2xf32>) -> tensor<4x2xf32>
// CHECK-NEXT: stablehlo.reshape %[[GATHERED]] : (tensor<4x2xf32>) -> tensor<8xf32>
// CHECK-NOT: stablehlo.transpose
// CHECK-NOT: distributed.Collective
module @gather_two_atoms {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<2xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %lhs0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>, %f7 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %f8 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %f9 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f9 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %rhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f11 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f11 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f12 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<2xf32>
  %h = distributed.Collective %in : tensor<2xf32> on %mesh_in : !axis.factor_group<4> to tensor<8xf32> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// The two gathered digits land adjacent and in step order between two tile digits, so the gather grows the middle dimension in place.
// CHECK-LABEL: module @gather_two_atoms_between_tile_digits {
// CHECK: %[[GATHERED:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 1 : i64{{.*}}replica_groups = dense<{{\[\[}}0, 1, 2, 3{{\]\]}}>{{.*}}: (tensor<2x1x2xf32>) -> tensor<2x4x2xf32>
// CHECK-NEXT: stablehlo.reshape %[[GATHERED]] : (tensor<2x4x2xf32>) -> tensor<16xf32>
// CHECK-NOT: stablehlo.transpose
// CHECK-NOT: distributed.Collective
module @gather_two_atoms_between_tile_digits {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<16xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <2, 2>
  %f7b = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <2, 1>
  %lhs0 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 2, 2>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>, %f7b : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 2, 1>)
  %f8 = axis.factor %to0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %f9 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f9 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %rhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f11 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f11 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f12 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<4> to tensor<16xf32> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16xf32>> -> tensor<16xf32>
}

// -----

// The two gathered digits land adjacent but in the reverse of step order (the minor atom's digit is major in the output), so the gather still grows dimension 0 in place, with the group's members listed in that output order and no transpose.
// CHECK-LABEL: module @gather_two_atoms_reversed {
// CHECK: %[[GATHERED:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 0 : i64{{.*}}replica_groups = dense<{{\[\[}}0, 2, 1, 3{{\]\]}}>{{.*}}: (tensor<1x2xf32>) -> tensor<4x2xf32>
// CHECK-NEXT: stablehlo.reshape %[[GATHERED]] : (tensor<4x2xf32>) -> tensor<8xf32>
// CHECK-NOT: stablehlo.transpose
// CHECK-NOT: distributed.Collective
module @gather_two_atoms_reversed {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<2xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %lhs0 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f7 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %f8 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %f9 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f9 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %rhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f11 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f11 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f12 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<2xf32>
  %h = distributed.Collective %in : tensor<2xf32> on %mesh_in : !axis.factor_group<4> to tensor<8xf32> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// Three gathered digits land adjacent but cycled from step order: the step takes the atoms in stride order 4, 2, 1 and the output holds their digits in stride order 1, 4, 2. Unlike a swap, a cycle is not its own inverse, so this checks the atoms are permuted in the right direction. The gather grows dimension 0 in place, with the group's members listed in output order and no transpose.
// CHECK-LABEL: module @gather_three_atoms_cycled {
// CHECK: %[[GATHERED:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 0 : i64{{.*}}replica_groups = dense<{{\[\[}}0, 2, 4, 6, 1, 3, 5, 7{{\]\]}}>{{.*}}: (tensor<1x2xf32>) -> tensor<8x2xf32>
// CHECK-NEXT: stablehlo.reshape %[[GATHERED]] : (tensor<8x2xf32>) -> tensor<16xf32>
// CHECK-NOT: stablehlo.transpose
// CHECK-NOT: distributed.Collective
module @gather_three_atoms_cycled {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 1>
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<2xf32> 0
  %to0 = axis.getaxis tensor<16xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %f8 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %f9 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %f10 = axis.factor %ti0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %lhs0 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %f9 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %f10 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %f11 = axis.factor %to0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %rhs0 = axis.product (%f11 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %f12 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f12 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f13 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %rhs1 = axis.product (%f13 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>)
  %f14 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f14 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f15 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %rhs2 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %f16 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%f16 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f17 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %rhs3 = axis.product (%f17 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<2xf32>
  %h = distributed.Collective %in : tensor<2xf32> on %mesh_in : !axis.factor_group<8> to tensor<16xf32> on %mesh_out : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16xf32>> -> tensor<16xf32>
}

// -----

// The tile digit sits between the two gathered digits in the output, so only the major gathered digit moves.
// CHECK-LABEL: module @gather_two_atoms_around_tile_digit {
// CHECK: %[[GATHERED:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 1 : i64{{.*}}: (tensor<2x1xf32>) -> tensor<2x4xf32>
// CHECK-NEXT: %[[DIGITS:.+]] = stablehlo.reshape %[[GATHERED]] : (tensor<2x4xf32>) -> tensor<2x2x2xf32>
// CHECK-NEXT: %[[MOVED:.+]] = stablehlo.transpose %[[DIGITS]], dims = [1, 0, 2]
// CHECK-NEXT: stablehlo.reshape %[[MOVED]] : (tensor<2x2x2xf32>) -> tensor<8xf32>
// CHECK-NOT: stablehlo.transpose
module @gather_two_atoms_around_tile_digit {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<2xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f6 = axis.factor %ti0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %lhs0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f6 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>, %f7 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f8 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %f9 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f9 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %rhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f11 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f11 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f12 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<2xf32>
  %h = distributed.Collective %in : tensor<2xf32> on %mesh_in : !axis.factor_group<4> to tensor<8xf32> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// One all_to_all over four devices: the two placed digits, with a kept digit between them, are made adjacent and merged into the split dimension, and the concat dimension holds the two gathered digits as one.
// CHECK-LABEL: module @all_to_all_two_atoms {
// CHECK: %[[DIGITS:.+]] = stablehlo.reshape {{.*}} : (tensor<8x1xf32>) -> tensor<2x2x2xf32>
// CHECK-NEXT: %[[ADJACENT:.+]] = stablehlo.transpose %[[DIGITS]], dims = [0, 2, 1]
// CHECK-NEXT: %[[MERGED:.+]] = stablehlo.reshape %[[ADJACENT]] : (tensor<2x2x2xf32>) -> tensor<4x2x1xf32>
// CHECK-NEXT: %[[EXCHANGED:.+]] = "stablehlo.all_to_all"(%[[MERGED]])
// CHECK-SAME: concat_dimension = 2
// CHECK-SAME: replica_groups = dense<{{\[\[}}0, 1, 2, 3{{\]\]}}>
// CHECK-SAME: split_count = 4
// CHECK-SAME: split_dimension = 0
// CHECK-SAME: : (tensor<4x2x1xf32>) -> tensor<1x2x4xf32>
// CHECK-NEXT: stablehlo.reshape %[[EXCHANGED]] : (tensor<1x2x4xf32>) -> tensor<2x2x2xf32>
// CHECK-NOT: distributed.Collective
module @all_to_all_two_atoms {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %ti0 = axis.getaxis tensor<8x1xf32> 0
  %ti1 = axis.getaxis tensor<8x1xf32> 1
  %to0 = axis.getaxis tensor<2x4xf32> 0
  %to1 = axis.getaxis tensor<2x4xf32> 1
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f5 = axis.factor %ti0 : !axis.shape_axis<tensor<8x1xf32>, 0> <8, 1>
  %lhs0 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<8x1xf32>, 0>, 8, 1>)
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f7 = axis.factor %to0 : !axis.shape_axis<tensor<2x4xf32>, 0> <2, 1>
  %f8 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs0 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f7 : !axis.axis_factor<!axis.shape_axis<tensor<2x4xf32>, 0>, 2, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f9 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %lhs1 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f11 = axis.factor %to1 : !axis.shape_axis<tensor<2x4xf32>, 1> <4, 1>
  %rhs1 = axis.product (%f11 : !axis.axis_factor<!axis.shape_axis<tensor<2x4xf32>, 1>, 4, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<8>, !axis.factor_group<4>] [!axis.factor_group<8>, !axis.factor_group<4>]
  %in = tensor.empty() : tensor<8x1xf32>
  %h = distributed.Collective %in : tensor<8x1xf32> on %mesh_in : !axis.factor_group<4> to tensor<2x4xf32> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2x4xf32>> -> tensor<2x4xf32>
}

// -----

// One reduce_scatter over four devices: the two scattered digits are made adjacent and merged into the scatter dimension.
// CHECK-LABEL: module @reduce_scatter_two_atoms {
// CHECK: %[[DIGITS:.+]] = stablehlo.reshape {{.*}} : (tensor<8xf32>) -> tensor<2x2x2xf32>
// CHECK-NEXT: %[[ADJACENT:.+]] = stablehlo.transpose %[[DIGITS]], dims = [0, 2, 1]
// CHECK-NEXT: %[[MERGED:.+]] = stablehlo.reshape %[[ADJACENT]] : (tensor<2x2x2xf32>) -> tensor<4x2xf32>
// CHECK-NEXT: "stablehlo.reduce_scatter"(%[[MERGED]])
// CHECK-SAME: replica_groups = dense<{{\[\[}}0, 1, 2, 3{{\]\]}}>
// CHECK-SAME: scatter_dimension = 0
// CHECK:   stablehlo.maximum
// CHECK: }) : (tensor<4x2xf32>) -> tensor<1x2xf32>
// CHECK-NOT: distributed.Collective
module @reduce_scatter_two_atoms {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<2xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %red0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %f8 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f9 = axis.factor %to0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f9 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>, %f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0 to %rhs0 : [!axis.factor_group<8>] [!axis.factor_group<8>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %mesh_in : !axis.factor_group<4> to tensor<2xf32> on %mesh_out : !axis.factor_group<4> reduces (%red0 : !axis.factor_group<4>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.maximum %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2xf32>> -> tensor<2xf32>
}

// -----

// Two reduced atoms of one axis are one all_reduce over all four devices.
// CHECK-LABEL: module @all_reduce_two_atoms {
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{\[\[}}0, 1, 2, 3{{\]\]}}>
// CHECK-NOT: stablehlo.all_reduce
// CHECK-NOT: distributed.Collective
module @all_reduce_two_atoms {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %red0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f8 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f9 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f9 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %rhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f11 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f11 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f12 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<4> to tensor<4xf32> on %mesh_out : !axis.factor_group<4> reduces (%red0 : !axis.factor_group<4>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}
