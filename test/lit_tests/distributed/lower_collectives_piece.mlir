// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-lower-collectives --verify-each %s | FileCheck %s

// A mesh digit of 2 swapped with a local digit of 3, (P2, L3) -> (L3, P2): the gathered 2x3 is reread as 3x2, and the device keeps the slice of the new minor digit at its own coordinate (the slice's offset operand is the second one, on dimension 1).
// CHECK-LABEL: module @indivisible_piece {
// CHECK: %[[GATHER:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 0 : i64{{.*}}: (tensor<1x3xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[RELABEL:.+]] = stablehlo.reshape %[[GATHER]] : (tensor<2x3xf32>) -> tensor<3x2xf32>
// CHECK: %[[OFFSET:.+]] = stablehlo.multiply
// CHECK: stablehlo.dynamic_slice %[[RELABEL]], {{[^,]+}}, %[[OFFSET]], sizes = [3, 1] {{.*}}: {{.*}} -> tensor<3x1xf32>
module @indivisible_piece {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 1>
  %p2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh = axis.product (%p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in0 = axis.getaxis tensor<3xf32> 0
  %in0_3 = axis.factor %in0 : !axis.shape_axis<tensor<3xf32>, 0> <3, 1>
  %lhs = axis.product (%p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %in0_3 : !axis.axis_factor<!axis.shape_axis<tensor<3xf32>, 0>, 3, 1>)
  %out0 = axis.getaxis tensor<3xf32> 0
  %out0_3 = axis.factor %out0 : !axis.shape_axis<tensor<3xf32>, 0> <3, 1>
  %rhs = axis.product (%out0_3 : !axis.axis_factor<!axis.shape_axis<tensor<3xf32>, 0>, 3, 1>, %p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<6>] [!axis.factor_group<6>]
  %local = tensor.empty() : tensor<3xf32>
  %h = distributed.Collective %local : tensor<3xf32> on %mesh : !axis.factor_group<2> to tensor<3xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<3xf32>> -> tensor<3xf32>
}

// -----

// A piece whose input digits sit in two input dimensions around an untouched 7 (2x7x5 -> 5x7x2, piece (L2, L5, P3) -> (P3, L5, L2)): after the gather the digits are not adjacent, so a transpose [0, 2, 3, 1] moves the 7 behind them, and the reshape reads 2x5x3 as 3x5x2, whose leading digit the device slices.
// CHECK-LABEL: module @piece_digits_in_two_dimensions {
// CHECK: %[[GATHER:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 3 : i64{{.*}}: (tensor<2x7x5x1xf32>) -> tensor<2x7x5x3xf32>
// CHECK-NEXT: %[[MOVED:.+]] = stablehlo.transpose %[[GATHER]], dims = [0, 2, 3, 1] : (tensor<2x7x5x3xf32>) -> tensor<2x5x3x7xf32>
// CHECK-NEXT: %[[RELABEL:.+]] = stablehlo.reshape %[[MOVED]] : (tensor<2x5x3x7xf32>) -> tensor<3x5x2x7xf32>
// CHECK: %[[OFFSET:.+]] = stablehlo.multiply
// CHECK: stablehlo.dynamic_slice %[[RELABEL]], %[[OFFSET]], {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, sizes = [1, 5, 2, 7] {{.*}}-> tensor<1x5x2x7xf32>
// CHECK: stablehlo.transpose {{.*}}, dims = [0, 2, 1] : (tensor<5x2x7xf32>) -> tensor<5x7x2xf32>
module @piece_digits_in_two_dimensions {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<3, 1>]
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<3, 1>
  %p3 = axis.factor %p : !distributed.physical_comm_axis<3, 1> <3, 1>
  %mesh = axis.product (%p3 : !axis.axis_factor<!distributed.physical_comm_axis<3, 1>, 3, 1>)
  %in0 = axis.getaxis tensor<2x7x5xf32> 0
  %in1 = axis.getaxis tensor<2x7x5xf32> 1
  %in2 = axis.getaxis tensor<2x7x5xf32> 2
  %in0_2 = axis.factor %in0 : !axis.shape_axis<tensor<2x7x5xf32>, 0> <2, 1>
  %in1_7 = axis.factor %in1 : !axis.shape_axis<tensor<2x7x5xf32>, 1> <7, 1>
  %in2_5 = axis.factor %in2 : !axis.shape_axis<tensor<2x7x5xf32>, 2> <5, 1>
  %out0 = axis.getaxis tensor<5x7x2xf32> 0
  %out1 = axis.getaxis tensor<5x7x2xf32> 1
  %out2 = axis.getaxis tensor<5x7x2xf32> 2
  %out0_5 = axis.factor %out0 : !axis.shape_axis<tensor<5x7x2xf32>, 0> <5, 1>
  %out1_7 = axis.factor %out1 : !axis.shape_axis<tensor<5x7x2xf32>, 1> <7, 1>
  %out2_2 = axis.factor %out2 : !axis.shape_axis<tensor<5x7x2xf32>, 2> <2, 1>
  %lhs0 = axis.product (%in0_2 : !axis.axis_factor<!axis.shape_axis<tensor<2x7x5xf32>, 0>, 2, 1>, %in2_5 : !axis.axis_factor<!axis.shape_axis<tensor<2x7x5xf32>, 2>, 5, 1>, %p3 : !axis.axis_factor<!distributed.physical_comm_axis<3, 1>, 3, 1>)
  %rhs0 = axis.product (%p3 : !axis.axis_factor<!distributed.physical_comm_axis<3, 1>, 3, 1>, %out0_5 : !axis.axis_factor<!axis.shape_axis<tensor<5x7x2xf32>, 0>, 5, 1>, %out2_2 : !axis.axis_factor<!axis.shape_axis<tensor<5x7x2xf32>, 2>, 2, 1>)
  %lhs1 = axis.product (%in1_7 : !axis.axis_factor<!axis.shape_axis<tensor<2x7x5xf32>, 1>, 7, 1>)
  %rhs1 = axis.product (%out1_7 : !axis.axis_factor<!axis.shape_axis<tensor<5x7x2xf32>, 1>, 7, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<30>, !axis.factor_group<7>] [!axis.factor_group<30>, !axis.factor_group<7>]
  %local = tensor.empty() : tensor<2x7x5xf32>
  %h = distributed.Collective %local : tensor<2x7x5xf32> on %mesh : !axis.factor_group<3> to tensor<5x7x2xf32> on %mesh : !axis.factor_group<3> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<5x7x2xf32>> -> tensor<5x7x2xf32>
}

// -----

// A mesh digit of 4 between local digits of 3 forms two indivisible pieces of
// 12, each followed by a shared minor 12 of the local digits.
// - The three mesh atoms share one 16-wide axis, so one all_gather over all 16
//   devices gathers them, split into the three digits.
// - Each digit is transposed to its position.
// - Each piece is relabeled once the digits that complete it are local: the
//   first from 4x3 as 3x2x2, the second from 3x2x2 as 4x3.
// - The slices follow on the new digits, as one dynamic_slice.
// CHECK-LABEL: module @piece_mesh_digit_between_local_digits {
// CHECK: %[[GATHERED:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 6 : i64{{.*}}replica_groups = dense<{{\[\[}}0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15{{\]\]}}>{{.*}}: (tensor<3x12x2x3x2x12x1xf32>) -> tensor<3x12x2x3x2x12x16xf32>
// CHECK-NEXT: %[[DIGITS:.+]] = stablehlo.reshape %[[GATHERED]] : (tensor<3x12x2x3x2x12x16xf32>) -> tensor<3x12x2x3x2x12x2x4x2xf32>
// CHECK: stablehlo.reshape {{.*}} -> tensor<2x3x2x2x12x2x3x2x12x2xf32>
// CHECK: %[[SECOND_RELABEL:.+]] = stablehlo.reshape {{.*}} -> tensor<2x3x2x2x12x2x4x3x12xf32>
// CHECK: stablehlo.dynamic_slice %[[SECOND_RELABEL]], {{.*}}sizes = [2, 3, 1, 2, 12, 1, 1, 3, 12]
// CHECK-NOT: stablehlo.dynamic_slice
module @piece_mesh_digit_between_local_digits {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<16, 1>]
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<16, 1>
  %a = axis.factor %p : !distributed.physical_comm_axis<16, 1> <2, 8>
  %b = axis.factor %p : !distributed.physical_comm_axis<16, 1> <4, 2>
  %c = axis.factor %p : !distributed.physical_comm_axis<16, 1> <2, 1>
  %mesh = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 8>, %b : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 4, 2>, %c : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 1>)

  %in0 = axis.getaxis tensor<36x144xf32> 0
  %in1 = axis.getaxis tensor<36x144xf32> 1
  %in0_36 = axis.factor %in0 : !axis.shape_axis<tensor<36x144xf32>, 0> <36, 1>
  %in1_2 = axis.factor %in1 : !axis.shape_axis<tensor<36x144xf32>, 1> <2, 72>
  %in1_3 = axis.factor %in1 : !axis.shape_axis<tensor<36x144xf32>, 1> <3, 24>
  %in1_24 = axis.factor %in1 : !axis.shape_axis<tensor<36x144xf32>, 1> <24, 1>

  %out0 = axis.getaxis tensor<144x36xf32> 0
  %out1 = axis.getaxis tensor<144x36xf32> 1
  %out0_2 = axis.factor %out0 : !axis.shape_axis<tensor<144x36xf32>, 0> <2, 72>
  %out0_3 = axis.factor %out0 : !axis.shape_axis<tensor<144x36xf32>, 0> <3, 24>
  %out0_24 = axis.factor %out0 : !axis.shape_axis<tensor<144x36xf32>, 0> <24, 1>
  %out1_36 = axis.factor %out1 : !axis.shape_axis<tensor<144x36xf32>, 1> <36, 1>

  %lhs0 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 8>)
  %rhs0 = axis.product (%out0_2 : !axis.axis_factor<!axis.shape_axis<tensor<144x36xf32>, 0>, 2, 72>)
  %lhs1 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 4, 2>, %in0_36 : !axis.axis_factor<!axis.shape_axis<tensor<36x144xf32>, 0>, 36, 1>)
  %rhs1 = axis.product (%out0_3 : !axis.axis_factor<!axis.shape_axis<tensor<144x36xf32>, 0>, 3, 24>, %c : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 1>, %out0_24 : !axis.axis_factor<!axis.shape_axis<tensor<144x36xf32>, 0>, 24, 1>)
  %lhs2 = axis.product (%in1_2 : !axis.axis_factor<!axis.shape_axis<tensor<36x144xf32>, 1>, 2, 72>)
  %rhs2 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 8>)
  %lhs3 = axis.product (%in1_3 : !axis.axis_factor<!axis.shape_axis<tensor<36x144xf32>, 1>, 3, 24>, %c : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 1>, %in1_24 : !axis.axis_factor<!axis.shape_axis<tensor<36x144xf32>, 1>, 24, 1>)
  %rhs3 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 4, 2>, %out1_36 : !axis.axis_factor<!axis.shape_axis<tensor<144x36xf32>, 1>, 36, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<2>, !axis.factor_group<144>, !axis.factor_group<2>, !axis.factor_group<144>] [!axis.factor_group<2>, !axis.factor_group<144>, !axis.factor_group<2>, !axis.factor_group<144>]

  %local = tensor.empty() : tensor<36x144xf32>
  %h = distributed.Collective %local : tensor<36x144xf32> on %mesh : !axis.factor_group<16> to tensor<144x36xf32> on %mesh : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<144x36xf32>> -> tensor<144x36xf32>
}

// -----

// A piece of two mesh digits only, (P3, P2) -> (P2, P3): both are gathered and relabeled (2x3x2 as 2x2x3), then sliced back by one dynamic_slice.
// CHECK-LABEL: module @mesh_only_piece {
// CHECK: "stablehlo.all_gather"({{.*}}all_gather_dim = 1 : i64
// CHECK: %[[GATHER:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 2 : i64
// CHECK-NEXT: stablehlo.reshape %[[GATHER]] : (tensor<2x3x2xf32>) -> tensor<2x2x3xf32>
// CHECK: stablehlo.dynamic_slice {{.*}}sizes = [2, 1, 1]
// CHECK-NOT: stablehlo.dynamic_slice
module @mesh_only_piece {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<3, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func @main() { return }
  %ax:2 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<3, 2>, !distributed.physical_comm_axis<2, 1>
  %a = axis.factor %ax#0 : !distributed.physical_comm_axis<3, 2> <3, 1>
  %b = axis.factor %ax#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<3, 2>, 3, 1>, %b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in0 = axis.getaxis tensor<2xf32> 0
  %in0_2 = axis.factor %in0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %lhs = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<3, 2>, 3, 1>, %b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %in0_2 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %out0 = axis.getaxis tensor<2xf32> 0
  %out0_2 = axis.factor %out0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %a : !axis.axis_factor<!distributed.physical_comm_axis<3, 2>, 3, 1>, %out0_2 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<12>] [!axis.factor_group<12>]
  %local = tensor.empty() : tensor<2xf32>
  %h = distributed.Collective %local : tensor<2xf32> on %mesh : !axis.factor_group<6> to tensor<2xf32> on %mesh : !axis.factor_group<6> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2xf32>> -> tensor<2xf32>
}

// -----

// A piece whose input digits are all local (2x7x5 -> 7x5x2, piece (L2, L5) -> (L5, P2)) is relabeled before the first step: a transpose [0, 2, 1] brings the non-adjacent digits together and the reshape reads 2x5 as 5x2. The gather and slice follow on the new digit, and a final transpose puts the output digits in order.
// CHECK-LABEL: module @piece_relabeled_before_first_step {
// CHECK: %[[INPUT:.+]] = tensor.empty() : tensor<2x7x5xf32>
// CHECK-NEXT: %[[MOVED:.+]] = stablehlo.transpose %[[INPUT]], dims = [0, 2, 1] : (tensor<2x7x5xf32>) -> tensor<2x5x7xf32>
// CHECK-NEXT: %[[RELABEL:.+]] = stablehlo.reshape %[[MOVED]] : (tensor<2x5x7xf32>) -> tensor<5x2x7xf32>
// CHECK: %[[GATHER:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 3 : i64{{.*}}: (tensor<5x2x7x1xf32>) -> tensor<5x2x7x2xf32>
// CHECK: %[[OFFSET:.+]] = stablehlo.multiply
// CHECK: %[[SLICE:.+]] = stablehlo.dynamic_slice %[[GATHER]], {{[^,]+}}, %[[OFFSET]], {{[^,]+}}, {{[^,]+}}, sizes = [5, 1, 7, 2] {{.*}}-> tensor<5x1x7x2xf32>
// CHECK: %[[KEPT:.+]] = stablehlo.reshape %[[SLICE]] : (tensor<5x1x7x2xf32>) -> tensor<5x7x2xf32>
// CHECK-NEXT: stablehlo.transpose %[[KEPT]], dims = [1, 0, 2] : (tensor<5x7x2xf32>) -> tensor<7x5x2xf32>
module @piece_relabeled_before_first_step {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main() { return }
  %ax = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 1>
  %f1 = axis.factor %ax : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %gin0 = axis.getaxis tensor<2x7x5xf32> 0
  %f2 = axis.factor %gin0 : !axis.shape_axis<tensor<2x7x5xf32>, 0> <2, 1>
  %gin2 = axis.getaxis tensor<2x7x5xf32> 2
  %f3 = axis.factor %gin2 : !axis.shape_axis<tensor<2x7x5xf32>, 2> <5, 1>
  %l0 = axis.product (%f2 : !axis.axis_factor<!axis.shape_axis<tensor<2x7x5xf32>, 0>, 2, 1>, %f3 : !axis.axis_factor<!axis.shape_axis<tensor<2x7x5xf32>, 2>, 5, 1>)
  %gout1 = axis.getaxis tensor<7x5x2xf32> 1
  %f4 = axis.factor %gout1 : !axis.shape_axis<tensor<7x5x2xf32>, 1> <5, 1>
  %f5 = axis.factor %ax : !distributed.physical_comm_axis<2, 1> <2, 1>
  %r0 = axis.product (%f4 : !axis.axis_factor<!axis.shape_axis<tensor<7x5x2xf32>, 1>, 5, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f6 = axis.factor %ax : !distributed.physical_comm_axis<2, 1> <2, 1>
  %l1 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %gout2 = axis.getaxis tensor<7x5x2xf32> 2
  %f7 = axis.factor %gout2 : !axis.shape_axis<tensor<7x5x2xf32>, 2> <2, 1>
  %r1 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<7x5x2xf32>, 2>, 2, 1>)
  %gin1 = axis.getaxis tensor<2x7x5xf32> 1
  %f8 = axis.factor %gin1 : !axis.shape_axis<tensor<2x7x5xf32>, 1> <7, 1>
  %l2 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<2x7x5xf32>, 1>, 7, 1>)
  %gout0 = axis.getaxis tensor<7x5x2xf32> 0
  %f9 = axis.factor %gout0 : !axis.shape_axis<tensor<7x5x2xf32>, 0> <7, 1>
  %r2 = axis.product (%f9 : !axis.axis_factor<!axis.shape_axis<tensor<7x5x2xf32>, 0>, 7, 1>)
  %map = axis.map %l0, %l1, %l2 to %r0, %r1, %r2 : [!axis.factor_group<10>, !axis.factor_group<2>, !axis.factor_group<7>] [!axis.factor_group<10>, !axis.factor_group<2>, !axis.factor_group<7>]
  %local = tensor.empty() : tensor<2x7x5xf32>
  %h = distributed.Collective %local : tensor<2x7x5xf32> on %mesh : !axis.factor_group<2> to tensor<7x5x2xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<7x5x2xf32>> -> tensor<7x5x2xf32>
}

// -----

// A reduction whose peel is chosen (reduce-scatters on two mesh digits, then the closing gather) next to a piece (P3, L2) -> (L2, P3) whose input digits are part of its index until the relabel. The piece's digit of 2 comes first in local order and divides the peel's extent, but the peel shards the 1024 digit instead, since the relabel needs the piece's digit whole: the first reduce-scatter is on dimension 2 (1024 to 512), and the later gather of the piece's mesh digit is relabeled from 3x2 to 2x3 and sliced.
// CHECK-LABEL: module @peel_avoids_piece_digit {
// CHECK: %[[SCATTER:.+]] = "stablehlo.reduce_scatter"({{.*}}scatter_dimension = 2 : i64
// CHECK: }) {{.*}}: (tensor<2x2x1024xf32>) -> tensor<2x2x512xf32>
// CHECK: "stablehlo.reduce_scatter"(%[[SCATTER]]) {{.*}}scatter_dimension = 1 : i64
// CHECK: %[[GATHER:.+]] = "stablehlo.all_gather"({{.*}}all_gather_dim = 0 : i64{{.*}}: (tensor<1x2x512xf32>) -> tensor<3x2x512xf32>
// CHECK-NEXT: %[[RELABEL:.+]] = stablehlo.reshape %[[GATHER]] : (tensor<3x2x512xf32>) -> tensor<2x3x512xf32>
// CHECK: stablehlo.dynamic_slice %[[RELABEL]], {{.*}}sizes = [2, 1, 512] {{.*}}-> tensor<2x1x512xf32>
// CHECK: "stablehlo.all_gather"({{.*}}all_gather_dim = 1 : i64{{.*}}-> tensor<2x1024xf32>
module @peel_avoids_piece_digit {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 6>, !distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>] {axis_bandwidths = [4.0e0, 1.0e0, 1.0e0]}
  func.func @main() { return }
  %ax:3 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 6>, !distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>
  %f1 = axis.factor %ax#0 : !distributed.physical_comm_axis<2, 6> <2, 1>
  %f2 = axis.factor %ax#1 : !distributed.physical_comm_axis<2, 3> <2, 1>
  %f3 = axis.factor %ax#2 : !distributed.physical_comm_axis<3, 1> <3, 1>
  %mesh = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 6>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 3>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<3, 1>, 3, 1>)
  %f4 = axis.factor %ax#2 : !distributed.physical_comm_axis<3, 1> <3, 1>
  %gin0 = axis.getaxis tensor<2x2x1024xf32> 0
  %f5 = axis.factor %gin0 : !axis.shape_axis<tensor<2x2x1024xf32>, 0> <2, 1>
  %l0 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<3, 1>, 3, 1>, %f5 : !axis.axis_factor<!axis.shape_axis<tensor<2x2x1024xf32>, 0>, 2, 1>)
  %gout0 = axis.getaxis tensor<2x1024xf32> 0
  %f6 = axis.factor %gout0 : !axis.shape_axis<tensor<2x1024xf32>, 0> <2, 1>
  %f7 = axis.factor %ax#2 : !distributed.physical_comm_axis<3, 1> <3, 1>
  %r0 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<2x1024xf32>, 0>, 2, 1>, %f7 : !axis.axis_factor<!distributed.physical_comm_axis<3, 1>, 3, 1>)
  %gin1 = axis.getaxis tensor<2x2x1024xf32> 1
  %f8 = axis.factor %gin1 : !axis.shape_axis<tensor<2x2x1024xf32>, 1> <2, 1>
  %l1 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<2x2x1024xf32>, 1>, 2, 1>)
  %f9 = axis.factor %ax#1 : !distributed.physical_comm_axis<2, 3> <2, 1>
  %r1 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 3>, 2, 1>)
  %gin2 = axis.getaxis tensor<2x2x1024xf32> 2
  %f10 = axis.factor %gin2 : !axis.shape_axis<tensor<2x2x1024xf32>, 2> <1024, 1>
  %l2 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<2x2x1024xf32>, 2>, 1024, 1>)
  %gout1 = axis.getaxis tensor<2x1024xf32> 1
  %f11 = axis.factor %gout1 : !axis.shape_axis<tensor<2x1024xf32>, 1> <1024, 1>
  %r2 = axis.product (%f11 : !axis.axis_factor<!axis.shape_axis<tensor<2x1024xf32>, 1>, 1024, 1>)
  %rep = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f12 = axis.factor %rep : !distributed.replication_axis<2> <2, 1>
  %l3 = axis.product (%f12 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f13 = axis.factor %ax#0 : !distributed.physical_comm_axis<2, 6> <2, 1>
  %r3 = axis.product (%f13 : !axis.axis_factor<!distributed.physical_comm_axis<2, 6>, 2, 1>)
  %map = axis.map %l0, %l1, %l2, %l3 to %r0, %r1, %r2, %r3 : [!axis.factor_group<6>, !axis.factor_group<2>, !axis.factor_group<1024>, !axis.factor_group<2>] [!axis.factor_group<6>, !axis.factor_group<2>, !axis.factor_group<1024>, !axis.factor_group<2>]
  %local = tensor.empty() : tensor<2x2x1024xf32>
  %f14 = axis.factor %ax#0 : !distributed.physical_comm_axis<2, 6> <2, 1>
  %f15 = axis.factor %ax#1 : !distributed.physical_comm_axis<2, 3> <2, 1>
  %red = axis.product (%f14 : !axis.axis_factor<!distributed.physical_comm_axis<2, 6>, 2, 1>, %f15 : !axis.axis_factor<!distributed.physical_comm_axis<2, 3>, 2, 1>)
  %h = distributed.Collective %local : tensor<2x2x1024xf32> on %mesh : !axis.factor_group<12> to tensor<2x1024xf32> on %mesh : !axis.factor_group<12> reduces (%red : !axis.factor_group<4>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %r = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2x1024xf32>> -> tensor<2x1024xf32>
}

// -----

// Two pieces with all-local input sides share one tile (2x5x3x7 -> 5x7x2x3, pieces (L2, L5) -> (L5, P2) and (L3, L7) -> (L7, P3)): both relabel before the first step, each a reshape of adjacent dimensions (2x5 as 5x2, then 3x7 as 7x3), and the slices then take the pieces' mesh digits.
// CHECK-LABEL: module @two_pieces_relabeled_before_first_step {
// CHECK: %[[INPUT:.+]] = tensor.empty() : tensor<2x5x3x7xf32>
// CHECK-NEXT: %[[FIRST:.+]] = stablehlo.reshape %[[INPUT]] : (tensor<2x5x3x7xf32>) -> tensor<5x2x3x7xf32>
// CHECK-NEXT: %[[SECOND:.+]] = stablehlo.reshape %[[FIRST]] : (tensor<5x2x3x7xf32>) -> tensor<5x2x7x3xf32>
// CHECK: "stablehlo.all_gather"({{.*}}all_gather_dim = 3 : i64{{.*}}-> tensor<5x2x7x2x3xf32>
// CHECK: stablehlo.dynamic_slice {{.*}}sizes = [5, 1, 7, 2, 3]
// CHECK: "stablehlo.all_gather"({{.*}}all_gather_dim = 3 : i64{{.*}}-> tensor<5x7x2x3x3xf32>
// CHECK: stablehlo.dynamic_slice {{.*}}sizes = [5, 7, 2, 3, 1]
module @two_pieces_relabeled_before_first_step {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]
  func.func @main() { return }
  %ax:2 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>
  %f1 = axis.factor %ax#0 : !distributed.physical_comm_axis<2, 3> <2, 1>
  %f2 = axis.factor %ax#1 : !distributed.physical_comm_axis<3, 1> <3, 1>
  %mesh = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 3>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<3, 1>, 3, 1>)
  %gin0 = axis.getaxis tensor<2x5x3x7xf32> 0
  %f3 = axis.factor %gin0 : !axis.shape_axis<tensor<2x5x3x7xf32>, 0> <2, 1>
  %gin1 = axis.getaxis tensor<2x5x3x7xf32> 1
  %f4 = axis.factor %gin1 : !axis.shape_axis<tensor<2x5x3x7xf32>, 1> <5, 1>
  %l0 = axis.product (%f3 : !axis.axis_factor<!axis.shape_axis<tensor<2x5x3x7xf32>, 0>, 2, 1>, %f4 : !axis.axis_factor<!axis.shape_axis<tensor<2x5x3x7xf32>, 1>, 5, 1>)
  %gout0 = axis.getaxis tensor<5x7x2x3xf32> 0
  %f5 = axis.factor %gout0 : !axis.shape_axis<tensor<5x7x2x3xf32>, 0> <5, 1>
  %f6 = axis.factor %ax#0 : !distributed.physical_comm_axis<2, 3> <2, 1>
  %r0 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<5x7x2x3xf32>, 0>, 5, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 3>, 2, 1>)
  %gin2 = axis.getaxis tensor<2x5x3x7xf32> 2
  %f7 = axis.factor %gin2 : !axis.shape_axis<tensor<2x5x3x7xf32>, 2> <3, 1>
  %gin3 = axis.getaxis tensor<2x5x3x7xf32> 3
  %f8 = axis.factor %gin3 : !axis.shape_axis<tensor<2x5x3x7xf32>, 3> <7, 1>
  %l1 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<2x5x3x7xf32>, 2>, 3, 1>, %f8 : !axis.axis_factor<!axis.shape_axis<tensor<2x5x3x7xf32>, 3>, 7, 1>)
  %gout1 = axis.getaxis tensor<5x7x2x3xf32> 1
  %f9 = axis.factor %gout1 : !axis.shape_axis<tensor<5x7x2x3xf32>, 1> <7, 1>
  %f10 = axis.factor %ax#1 : !distributed.physical_comm_axis<3, 1> <3, 1>
  %r1 = axis.product (%f9 : !axis.axis_factor<!axis.shape_axis<tensor<5x7x2x3xf32>, 1>, 7, 1>, %f10 : !axis.axis_factor<!distributed.physical_comm_axis<3, 1>, 3, 1>)
  %f11 = axis.factor %ax#0 : !distributed.physical_comm_axis<2, 3> <2, 1>
  %l2 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 3>, 2, 1>)
  %gout2 = axis.getaxis tensor<5x7x2x3xf32> 2
  %f12 = axis.factor %gout2 : !axis.shape_axis<tensor<5x7x2x3xf32>, 2> <2, 1>
  %r2 = axis.product (%f12 : !axis.axis_factor<!axis.shape_axis<tensor<5x7x2x3xf32>, 2>, 2, 1>)
  %f13 = axis.factor %ax#1 : !distributed.physical_comm_axis<3, 1> <3, 1>
  %l3 = axis.product (%f13 : !axis.axis_factor<!distributed.physical_comm_axis<3, 1>, 3, 1>)
  %gout3 = axis.getaxis tensor<5x7x2x3xf32> 3
  %f14 = axis.factor %gout3 : !axis.shape_axis<tensor<5x7x2x3xf32>, 3> <3, 1>
  %r3 = axis.product (%f14 : !axis.axis_factor<!axis.shape_axis<tensor<5x7x2x3xf32>, 3>, 3, 1>)
  %map = axis.map %l0, %l1, %l2, %l3 to %r0, %r1, %r2, %r3 : [!axis.factor_group<10>, !axis.factor_group<21>, !axis.factor_group<2>, !axis.factor_group<3>] [!axis.factor_group<10>, !axis.factor_group<21>, !axis.factor_group<2>, !axis.factor_group<3>]
  %local = tensor.empty() : tensor<2x5x3x7xf32>
  %h = distributed.Collective %local : tensor<2x5x3x7xf32> on %mesh : !axis.factor_group<6> to tensor<5x7x2x3xf32> on %mesh : !axis.factor_group<6> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<5x7x2x3xf32>> -> tensor<5x7x2x3xf32>
}
