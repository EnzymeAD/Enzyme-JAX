// RUN: enzymexlamlir-opt %s --canonicalize-axis-maps --canonicalize | FileCheck %s

// Each axis.map below is used as a distributed.Collective's own mapping, both
// to give --canonicalize a real (non-Pure) consumer to keep it from folding
// the whole chain away, and because that's exactly how these values get used
// in practice.

// CHECK-LABEL: module @map_6_to_2_3
// CHECK: %[[L0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 2, 3>)
// CHECK: %[[L1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 3, 1>)
// CHECK: %[[R0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 2, 3>)
// CHECK: %[[R1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 3, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[L0]], %[[L1]] to %[[R0]], %[[R1]] : [!axis.factor_group<2>, !axis.factor_group<3>] [!axis.factor_group<2>, !axis.factor_group<3>]
// CHECK: maps %[[MAP]] : !axis.map
module @map_6_to_2_3 {
  func.func @main() {
    return
  }
  %axis = axis.getaxis tensor<6xf32> 0

  %l0 = axis.factor %axis : !axis.shape_axis<tensor<6xf32>, 0> <6, 1>
  %lhs = axis.product (%l0 : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 6, 1>)

  %r0 = axis.factor %axis : !axis.shape_axis<tensor<6xf32>, 0> <2, 3>
  %r1 = axis.factor %axis : !axis.shape_axis<tensor<6xf32>, 0> <3, 1>
  %rhs = axis.product (%r0 : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 2, 3>, %r1 : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 3, 1>)

  %m = axis.map %lhs to %rhs : [!axis.factor_group<6>] [!axis.factor_group<6>]

  %mesh_empty = axis.product ()
  %input = tensor.empty() : tensor<6xf32>
  %h = distributed.Collective %input : tensor<6xf32> on %mesh_empty : !axis.factor_group<1> to tensor<6xf32> on %mesh_empty : !axis.factor_group<1> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<6xf32>> -> tensor<6xf32>
}

// -----

// CHECK-LABEL: module @map_8_4_to_4_8
// CHECK: %[[L0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 4, 8>)
// CHECK: %[[L1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 2, 4>)
// CHECK: %[[L2:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 4, 1>)
// CHECK: %[[R0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 4, 8>)
// CHECK: %[[R1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 2, 4>)
// CHECK: %[[R2:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 4, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[L0]], %[[L1]], %[[L2]] to %[[R0]], %[[R1]], %[[R2]] : [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<4>] [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<4>]
// CHECK: maps %[[MAP]] : !axis.map
module @map_8_4_to_4_8 {
  func.func @main() {
    return
  }
  %axis = axis.getaxis tensor<32xf32> 0

  %l0 = axis.factor %axis : !axis.shape_axis<tensor<32xf32>, 0> <8, 4>
  %l1 = axis.factor %axis : !axis.shape_axis<tensor<32xf32>, 0> <4, 1>
  %lhs = axis.product (%l0 : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 8, 4>, %l1 : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 4, 1>)

  %r0 = axis.factor %axis : !axis.shape_axis<tensor<32xf32>, 0> <4, 8>
  %r1 = axis.factor %axis : !axis.shape_axis<tensor<32xf32>, 0> <8, 1>
  %rhs = axis.product (%r0 : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 4, 8>, %r1 : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 8, 1>)

  %m = axis.map %lhs to %rhs : [!axis.factor_group<32>] [!axis.factor_group<32>]

  %mesh_empty = axis.product ()
  %input = tensor.empty() : tensor<32xf32>
  %h = distributed.Collective %input : tensor<32xf32> on %mesh_empty : !axis.factor_group<1> to tensor<32xf32> on %mesh_empty : !axis.factor_group<1> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<32xf32>> -> tensor<32xf32>
}

// -----

// CHECK-LABEL: module @map_6_to_6
// CHECK: %[[L0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 6, 1>)
// CHECK: %[[R0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 6, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[L0]] to %[[R0]] : [!axis.factor_group<6>] [!axis.factor_group<6>]
// CHECK: maps %[[MAP]] : !axis.map
module @map_6_to_6 {
  func.func @main() {
    return
  }
  %axis = axis.getaxis tensor<6xf32> 0

  %l0 = axis.factor %axis : !axis.shape_axis<tensor<6xf32>, 0> <6, 1>
  %lhs = axis.product (%l0 : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 6, 1>)

  %r0 = axis.factor %axis : !axis.shape_axis<tensor<6xf32>, 0> <6, 1>
  %rhs = axis.product (%r0 : !axis.axis_factor<!axis.shape_axis<tensor<6xf32>, 0>, 6, 1>)

  %m = axis.map %lhs to %rhs : [!axis.factor_group<6>] [!axis.factor_group<6>]

  %mesh_empty = axis.product ()
  %input = tensor.empty() : tensor<6xf32>
  %h = distributed.Collective %input : tensor<6xf32> on %mesh_empty : !axis.factor_group<1> to tensor<6xf32> on %mesh_empty : !axis.factor_group<1> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<6xf32>> -> tensor<6xf32>
}

// -----

// CHECK-LABEL: module @map_2_9_to_3_6
// CHECK: %[[L0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<18xf32>, 0>, 2, 9>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<18xf32>, 0>, 3, 3>)
// CHECK: %[[L1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<18xf32>, 0>, 3, 1>)
// CHECK: %[[R0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<18xf32>, 0>, 3, 6>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<18xf32>, 0>, 2, 3>)
// CHECK: %[[R1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<18xf32>, 0>, 3, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[L0]], %[[L1]] to %[[R0]], %[[R1]] : [!axis.factor_group<6>, !axis.factor_group<3>] [!axis.factor_group<6>, !axis.factor_group<3>]
// CHECK: maps %[[MAP]] : !axis.map
module @map_2_9_to_3_6 {
  func.func @main() {
    return
  }
  %axis = axis.getaxis tensor<18xf32> 0

  %l0 = axis.factor %axis : !axis.shape_axis<tensor<18xf32>, 0> <2, 9>
  %l1 = axis.factor %axis : !axis.shape_axis<tensor<18xf32>, 0> <9, 1>
  %lhs = axis.product (%l0 : !axis.axis_factor<!axis.shape_axis<tensor<18xf32>, 0>, 2, 9>, %l1 : !axis.axis_factor<!axis.shape_axis<tensor<18xf32>, 0>, 9, 1>)

  %r0 = axis.factor %axis : !axis.shape_axis<tensor<18xf32>, 0> <3, 6>
  %r1 = axis.factor %axis : !axis.shape_axis<tensor<18xf32>, 0> <6, 1>
  %rhs = axis.product (%r0 : !axis.axis_factor<!axis.shape_axis<tensor<18xf32>, 0>, 3, 6>, %r1 : !axis.axis_factor<!axis.shape_axis<tensor<18xf32>, 0>, 6, 1>)

  %m = axis.map %lhs to %rhs : [!axis.factor_group<18>] [!axis.factor_group<18>]

  %mesh_empty = axis.product ()
  %input = tensor.empty() : tensor<18xf32>
  %h = distributed.Collective %input : tensor<18xf32> on %mesh_empty : !axis.factor_group<1> to tensor<18xf32> on %mesh_empty : !axis.factor_group<1> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<18xf32>> -> tensor<18xf32>
}

// -----

// CHECK-LABEL: module @map_2_15_3_to_3_6_5
// CHECK: %[[L0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 2, 45>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 3, 15>)
// CHECK: %[[L1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 5, 3>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 3, 1>)
// CHECK: %[[R0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 3, 30>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 2, 15>)
// CHECK: %[[R1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 3, 5>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 5, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[L0]], %[[L1]] to %[[R0]], %[[R1]] : [!axis.factor_group<6>, !axis.factor_group<15>] [!axis.factor_group<6>, !axis.factor_group<15>]
// CHECK: maps %[[MAP]] : !axis.map
module @map_2_15_3_to_3_6_5 {
  func.func @main() {
    return
  }
  %axis = axis.getaxis tensor<90xf32> 0

  %l0 = axis.factor %axis : !axis.shape_axis<tensor<90xf32>, 0> <2, 45>
  %l1 = axis.factor %axis : !axis.shape_axis<tensor<90xf32>, 0> <15, 3>
  %l2 = axis.factor %axis : !axis.shape_axis<tensor<90xf32>, 0> <3, 1>
  %lhs = axis.product (%l0 : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 2, 45>, %l1 : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 15, 3>, %l2 : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 3, 1>)

  %r0 = axis.factor %axis : !axis.shape_axis<tensor<90xf32>, 0> <3, 30>
  %r1 = axis.factor %axis : !axis.shape_axis<tensor<90xf32>, 0> <6, 5>
  %r2 = axis.factor %axis : !axis.shape_axis<tensor<90xf32>, 0> <5, 1>
  %rhs = axis.product (%r0 : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 3, 30>, %r1 : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 6, 5>, %r2 : !axis.axis_factor<!axis.shape_axis<tensor<90xf32>, 0>, 5, 1>)

  %m = axis.map %lhs to %rhs : [!axis.factor_group<90>] [!axis.factor_group<90>]

  %mesh_empty = axis.product ()
  %input = tensor.empty() : tensor<90xf32>
  %h = distributed.Collective %input : tensor<90xf32> on %mesh_empty : !axis.factor_group<1> to tensor<90xf32> on %mesh_empty : !axis.factor_group<1> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<90xf32>> -> tensor<90xf32>
}

// -----

// CHECK-LABEL: module @map_2_3_4_to_3_2_4
// CHECK: %[[L0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 12>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 4>)
// CHECK: %[[L1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 4, 1>)
// CHECK: %[[R0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 8>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 4>)
// CHECK: %[[R1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 4, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[L0]], %[[L1]] to %[[R0]], %[[R1]] : [!axis.factor_group<6>, !axis.factor_group<4>] [!axis.factor_group<6>, !axis.factor_group<4>]
// CHECK: maps %[[MAP]] : !axis.map
module @map_2_3_4_to_3_2_4 {
  func.func @main() {
    return
  }
  %axis = axis.getaxis tensor<24xf32> 0

  %l0 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <2, 12>
  %l1 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <3, 4>
  %l2 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <4, 1>
  %lhs = axis.product (%l0 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 12>, %l1 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 4>, %l2 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 4, 1>)

  %r0 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <3, 8>
  %r1 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <2, 4>
  %r2 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <4, 1>
  %rhs = axis.product (%r0 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 8>, %r1 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 4>, %r2 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 4, 1>)

  %m = axis.map %lhs to %rhs : [!axis.factor_group<24>] [!axis.factor_group<24>]

  %mesh_empty = axis.product ()
  %input = tensor.empty() : tensor<24xf32>
  %h = distributed.Collective %input : tensor<24xf32> on %mesh_empty : !axis.factor_group<1> to tensor<24xf32> on %mesh_empty : !axis.factor_group<1> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<24xf32>> -> tensor<24xf32>
}

// -----

// CHECK-LABEL: module @map_2_3_5_to_5_3_2
// CHECK: %[[L0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 2, 15>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 3, 5>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 5, 1>)
// CHECK: %[[R0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 5, 6>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 3, 2>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 2, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[L0]] to %[[R0]] : [!axis.factor_group<30>] [!axis.factor_group<30>]
// CHECK: maps %[[MAP]] : !axis.map
module @map_2_3_5_to_5_3_2 {
  func.func @main() {
    return
  }
  %axis = axis.getaxis tensor<30xf32> 0

  %l0 = axis.factor %axis : !axis.shape_axis<tensor<30xf32>, 0> <2, 15>
  %l1 = axis.factor %axis : !axis.shape_axis<tensor<30xf32>, 0> <3, 5>
  %l2 = axis.factor %axis : !axis.shape_axis<tensor<30xf32>, 0> <5, 1>
  %lhs = axis.product (%l0 : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 2, 15>, %l1 : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 3, 5>, %l2 : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 5, 1>)

  %r0 = axis.factor %axis : !axis.shape_axis<tensor<30xf32>, 0> <5, 6>
  %r1 = axis.factor %axis : !axis.shape_axis<tensor<30xf32>, 0> <3, 2>
  %r2 = axis.factor %axis : !axis.shape_axis<tensor<30xf32>, 0> <2, 1>
  %rhs = axis.product (%r0 : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 5, 6>, %r1 : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 3, 2>, %r2 : !axis.axis_factor<!axis.shape_axis<tensor<30xf32>, 0>, 2, 1>)

  %m = axis.map %lhs to %rhs : [!axis.factor_group<30>] [!axis.factor_group<30>]

  %mesh_empty = axis.product ()
  %input = tensor.empty() : tensor<30xf32>
  %h = distributed.Collective %input : tensor<30xf32> on %mesh_empty : !axis.factor_group<1> to tensor<30xf32> on %mesh_empty : !axis.factor_group<1> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<30xf32>> -> tensor<30xf32>
}

// -----

// A rotation where the lhs runs out with a piece open: 2, then 3*4 against 2*2*3.
// CHECK-LABEL: module @map_2_3_4_to_4_2_3
// CHECK: %[[L0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 12>)
// CHECK: %[[L1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 4>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 4, 1>)
// CHECK: %[[R0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 12>)
// CHECK: %[[R1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 6>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 3>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[L0]], %[[L1]] to %[[R0]], %[[R1]] : [!axis.factor_group<2>, !axis.factor_group<12>] [!axis.factor_group<2>, !axis.factor_group<12>]
// CHECK: maps %[[MAP]] : !axis.map
module @map_2_3_4_to_4_2_3 {
  func.func @main() {
    return
  }
  %axis = axis.getaxis tensor<24xf32> 0

  %l0 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <2, 12>
  %l1 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <3, 4>
  %l2 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <4, 1>
  %lhs = axis.product (%l0 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 12>, %l1 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 4>, %l2 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 4, 1>)

  %r0 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <4, 6>
  %r1 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <2, 3>
  %r2 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <3, 1>
  %rhs = axis.product (%r0 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 4, 6>, %r1 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 3>, %r2 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 1>)

  %m = axis.map %lhs to %rhs : [!axis.factor_group<24>] [!axis.factor_group<24>]

  %mesh_empty = axis.product ()
  %input = tensor.empty() : tensor<24xf32>
  %h = distributed.Collective %input : tensor<24xf32> on %mesh_empty : !axis.factor_group<1> to tensor<24xf32> on %mesh_empty : !axis.factor_group<1> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<24xf32>> -> tensor<24xf32>
}

// -----

// The rhs runs out with a piece open and the lhs needs two more factors to close it.
// CHECK-LABEL: module @map_2_2_2_3_to_3_8
// CHECK: %[[L0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 12>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 6>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 3>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 1>)
// CHECK: %[[R0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 8>, {{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 8, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[L0]] to %[[R0]] : [!axis.factor_group<24>] [!axis.factor_group<24>]
// CHECK: maps %[[MAP]] : !axis.map
module @map_2_2_2_3_to_3_8 {
  func.func @main() {
    return
  }
  %axis = axis.getaxis tensor<24xf32> 0

  %l0 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <2, 12>
  %l1 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <2, 6>
  %l2 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <2, 3>
  %l3 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <3, 1>
  %lhs = axis.product (%l0 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 12>, %l1 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 6>, %l2 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 2, 3>, %l3 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 1>)

  %r0 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <3, 8>
  %r1 = axis.factor %axis : !axis.shape_axis<tensor<24xf32>, 0> <8, 1>
  %rhs = axis.product (%r0 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 3, 8>, %r1 : !axis.axis_factor<!axis.shape_axis<tensor<24xf32>, 0>, 8, 1>)

  %m = axis.map %lhs to %rhs : [!axis.factor_group<24>] [!axis.factor_group<24>]

  %mesh_empty = axis.product ()
  %input = tensor.empty() : tensor<24xf32>
  %h = distributed.Collective %input : tensor<24xf32> on %mesh_empty : !axis.factor_group<1> to tensor<24xf32> on %mesh_empty : !axis.factor_group<1> reduces () maps %m : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<24xf32>> -> tensor<24xf32>
}

// -----

// The 6-device axis M on both sides of a pair, [M6, a2, b4] -> [c2, d4, M6].
// The map is split into its greedy pieces, 2 | 24. Minimal units (2 | 12 | 2)
// would cut M at stride 3 on the lhs and at stride 2 on the rhs, which don't
// nest.
// CHECK-LABEL: module @map_shared_axis_greedy
// CHECK: %[[L0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!distributed.physical_comm_axis<6, 1>, 2, 3>)
// CHECK: %[[L1:.*]] = axis.product ({{.*}} : !axis.axis_factor<!distributed.physical_comm_axis<6, 1>, 3, 1>, {{.*}}, {{.*}})
// CHECK: %[[R0:.*]] = axis.product ({{.*}} : !axis.axis_factor<!axis.shape_axis<tensor<4x2xf32>, 1>, 2, 1>)
// CHECK: %[[R1:.*]] = axis.product ({{.*}}, {{.*}} : !axis.axis_factor<!distributed.physical_comm_axis<6, 1>, 6, 1>)
// CHECK: %[[MAP:.*]] = axis.map %[[L0]], %[[L1]] to %[[R0]], %[[R1]] : [!axis.factor_group<2>, !axis.factor_group<24>] [!axis.factor_group<2>, !axis.factor_group<24>]
// CHECK: maps %[[MAP]] : !axis.map
module @map_shared_axis_greedy {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<6, 1>]
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<6, 1>
  %p6 = axis.factor %p : !distributed.physical_comm_axis<6, 1> <6, 1>
  %mesh = axis.product (%p6 : !axis.axis_factor<!distributed.physical_comm_axis<6, 1>, 6, 1>)
  %in0 = axis.getaxis tensor<2x4xf32> 0
  %in1 = axis.getaxis tensor<2x4xf32> 1
  %a = axis.factor %in0 : !axis.shape_axis<tensor<2x4xf32>, 0> <2, 1>
  %b = axis.factor %in1 : !axis.shape_axis<tensor<2x4xf32>, 1> <4, 1>
  %lhs = axis.product (%p6 : !axis.axis_factor<!distributed.physical_comm_axis<6, 1>, 6, 1>, %a : !axis.axis_factor<!axis.shape_axis<tensor<2x4xf32>, 0>, 2, 1>, %b : !axis.axis_factor<!axis.shape_axis<tensor<2x4xf32>, 1>, 4, 1>)
  %out0 = axis.getaxis tensor<4x2xf32> 0
  %out1 = axis.getaxis tensor<4x2xf32> 1
  %d = axis.factor %out0 : !axis.shape_axis<tensor<4x2xf32>, 0> <4, 1>
  %c = axis.factor %out1 : !axis.shape_axis<tensor<4x2xf32>, 1> <2, 1>
  %rhs = axis.product (%c : !axis.axis_factor<!axis.shape_axis<tensor<4x2xf32>, 1>, 2, 1>, %d : !axis.axis_factor<!axis.shape_axis<tensor<4x2xf32>, 0>, 4, 1>, %p6 : !axis.axis_factor<!distributed.physical_comm_axis<6, 1>, 6, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<48>] [!axis.factor_group<48>]
  %local = tensor.empty() : tensor<2x4xf32>
  %h = distributed.Collective %local : tensor<2x4xf32> on %mesh : !axis.factor_group<6> to tensor<4x2xf32> on %mesh : !axis.factor_group<6> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4x2xf32>> -> tensor<4x2xf32>
}

// -----

// The pair [a3, M12] -> [b2, c2, d9] stays one indivisible 36. Its minimal
// units (12 | 3) would cut the 12-device axis M at stride 3, which doesn't nest
// with the cut at stride 4 that the collective's mesh group makes and the map
// doesn't show.
// CHECK-LABEL: module @map_mesh_cut_elsewhere_greedy
// CHECK: axis.map {{.*}} : [!axis.factor_group<36>, {{.*}}] [!axis.factor_group<36>, {{.*}}]
module @map_mesh_cut_elsewhere_greedy {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<12, 1>]
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<12, 1>
  %p12 = axis.factor %p : !distributed.physical_comm_axis<12, 1> <12, 1>
  %p3 = axis.factor %p : !distributed.physical_comm_axis<12, 1> <3, 4>
  %p4 = axis.factor %p : !distributed.physical_comm_axis<12, 1> <4, 1>
  %mesh = axis.product (%p3 : !axis.axis_factor<!distributed.physical_comm_axis<12, 1>, 3, 4>, %p4 : !axis.axis_factor<!distributed.physical_comm_axis<12, 1>, 4, 1>)
  %in0 = axis.getaxis tensor<3x12xf32> 0
  %in1 = axis.getaxis tensor<3x12xf32> 1
  %e = axis.factor %in1 : !axis.shape_axis<tensor<3x12xf32>, 1> <12, 1>
  %a = axis.factor %in0 : !axis.shape_axis<tensor<3x12xf32>, 0> <3, 1>
  %lhs = axis.product (%a : !axis.axis_factor<!axis.shape_axis<tensor<3x12xf32>, 0>, 3, 1>, %p12 : !axis.axis_factor<!distributed.physical_comm_axis<12, 1>, 12, 1>)
  %out0 = axis.getaxis tensor<2x2x9xf32> 0
  %out1 = axis.getaxis tensor<2x2x9xf32> 1
  %out2 = axis.getaxis tensor<2x2x9xf32> 2
  %b = axis.factor %out0 : !axis.shape_axis<tensor<2x2x9xf32>, 0> <2, 1>
  %c = axis.factor %out1 : !axis.shape_axis<tensor<2x2x9xf32>, 1> <2, 1>
  %d = axis.factor %out2 : !axis.shape_axis<tensor<2x2x9xf32>, 2> <9, 1>
  %rhs = axis.product (%b : !axis.axis_factor<!axis.shape_axis<tensor<2x2x9xf32>, 0>, 2, 1>, %c : !axis.axis_factor<!axis.shape_axis<tensor<2x2x9xf32>, 1>, 2, 1>, %d : !axis.axis_factor<!axis.shape_axis<tensor<2x2x9xf32>, 2>, 9, 1>)
  %lhs1 = axis.product (%e : !axis.axis_factor<!axis.shape_axis<tensor<3x12xf32>, 1>, 12, 1>)
  %rhs1 = axis.product (%p12 : !axis.axis_factor<!distributed.physical_comm_axis<12, 1>, 12, 1>)
  %map = axis.map %lhs, %lhs1 to %rhs, %rhs1 : [!axis.factor_group<36>, !axis.factor_group<12>] [!axis.factor_group<36>, !axis.factor_group<12>]
  %local = tensor.empty() : tensor<3x12xf32>
  %h = distributed.Collective %local : tensor<3x12xf32> on %mesh : !axis.factor_group<12> to tensor<2x2x9xf32> on %mesh : !axis.factor_group<12> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2x2x9xf32>> -> tensor<2x2x9xf32>
}
