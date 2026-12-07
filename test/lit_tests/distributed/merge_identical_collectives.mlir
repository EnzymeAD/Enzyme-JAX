// RUN: enzymexlamlir-opt --split-input-file --distributed-merge-identical-collectives %s | FileCheck %s

// Two identical collectives on one value, as two gathers of one table emit:
// the later one and its await go, and its reader reads the earlier await.
// CHECK-LABEL: module @merge_identical
// CHECK: %[[HANDLE:.*]] = distributed.Collective %[[INPUT:.*]] : tensor<1xf32>
// CHECK-NEXT: %[[VALUE:.*]] = distributed.Await %[[HANDLE]]
// CHECK-NOT: distributed.Collective
// CHECK-NOT: distributed.Await
// CHECK: stablehlo.add %[[VALUE]], %[[VALUE]]
module @merge_identical {
  %l = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f = axis.factor %l : !distributed.logical_mesh_axis<2><2, 1>
  %mesh = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %map = axis.map %mesh to %mesh : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %input = tensor.empty() : tensor<1xf32>
  %h0 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %h1 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %sum = stablehlo.add %v0, %v1 : tensor<1xf32>
}

// -----

// The earlier collective's await comes after the later one's: the later
// await is kept and awaits the earlier collective, so it dominates both
// readers.
// CHECK-LABEL: module @merge_await_order
// CHECK: %[[HANDLE:.*]] = distributed.Collective
// CHECK-NOT: distributed.Collective
// CHECK: %[[VALUE:.*]] = distributed.Await %[[HANDLE]]
// CHECK-NEXT: %[[NEGATED:.*]] = stablehlo.negate %[[VALUE]]
// CHECK-NOT: distributed.Await
// CHECK: stablehlo.add %[[VALUE]], %[[NEGATED]]
module @merge_await_order {
  %l = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f = axis.factor %l : !distributed.logical_mesh_axis<2><2, 1>
  %mesh = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %map = axis.map %mesh to %mesh : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %input = tensor.empty() : tensor<1xf32>
  %h0 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %h1 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %n = stablehlo.negate %v1 : tensor<1xf32>
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %sum = stablehlo.add %v0, %n : tensor<1xf32>
}

// -----

// Two identical chains: once the first collectives merge, the second ones
// read the same await and merge too.
// CHECK-LABEL: module @merge_chain
// CHECK: %[[FIRST:.*]] = distributed.Collective %[[INPUT:.*]] : tensor<1xf32>
// CHECK-NEXT: %[[FIRST_VALUE:.*]] = distributed.Await %[[FIRST]]
// CHECK-NEXT: %[[SECOND:.*]] = distributed.Collective %[[FIRST_VALUE]]
// CHECK-NEXT: %[[SECOND_VALUE:.*]] = distributed.Await %[[SECOND]]
// CHECK-NOT: distributed.Collective
// CHECK: stablehlo.add %[[SECOND_VALUE]], %[[SECOND_VALUE]]
module @merge_chain {
  %l = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f = axis.factor %l : !distributed.logical_mesh_axis<2><2, 1>
  %mesh = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %map = axis.map %mesh to %mesh : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %input = tensor.empty() : tensor<1xf32>
  %h0 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %h1 = distributed.Collective %v0 : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %h2 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v2 = distributed.Await %h2 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %h3 = distributed.Collective %v2 : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v3 = distributed.Await %h3 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %sum = stablehlo.add %v1, %v3 : tensor<1xf32>
}

// -----

// Meshes and mappings built twice from the physical mesh, which CSE leaves
// apart at module level, describe the same factors: the collectives merge.
// CHECK-LABEL: module @merge_rebuilt_metadata
// CHECK-COUNT-1: distributed.Collective
// CHECK-NOT: distributed.Collective
module @merge_rebuilt_metadata {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map0 = axis.map %mesh0 to %mesh0 : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f1 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map1 = axis.map %mesh1 to %mesh1 : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %input = tensor.empty() : tensor<1xf32>
  %h0 = distributed.Collective %input : tensor<1xf32> on %mesh0 : !axis.factor_group<2> to tensor<1xf32> on %mesh0 : !axis.factor_group<2> reduces () maps %map0 : !axis.map
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %h1 = distributed.Collective %input : tensor<1xf32> on %mesh1 : !axis.factor_group<2> to tensor<1xf32> on %mesh1 : !axis.factor_group<2> reduces () maps %map1 : !axis.map
  %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
}

// -----

// Two reductions with equivalent bodies merge; a discardable attribute, such
// as the search's order tag, doesn't keep them apart.
// CHECK-LABEL: module @merge_same_reduction
// CHECK-COUNT-1: distributed.Collective
// CHECK-NOT: distributed.Collective
module @merge_same_reduction {
  %l0 = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %l1 = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %lf0 = axis.factor %l0 : !distributed.logical_mesh_axis<2> <2, 1>
  %lf1 = axis.factor %l1 : !distributed.logical_mesh_axis<2> <2, 1>
  %ta = axis.getaxis tensor<8xf32> 0
  %ta_out = axis.getaxis tensor<4xf32> 0
  %tf_out = axis.factor %ta_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %tf_to_mesh = axis.factor %ta : !axis.shape_axis<tensor<8xf32>, 0> <4, 2>
  %tf_remain = axis.factor %ta : !axis.shape_axis<tensor<8xf32>, 0> <2, 1>
  %mesh = axis.product (%lf0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %lf1 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %reduction = axis.product (%lf1 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %lhs_group_1 = axis.product (%tf_to_mesh : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 4, 2>)
  %lhs_group_2 = axis.product (%lf0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %tf_remain : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 2, 1>)
  %rhs_group_2 = axis.product (%tf_out : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %mapping = axis.map %lhs_group_1, %lhs_group_2 to %mesh, %rhs_group_2 : [!axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<4>, !axis.factor_group<4>]
  %input = tensor.empty() : tensor<8xf32>
  %h0 = distributed.Collective %input : tensor<8xf32> on %mesh : !axis.factor_group<4> to tensor<4xf32> on %mesh : !axis.factor_group<4> reduces (%reduction : !axis.factor_group<2>) maps %mapping : !axis.map {
  ^bb0(%lhs: f32, %rhs: f32):
    %sum = arith.addf %lhs, %rhs : f32
    distributed.DistributedYield (%sum : f32)
  }
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
  %h1 = distributed.Collective %input : tensor<8xf32> on %mesh : !axis.factor_group<4> to tensor<4xf32> on %mesh : !axis.factor_group<4> reduces (%reduction : !axis.factor_group<2>) maps %mapping : !axis.map {
  ^bb0(%a: f32, %b: f32):
    %sum = arith.addf %a, %b : f32
    distributed.DistributedYield (%sum : f32)
  } {distributed.order = 7 : i64}
  %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// Different reduction bodies (a sum and a maximum) move different data.
// CHECK-LABEL: module @negative_different_reduction
// CHECK-COUNT-2: distributed.Collective
module @negative_different_reduction {
  %l0 = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %l1 = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %lf0 = axis.factor %l0 : !distributed.logical_mesh_axis<2> <2, 1>
  %lf1 = axis.factor %l1 : !distributed.logical_mesh_axis<2> <2, 1>
  %ta = axis.getaxis tensor<8xf32> 0
  %ta_out = axis.getaxis tensor<4xf32> 0
  %tf_out = axis.factor %ta_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %tf_to_mesh = axis.factor %ta : !axis.shape_axis<tensor<8xf32>, 0> <4, 2>
  %tf_remain = axis.factor %ta : !axis.shape_axis<tensor<8xf32>, 0> <2, 1>
  %mesh = axis.product (%lf0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %lf1 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %reduction = axis.product (%lf1 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %lhs_group_1 = axis.product (%tf_to_mesh : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 4, 2>)
  %lhs_group_2 = axis.product (%lf0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %tf_remain : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 2, 1>)
  %rhs_group_2 = axis.product (%tf_out : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %mapping = axis.map %lhs_group_1, %lhs_group_2 to %mesh, %rhs_group_2 : [!axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<4>, !axis.factor_group<4>]
  %input = tensor.empty() : tensor<8xf32>
  %h0 = distributed.Collective %input : tensor<8xf32> on %mesh : !axis.factor_group<4> to tensor<4xf32> on %mesh : !axis.factor_group<4> reduces (%reduction : !axis.factor_group<2>) maps %mapping : !axis.map {
  ^bb0(%lhs: f32, %rhs: f32):
    %sum = arith.addf %lhs, %rhs : f32
    distributed.DistributedYield (%sum : f32)
  }
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
  %h1 = distributed.Collective %input : tensor<8xf32> on %mesh : !axis.factor_group<4> to tensor<4xf32> on %mesh : !axis.factor_group<4> reduces (%reduction : !axis.factor_group<2>) maps %mapping : !axis.map {
  ^bb0(%lhs: f32, %rhs: f32):
    %max = arith.maximumf %lhs, %rhs : f32
    distributed.DistributedYield (%max : f32)
  }
  %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// Different inputs: two values, even equal ones, are two collectives.
// CHECK-LABEL: module @negative_different_operand
// CHECK-COUNT-2: distributed.Collective
module @negative_different_operand {
  %l = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f = axis.factor %l : !distributed.logical_mesh_axis<2><2, 1>
  %mesh = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %map = axis.map %mesh to %mesh : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %input0 = tensor.empty() : tensor<1xf32>
  %input1 = tensor.empty() : tensor<1xf32>
  %h0 = distributed.Collective %input0 : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %h1 = distributed.Collective %input1 : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
}

// -----

// Different meshes and mappings: one collective over each of two logical
// axes. Each declaration is its own axis, though both have extent 2.
// CHECK-LABEL: module @negative_different_groups
// CHECK-COUNT-2: distributed.Collective
module @negative_different_groups {
  %l0 = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %l1 = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f0 = axis.factor %l0 : !distributed.logical_mesh_axis<2><2, 1>
  %f1 = axis.factor %l1 : !distributed.logical_mesh_axis<2><2, 1>
  %mesh0 = axis.product (%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %mesh1 = axis.product (%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %map0 = axis.map %mesh0 to %mesh0 : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %map1 = axis.map %mesh1 to %mesh1 : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %input = tensor.empty() : tensor<1xf32>
  %h0 = distributed.Collective %input : tensor<1xf32> on %mesh0 : !axis.factor_group<2> to tensor<1xf32> on %mesh0 : !axis.factor_group<2> reduces () maps %map0 : !axis.map
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %h1 = distributed.Collective %input : tensor<1xf32> on %mesh1 : !axis.factor_group<2> to tensor<1xf32> on %mesh1 : !axis.factor_group<2> reduces () maps %map1 : !axis.map
  %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
}

// -----

// A collective in a nested region (a branch of a stablehlo.case) never merges
// with one outside it, nor with one in another branch: only one branch runs.
// CHECK-LABEL: module @negative_across_regions
// CHECK-COUNT-3: distributed.Collective
module @negative_across_regions {
  %l = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f = axis.factor %l : !distributed.logical_mesh_axis<2><2, 1>
  %mesh = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %map = axis.map %mesh to %mesh : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %input = tensor.empty() : tensor<1xf32>
  %index = stablehlo.constant dense<0> : tensor<i32>
  %h0 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %branch = "stablehlo.case"(%index) ({
    %h1 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
    %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
    stablehlo.return %v1 : tensor<1xf32>
  }, {
    %h2 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
    %v2 = distributed.Await %h2 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
    stablehlo.return %v2 : tensor<1xf32>
  }) : (tensor<i32>) -> tensor<1xf32>
}

// -----

// In a function body: the later collective goes, and the reader after it
// reads the earlier await.
// CHECK-LABEL: func.func @merge_in_function
// CHECK: %[[HANDLE:.*]] = distributed.Collective
// CHECK-NEXT: %[[VALUE:.*]] = distributed.Await %[[HANDLE]]
// CHECK-NEXT: %[[NEGATED:.*]] = stablehlo.negate %[[VALUE]]
// CHECK-NOT: distributed.Collective
// CHECK: stablehlo.add %[[NEGATED]], %[[VALUE]]
func.func @merge_in_function(%input: tensor<1xf32>) -> tensor<1xf32> {
  %l = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f = axis.factor %l : !distributed.logical_mesh_axis<2><2, 1>
  %mesh = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %map = axis.map %mesh to %mesh : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %h0 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %n = stablehlo.negate %v0 : tensor<1xf32>
  %h1 = distributed.Collective %input : tensor<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %sum = stablehlo.add %n, %v1 : tensor<1xf32>
  return %sum : tensor<1xf32>
}

// -----

// A memref input may be written between two collectives that read it, so
// they never merge.
// CHECK-LABEL: module @negative_memref_input
// CHECK-COUNT-2: distributed.Collective
module @negative_memref_input {
  %l = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f = axis.factor %l : !distributed.logical_mesh_axis<2><2, 1>
  %mesh = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %map = axis.map %mesh to %mesh : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %input = memref.alloc() : memref<1xf32>
  %h0 = distributed.Collective %input : memref<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
  %h1 = distributed.Collective %input : memref<1xf32> on %mesh : !axis.factor_group<2> to tensor<1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v1 = distributed.Await %h1 : !distributed.asynch_handle<tensor<1xf32>> -> tensor<1xf32>
}

// -----

// The search's chunk item sits on the await of the edge it priced, here the
// later one. It moves to the kept await; the later await's order tag does not.
// CHECK-LABEL: module @merge_keeps_chunk_item
// CHECK: %[[HANDLE:.*]] = distributed.Collective
// CHECK-NEXT: distributed.Await %[[HANDLE]] {distributed.chunk = {{.*}}digit = 0
// CHECK-NOT: distributed.order
// CHECK-NOT: distributed.Collective
module @merge_keeps_chunk_item {
  %l = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f = axis.factor %l : !distributed.logical_mesh_axis<2><2, 1>
  %mesh = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %map = axis.map %mesh to %mesh : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %input = tensor.empty() : tensor<1x1xf32>
  %h0 = distributed.Collective %input : tensor<1x1xf32> on %mesh : !axis.factor_group<2> to tensor<1x1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v0 = distributed.Await %h0 : !distributed.asynch_handle<tensor<1x1xf32>> -> tensor<1x1xf32>
  %h1 = distributed.Collective %input : tensor<1x1xf32> on %mesh : !axis.factor_group<2> to tensor<1x1xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v1 = distributed.Await %h1 {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}, distributed.order = 3 : i64} : !distributed.asynch_handle<tensor<1x1xf32>> -> tensor<1x1xf32>
}
