// RUN: enzymexlamlir-opt --split-input-file --distributed-per-device-lowering=dump-shardy-modules=true %s -o %t 2>&1 | FileCheck %s --check-prefix=SHARDY
// RUN: enzymexlamlir-opt --split-input-file --distributed-per-device-lowering %s | FileCheck %s

// The placeholder sdy.all_reduce that Shardy kernel lowering puts after an op
// that reduces over mesh axes lists them in the order Shardy's
// ConvertGlobalToLocal requires of that op kind; it compares exactly and aborts
// on a mismatch. Each case checks the placeholder in the dumped Shardy module
// (SHARDY), then that the kernel lowered (CHECK). The dump prints the module in
// generic form when Shardy's verifier rejects it, which the kernel lowering
// doesn't run, so the placeholder checks match either form.
//
// Every case uses a 2x2x2 mesh. The kernel mesh splits physical axis i into
// one Shardy axis "pi_0", so the slot a case puts on physical axis i shows up
// as "pi_0".

// dot_general: the axes follow the order of the LHS contracting dimensions.
// SHARDY-LABEL: Dumping Shardy module:
// SHARDY: stablehlo.dot_general
// SHARDY-NEXT: sdy.all_reduce{{.*}}{"p1_0", "p2_0"}
// CHECK-LABEL: module @dot_general_contracting_out_of_order
// CHECK: stablehlo.dot_general {{.*}} : (tensor<2x2x1xf32>, tensor<1x2x2xf32>) -> tensor<1xf32>
module @dot_general_contracting_out_of_order {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:3 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p#0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f1 = axis.factor %p#1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2 = axis.factor %p#2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %on_p0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %on_p1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %on_p2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %g_lhs = stablehlo.constant dense<1.0> : tensor<4x4x2xf32>
  %lhs = distributed.CastGlobalToLocal %g_lhs axes (%on_p1 : !axis.factor_group<2>, %on_p2 : !axis.factor_group<2>, %on_p0 : !axis.factor_group<2>) : tensor<4x4x2xf32> -> tensor<2x2x1xf32>
  %g_rhs = stablehlo.constant dense<1.0> : tensor<2x4x4xf32>
  %rhs = distributed.CastGlobalToLocal %g_rhs axes (%on_p0 : !axis.factor_group<2>, %on_p2 : !axis.factor_group<2>, %on_p1 : !axis.factor_group<2>) : tensor<2x4x4xf32> -> tensor<1x2x2xf32>
  %r = distributed.DistributedKernel (%lhs : tensor<2x2x1xf32>, %rhs : tensor<1x2x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [1], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%on_p0 : !axis.factor_group<2>, %on_p2 : !axis.factor_group<2>, %on_p1 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x4x2xf32>, %arg1: tensor<2x4x4xf32>):
    %d = stablehlo.dot_general %arg0, %arg1, batching_dims = [2] x [0], contracting_dims = [0, 1] x [2, 1] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [1], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<4x4x2xf32>, tensor<2x4x4xf32>) -> tensor<2xf32>
    distributed.DistributedYield (%d : tensor<2xf32>)
  }
}

// -----

// dot_general: reversed contracting dims, one unsharded (skipped), one holding two slots (in sharding order).
// SHARDY-LABEL: Dumping Shardy module:
// SHARDY: stablehlo.dot_general
// SHARDY-NEXT: sdy.all_reduce{{.*}}{"p1_0", "p2_0", "p0_0"}
// CHECK-LABEL: module @dot_general_contracting_reversed
// CHECK: stablehlo.dot_general {{.*}} : (tensor<2x1x1xf32>, tensor<1x1x2xf32>) -> tensor<f32>
module @dot_general_contracting_reversed {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:3 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p#0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f1 = axis.factor %p#1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2 = axis.factor %p#2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %on_p0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %on_p1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %on_p2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %on_p1_p2 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_lhs = stablehlo.constant dense<1.0> : tensor<2x2x4xf32>
  %lhs = distributed.CastGlobalToLocal %g_lhs axes (%none : !axis.factor_group<1>, %on_p0 : !axis.factor_group<2>, %on_p1_p2 : !axis.factor_group<4>) : tensor<2x2x4xf32> -> tensor<2x1x1xf32>
  %g_rhs = stablehlo.constant dense<1.0> : tensor<4x2x2xf32>
  %rhs = distributed.CastGlobalToLocal %g_rhs axes (%on_p1_p2 : !axis.factor_group<4>, %on_p0 : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<4x2x2xf32> -> tensor<1x1x2xf32>
  %r = distributed.DistributedKernel (%lhs : tensor<2x1x1xf32>, %rhs : tensor<1x1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[1, 2], [0], []] : unreduced_axes = []>]>
    -> (tensor<f32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
    axes (%on_p0 : !axis.factor_group<2>, %on_p1 : !axis.factor_group<2>, %on_p2 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2x4xf32>, %arg1: tensor<4x2x2xf32>):
    %d = stablehlo.dot_general %arg0, %arg1, contracting_dims = [2, 1, 0] x [0, 1, 2] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[1, 2], [0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} : (tensor<2x2x4xf32>, tensor<4x2x2xf32>) -> tensor<f32>
    distributed.DistributedYield (%d : tensor<f32>)
  }
}

// -----

// dot_general: contracting dims whose slots are already in ascending order.
// SHARDY-LABEL: Dumping Shardy module:
// SHARDY: stablehlo.dot_general
// SHARDY-NEXT: sdy.all_reduce{{.*}}{"p1_0", "p2_0"}
// CHECK-LABEL: module @dot_general_contracting_in_order
// CHECK: stablehlo.dot_general {{.*}} : (tensor<1x1x1xf32>, tensor<1x1x1xf32>) -> tensor<1xf32>
module @dot_general_contracting_in_order {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:3 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p#0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f1 = axis.factor %p#1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2 = axis.factor %p#2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %on_p0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %on_p1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %on_p2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %g_lhs = stablehlo.constant dense<1.0> : tensor<2x2x2xf32>
  %lhs = distributed.CastGlobalToLocal %g_lhs axes (%on_p1 : !axis.factor_group<2>, %on_p2 : !axis.factor_group<2>, %on_p0 : !axis.factor_group<2>) : tensor<2x2x2xf32> -> tensor<1x1x1xf32>
  %g_rhs = stablehlo.constant dense<1.0> : tensor<2x2x2xf32>
  %rhs = distributed.CastGlobalToLocal %g_rhs axes (%on_p1 : !axis.factor_group<2>, %on_p2 : !axis.factor_group<2>, %on_p0 : !axis.factor_group<2>) : tensor<2x2x2xf32> -> tensor<1x1x1xf32>
  %r = distributed.DistributedKernel (%lhs : tensor<1x1x1xf32>, %rhs : tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[1], [2], [0]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%on_p0 : !axis.factor_group<2>, %on_p1 : !axis.factor_group<2>, %on_p2 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2x2xf32>, %arg1: tensor<2x2x2xf32>):
    %d = stablehlo.dot_general %arg0, %arg1, batching_dims = [2] x [2], contracting_dims = [0, 1] x [0, 1] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[1], [2], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<2x2x2xf32>, tensor<2x2x2xf32>) -> tensor<2xf32>
    distributed.DistributedYield (%d : tensor<2xf32>)
  }
}

// -----

// dot: the axes follow the contracting dimension's own slot order (2 then 1).
// SHARDY-LABEL: Dumping Shardy module:
// SHARDY: stablehlo.dot
// SHARDY-NEXT: sdy.all_reduce{{.*}}{"p1_0", "p2_0"}
// CHECK-LABEL: module @dot_contracting_slots_out_of_order
// CHECK: stablehlo.dot {{.*}} : (tensor<1x1xf32>, tensor<1xf32>) -> tensor<1xf32>
module @dot_contracting_slots_out_of_order {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:3 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p#0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f1 = axis.factor %p#1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2 = axis.factor %p#2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %on_p0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %on_p1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %on_p2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %on_p1_p2 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %g_lhs = stablehlo.constant dense<1.0> : tensor<2x4xf32>
  %lhs = distributed.CastGlobalToLocal %g_lhs axes (%on_p0 : !axis.factor_group<2>, %on_p1_p2 : !axis.factor_group<4>) : tensor<2x4xf32> -> tensor<1x1xf32>
  %g_rhs = stablehlo.constant dense<1.0> : tensor<4xf32>
  %rhs = distributed.CastGlobalToLocal %g_rhs axes (%on_p1_p2 : !axis.factor_group<4>) : tensor<4xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%lhs : tensor<1x1xf32>, %rhs : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [2, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%on_p0 : !axis.factor_group<2>, %on_p2 : !axis.factor_group<2>, %on_p1 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x4xf32>, %arg1: tensor<4xf32>):
    %d = stablehlo.dot %arg0, %arg1 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [2, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2xf32>
    distributed.DistributedYield (%d : tensor<2xf32>)
  }
}

// -----

// convolution: the axes are sorted by mesh position.
// SHARDY-LABEL: Dumping Shardy module:
// SHARDY: stablehlo.convolution
// SHARDY-NEXT: sdy.all_reduce{{.*}}{"p0_0", "p1_0"}
// CHECK-LABEL: module @convolution_feature_slots_against_mesh_order
// CHECK: stablehlo.convolution
// CHECK-SAME: (tensor<1x1x1xf32>, tensor<1x1x1xf32>) -> tensor<1x1x1xf32>
module @convolution_feature_slots_against_mesh_order {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:3 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p#0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f1 = axis.factor %p#1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %on_p0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %on_p1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %on_p1_p0 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %none = axis.product ()
  %g_lhs = stablehlo.constant dense<1.0> : tensor<1x1x4xf32>
  %lhs = distributed.CastGlobalToLocal %g_lhs axes (%none : !axis.factor_group<1>, %none : !axis.factor_group<1>, %on_p1_p0 : !axis.factor_group<4>) : tensor<1x1x4xf32> -> tensor<1x1x1xf32>
  %g_rhs = stablehlo.constant dense<1.0> : tensor<1x4x1xf32>
  %rhs = distributed.CastGlobalToLocal %g_rhs axes (%none : !axis.factor_group<1>, %on_p1_p0 : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<1x4x1xf32> -> tensor<1x1x1xf32>
  %r = distributed.DistributedKernel (%lhs : tensor<1x1x1xf32>, %rhs : tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [], [0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[], [0, 1], []] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
    axes (%on_p1 : !axis.factor_group<2>, %on_p0 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<1x1x4xf32>, %arg1: tensor<1x4x1xf32>):
    %c = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [1], pad = [[0, 0]], lhs_dilate = [1], rhs_dilate = [1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [], [0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[], [0, 1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>} : (tensor<1x1x4xf32>, tensor<1x4x1xf32>) -> tensor<1x1x1xf32>
    distributed.DistributedYield (%c : tensor<1x1x1xf32>)
  }
}

