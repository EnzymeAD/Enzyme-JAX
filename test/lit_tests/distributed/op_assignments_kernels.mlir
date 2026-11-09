// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-op-assignments %s 2>&1 >/dev/null | FileCheck %s

// distributed-print-op-assignments reads each kernel's, and each kernel body
// op's, TermAssignment from the kernel's slots. Per tensor, a dimension has one
// digit per non-replication factor of its slots (major to minor) and then a
// local digit for the remainder. A physical factor is held (`layout`), the
// rest stay in the local tensor (`local`). The printed assignment is read back
// by parseTermAssignment inside the pass, so each case also checks that the
// printer inverts the parser. The test IR is what RefinePartitioningSlots
// leaves behind.

// One physical axis of 4 on a dimension of 8: the held digit 4, then the
// remainder 2.
// CHECK-LABEL: remark: kernel assignment
// CHECK-SAME: digits = [array<i64: 0, 1, 4>]
// CHECK-SAME: inputs = [{dims = [array<i64: 4, 2>], layout = [array<i64: 0, 0>], local = [array<i64: 0, 1>]}]
// CHECK-SAME: outputs = [{dims = [array<i64: 4, 2>], layout = [array<i64: 0, 0>], local = [array<i64: 0, 1>]}]
// CHECK: remark: assignment
// CHECK-SAME: inputs = [{dims = [array<i64: 4, 2>], layout = [array<i64: 0, 0>], local = [array<i64: 0, 1>]}]
module @single_axis {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %slot = axis.product (%f : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<2xf32>
  %r = distributed.DistributedKernel (%in : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%n : tensor<8xf32>)
  }
}

// -----

// Two physical axes, each held on its own dimension of 8x4. Each axis is one
// mesh digit, in physical order.
// CHECK-LABEL: remark: kernel assignment
// CHECK-SAME: digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>]
// CHECK-SAME: inputs = [{dims = [array<i64: 2, 4>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>], local = [array<i64: 0, 1>, array<i64: 1, 1>]}]
module @two_axes {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p0:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f1 = axis.factor %p0#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<4x2xf32>
  %r = distributed.DistributedKernel (%in : tensor<4x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<4x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%slot0 : !axis.factor_group<2>, %slot1 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<8x4xf32>
    distributed.DistributedYield (%n : tensor<8x4xf32>)
  }
}

// -----

// A device-local digit between two held digits (`s L s L`): three slots of
// physical 2, device-local 2, physical 2 on a dimension of 32. The dimension's
// digits are 2, 2, 2 and the remainder 4; the held digits are the first and
// third, so the local tensor is the second and the remainder, in global order.
// CHECK-LABEL: remark: kernel assignment
// CHECK-SAME: digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>]
// CHECK-SAME: inputs = [{dims = [array<i64: 2, 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 2>], local = [array<i64: 0, 1, 0, 3>]}]
// CHECK: remark: assignment
// CHECK-SAME: inputs = [{dims = [array<i64: 2, 2, 2, 4>], layout = [array<i64: 0, 0>, array<i64: 0, 2>], local = [array<i64: 0, 1, 0, 3>]}]
module @held_local_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %high = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %low = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_high = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %slot_local = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_low = axis.product (%low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<4xf32>
  %r = distributed.DistributedKernel (%in : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    distributed.DistributedYield (%n : tensor<32xf32>)
  }
}

// -----

// A replication factor takes no digit, so the dimension of 8 has the held digit
// 2 and the remainder 4 (8 over the held factor alone).
// CHECK-LABEL: remark: kernel assignment
// CHECK-SAME: inputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>], local = [array<i64: 0, 1>]}]
module @replication {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rep = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rf = axis.factor %rep : !distributed.replication_axis<2> <2, 1>
  %slot_rep = axis.product (%rf : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %slot = axis.product (%f : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<4xf32>
  %r = distributed.DistributedKernel (%in : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_rep : !axis.factor_group<2>, %slot : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%n : tensor<8xf32>)
  }
}

// -----

// Ops nested in a body op's region are read too: the add of a reduce's body
// (first, as the walk is post-order), with scalar tensors and no digits, and
// then the reduce.
// CHECK-LABEL: remark: kernel assignment
// CHECK: remark: assignment
// CHECK-SAME: inputs = [{dims = [], layout = [array<i64>], local = []}, {dims = [], layout = [array<i64>], local = []}]
// CHECK: remark: assignment
// CHECK-SAME: inputs = [{dims = [array<i64: 4, 2>], layout = [array<i64: 0, 0>], local = [array<i64: 0, 1>]}, {dims = [], layout = [array<i64>], local = []}]
module @nested_region_op {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %slot = axis.product (%f : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<2xf32>
  %r = distributed.DistributedKernel (%in : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<f32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = [0]>]>
    axes (%slot : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8xf32>):
    %init = stablehlo.constant dense<0.0> : tensor<f32>
    %sum = stablehlo.reduce(%arg0 init: %init) across dimensions = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = [0]>]>} : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
     reducer(%a: tensor<f32>, %b: tensor<f32>) {
      %s = stablehlo.add %a, %b {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }
    distributed.DistributedYield (%sum : tensor<f32>)
  }
}

// -----

// A dot_general contracting over a sharded dimension: both operands hold the
// digit and the result doesn't (it is unreduced over it), so its layout has
// the digit unheld.
// CHECK-LABEL: remark: kernel assignment
// CHECK-SAME: inputs = [{dims = [array<i64: 4>, array<i64: 2, 4>], layout = [array<i64: 1, 0>], local = [array<i64: 0, 0>, array<i64: 1, 1>]}, {dims = [array<i64: 2, 4>, array<i64: 16>], layout = [array<i64: 0, 0>], local = [array<i64: 0, 1>, array<i64: 1, 0>]}]
// CHECK-SAME: outputs = [{dims = [array<i64: 4>, array<i64: 16>], layout = [array<i64>], local = [array<i64: 0, 0>, array<i64: 1, 0>]}]
// CHECK: remark: assignment
// CHECK-SAME: outputs = [{dims = [array<i64: 4>, array<i64: 16>], layout = [array<i64>], local = [array<i64: 0, 0>, array<i64: 1, 0>]}]
module @unreduced {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot = axis.product (%f : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %lhs = stablehlo.constant dense<1.0> : tensor<4x4xf32>
  %rhs = stablehlo.constant dense<1.0> : tensor<4x16xf32>
  %r = distributed.DistributedKernel (%lhs : tensor<4x4xf32>, %rhs : tensor<4x16xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<4x16xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = [0]>]>
    axes (%slot : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x8xf32>, %arg1: tensor<8x16xf32>):
    %d = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = [0]>]>} : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
    distributed.DistributedYield (%d : tensor<4x16xf32>)
  }
}

// -----

// A kernel with no physical factor is on the module's only mesh, whose digits
// it holds nowhere.
// CHECK-LABEL: remark: kernel assignment
// CHECK-SAME: digits = [array<i64: 0, 1, 4>]
// CHECK-SAME: inputs = [{dims = [array<i64: 3, 2>], layout = [array<i64>], local = [array<i64: 0, 0, 0, 1>]}]
module @no_physical_factor {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %local_axis = distributed.DeviceLocalAxis 3 : !distributed.device_local_axis<3>
  %local = axis.factor %local_axis : !distributed.device_local_axis<3> <3, 1>
  %slot = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<2xf32>
  %r = distributed.DistributedKernel (%in : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<3>) {
  ^bb0(%arg0: tensor<6xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<6xf32>
    distributed.DistributedYield (%n : tensor<6xf32>)
  }
}

// -----

// A factor of extent 1 names no digit, so its mesh doesn't count: the kernel
// is on the mesh of its non-unit factor even with another mesh in the module.
// CHECK-LABEL: remark: kernel assignment
// CHECK-SAME: digits = [array<i64: 0, 1, 2>]
// CHECK-SAME: mesh = @mesh0
module @unit_factor_of_another_mesh {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  distributed.PhysicalMesh @mesh1 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %p1 = distributed.GetPhysicalMeshAxes @mesh1 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %unit = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <1, 1>
  %slot0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot1 = axis.product (%unit : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 1, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<2x4xf32>
  %r = distributed.DistributedKernel (%in : tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%slot0 : !axis.factor_group<2>, %slot1 : !axis.factor_group<1>) {
  ^bb0(%arg0: tensor<4x4xf32>):
    distributed.DistributedYield (%arg0 : tensor<4x4xf32>)
  }
}

