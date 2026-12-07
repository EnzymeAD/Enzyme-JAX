// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-score-exported-program %s -o /dev/null
// RUN: not enzymexlamlir-opt --split-input-file --distributed-score-exported-program=reference-only %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REFERENCE
// RUN: not enzymexlamlir-opt --split-input-file --distributed-score-exported-program=entry=missing %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ENTRY
// RUN: not enzymexlamlir-opt --split-input-file --distributed-score-exported-program="report=%t.json graph=%t.graph.json" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GRAPH

// What exported-program scoring can't price is an error at the op.

// A while loop whose limit is not a constant can't be unrolled, so its trips
// can't be priced. The reference, which sums top-level ops, rejects it too.
// REFERENCE: error: exported-program scoring can't price stablehlo.while: its trip count is not a known constant
//
// A named entry must be a function of the module.
// ENTRY: error: the scoring entry @missing is not a function of the module
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<4xf32>, %n: tensor<i64>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0> : tensor<i64>
  // expected-error @below {{exported-program scoring can't price stablehlo.while: its trip count is not a known constant}}
  %r:2 = stablehlo.while(%i = %zero, %v = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %c = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %one = stablehlo.constant dense<1> : tensor<i64>
      %j = stablehlo.add %i, %one : tensor<i64>
      %w = stablehlo.negate %v : tensor<4xf32>
      stablehlo.return %j, %w : tensor<i64>, tensor<4xf32>
    }
  return %r#1 : tensor<4xf32>
}

// -----

// A limit that is only bounded is not unrolled to its bound: the loop's trips
// are still unknown.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<4xf32>, %n: tensor<i64> {enzymexla.bounds = [1, 4]}) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0> : tensor<i64>
  // expected-error @below {{exported-program scoring can't price stablehlo.while: its trip count is not a known constant}}
  %r:2 = stablehlo.while(%i = %zero, %v = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %c = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %one = stablehlo.constant dense<1> : tensor<i64>
      %j = stablehlo.add %i, %one : tensor<i64>
      %w = stablehlo.negate %v : tensor<4xf32>
      stablehlo.return %j, %w : tensor<i64>, tensor<4xf32>
    }
  return %r#1 : tensor<4xf32>
}

// -----

// A loop of a constant trip count that unrolling leaves alone, as it leaves a
// checkpoint segment loop, is reported with its trips.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0> : tensor<i64>
  %three = stablehlo.constant dense<3> : tensor<i64>
  // expected-error @below {{exported-program scoring can't price stablehlo.while of 3 trips: preparation could not unroll it}}
  %r:2 = stablehlo.while(%i = %zero, %v = %x) : tensor<i64>, tensor<4xf32> attributes {enzymexla.checkpoint_segment}
    cond {
      %c = stablehlo.compare LT, %i, %three : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %one = stablehlo.constant dense<1> : tensor<i64>
      %j = stablehlo.add %i, %one : tensor<i64>
      %w = stablehlo.negate %v : tensor<4xf32>
      stablehlo.return %j, %w : tensor<i64>, tensor<4xf32>
    }
  return %r#1 : tensor<4xf32>
}

// -----

// A case whose index depends on partition_id and on data has no branch known
// per device.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<4xf32>, %offset: tensor<i32>) -> tensor<4xf32> {
  %p = stablehlo.partition_id : tensor<ui32>
  %d = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %i = stablehlo.add %d, %offset : tensor<i32>
  // expected-error @below {{exported-program scoring can't price stablehlo.case on partition_id: its index can't be evaluated per device from partition_id and constants}}
  %r = "stablehlo.case"(%i) ({
    %a = stablehlo.negate %x : tensor<4xf32>
    stablehlo.return %a : tensor<4xf32>
  }, {
    stablehlo.return %x : tensor<4xf32>
  }) : (tensor<i32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// A case indexed by data has no static branch.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<4xf32>, %i: tensor<i32>) -> tensor<4xf32> {
  // expected-error @below {{exported-program scoring can't price stablehlo.case on data: its branch is not known statically}}
  %r = "stablehlo.case"(%i) ({
    %a = stablehlo.negate %x : tensor<4xf32>
    stablehlo.return %a : tensor<4xf32>
  }, {
    stablehlo.return %x : tensor<4xf32>
  }) : (tensor<i32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// An if on data, like a case.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<4xf32>, %p: tensor<i1>) -> tensor<4xf32> {
  // expected-error @below {{exported-program scoring can't price stablehlo.if on data: its branch is not known statically}}
  %r = "stablehlo.if"(%p) ({
    %a = stablehlo.negate %x : tensor<4xf32>
    stablehlo.return %a : tensor<4xf32>
  }, {
    stablehlo.return %x : tensor<4xf32>
  }) : (tensor<i1>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// A recursive call can't be inlined away.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{exported-program scoring can't price a call left after inlining}}
  %r = call @main(%x) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// A shape known only at run time has no static price.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @below {{exported-program scoring can't price non-static shapes}}
  %a = stablehlo.negate %x : tensor<?xf32>
  return %a : tensor<?xf32>
}

// -----

// A collective kind without a normal form.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{exported-program scoring has no normal form for stablehlo.collective_broadcast}}
  %r = "stablehlo.collective_broadcast"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// Pricing needs the backend's mesh, which --insert-physical-mesh adds.
// expected-error @below {{expected exactly one distributed physical mesh in module, found 0}}
module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }
}

// -----

// The entry must exist.
// expected-error @below {{the module has neither @main_per_device nor @main}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @other(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }
}

// -----

// A program partitioned for another device count is rejected even when no
// collective would notice.
// expected-error @below {{the program has 4 partitions but the mesh has 2 devices}}
module attributes {mhlo.num_partitions = 4 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a = stablehlo.negate %x : tensor<4xf32>
    return %a : tensor<4xf32>
  }
}

// -----

// Mesh-axes replica groups whose symbol names no sdy.mesh.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{replica_groups names @mesh, which is no sdy.mesh}}
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// Mesh-axes replica groups over a sub-axis that doesn't divide its axis:
// "x":(3)2 needs an axis of a size divisible by 6. The op verifier accepts it;
// StableHLO's expansion rejects it.
sdy.mesh @logical = <["x"=4]>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{sub-axis (pre_size * size) must divide mesh axis size}}
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @logical, axes = [#stablehlo.axis_ref<name = "x", sub_axis_info = (3)2>]>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// The graph and modules describe one program, so a program of several device
// classes has none.
// GRAPH: error: graph and modules need a program of one device class, not 2
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %p = stablehlo.partition_id : tensor<ui32>
  %i = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %r = "stablehlo.case"(%i) ({
    %a = stablehlo.negate %x : tensor<4xf32>
    stablehlo.return %a : tensor<4xf32>
  }, {
    stablehlo.return %x : tensor<4xf32>
  }) : (tensor<i32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// The program's donations come from the partitioner and are checked: a
// donation must name a result of the entry.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

// expected-error @below {{argument 0's tf.aliasing_output must name a result no other argument names}}
func.func @main(%x: tensor<4xf32> {tf.aliasing_output = 1 : i32}) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  return %a : tensor<4xf32>
}
