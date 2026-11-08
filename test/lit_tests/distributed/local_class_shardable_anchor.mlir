// RUN: enzymexlamlir-opt --split-input-file --convert-main-to-distributed-function=local-edge-breaks=false -verify-diagnostics=only-expected %s

// A local class is materialized as a device-local axis, so its only anchor
// must be device-local too. With the local edge rule off, the sort's local
// digit spreads into each operand's anchored class.

// A logical mesh anchor on a local class is rejected.
module @sort_operand_with_logical_mesh_anchor {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  // expected-error @below {{device-local logical axis is anchored to the shardable factor}}
  // expected-error @below {{failed to build module-scoped main logical axis analysis}}
  func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    %mesh_axis = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
    %mesh = axis.factor %mesh_axis : !distributed.logical_mesh_axis<4><4, 1>
    %mesh_group = axis.product (%mesh : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
    %anchored = distributed.AnchorPartitioning %a axes (%mesh_group : !axis.factor_group<4>) : tensor<4xf32>
    %sorted = "stablehlo.sort"(%anchored) <{dimension = 0 : i64}> ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %less = stablehlo.compare LT, %x, %y : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %less : tensor<i1>
    }) : (tensor<4xf32>) -> tensor<4xf32>
    return %sorted : tensor<4xf32>
  }
}

// -----

// A physical axis anchor on a local class is rejected.
module @sort_operand_with_physical_anchor {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  // expected-error @below {{device-local logical axis is anchored to the shardable factor}}
  // expected-error @below {{failed to build module-scoped main logical axis analysis}}
  func.func @main(%a: tensor<2xf32>) -> tensor<2xf32> {
    %physical = distributed.GetPhysicalMeshAxes @physical_mesh : !distributed.physical_comm_axis<2, 1>
    %whole = axis.factor %physical : !distributed.physical_comm_axis<2, 1><2, 1>
    %group = axis.product (%whole : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
    %anchored = distributed.AnchorPartitioning %a axes (%group : !axis.factor_group<2>) : tensor<2xf32>
    %sorted = "stablehlo.sort"(%anchored) <{dimension = 0 : i64}> ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %less = stablehlo.compare LT, %x, %y : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %less : tensor<i1>
    }) : (tensor<2xf32>) -> tensor<2xf32>
    return %sorted : tensor<2xf32>
  }
}
