// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function=local-edge-breaks=false --materialize-distributed-collectives -verify-diagnostics=only-expected %s

// A local class tolerates several anchors only when all are device-local. A
// mesh-backed anchor merged with a device-local one is still a conflict. The
// merge needs the sort's local digit to spread into the mesh-anchored operand,
// so the local edge rule is off.
module @sort_operands_with_mesh_and_local_anchors {
  // expected-error @below {{unified logical axis has distinct SSA factor anchors}}
  // expected-error @below {{failed to build module-scoped main logical axis analysis}}
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %local_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
    %mesh_axis = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
    %local = axis.factor %local_axis : !distributed.device_local_axis<4><4, 1>
    %mesh = axis.factor %mesh_axis : !distributed.logical_mesh_axis<4><4, 1>
    %local_group = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
    %mesh_group = axis.product (%mesh : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
    %anchored_a = distributed.AnchorPartitioning %a axes (%local_group : !axis.factor_group<4>) : tensor<4xf32>
    %anchored_b = distributed.AnchorPartitioning %b axes (%mesh_group : !axis.factor_group<4>) : tensor<4xf32>
    %sorted:2 = "stablehlo.sort"(%anchored_a, %anchored_b) <{dimension = 0 : i64}> ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>, %z: tensor<f32>, %w: tensor<f32>):
      %less = stablehlo.compare LT, %x, %y : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %less : tensor<i1>
    }) : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
    return %sorted#0, %sorted#1 : tensor<4xf32>, tensor<4xf32>
  }
}

