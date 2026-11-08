// RUN: enzymexlamlir-opt --distributed-freeze-contracts --split-input-file %s | FileCheck %s
// RUN: enzymexlamlir-opt --distributed-freeze-contracts --split-input-file %s | FileCheck %s --check-prefix=USES

// Each declared layout becomes an anchor whose groups are the declared digits
// as physical factors (major-first), then a device-local factor for the rest
// of the dimension. A reshard point separates each anchor from the body.
// CHECK-LABEL: module @pin_declared_layouts
// CHECK: func.func @main(%[[X:[^:]*]]: tensor<8x4xf32> {{.*}}, %[[W:[^:]*]]: tensor<4x8xf32>
// CHECK: %[[AXES:.*]]:2 = distributed.GetPhysicalMeshAxes @mesh4
// CHECK: %[[TILE:.*]] = axis.factor %[[AXES]]#0 : !distributed.physical_comm_axis<2, 2><2, 1>
// CHECK: %[[X0:.*]] = axis.product (%[[TILE]] : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
// CHECK: %[[X1:.*]] = axis.product (%{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
// CHECK: %[[X_PIN:.*]] = distributed.AnchorPartitioning %[[X]] axes (%[[X0]] : !axis.factor_group<8>, %[[X1]] : !axis.factor_group<4>)
// CHECK-NEXT: %[[X_BODY:.*]] = stablehlo.custom_call @enzymexla_reshard_point(%[[X_PIN]]) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, l]) {i=8, j=4, k=8, l=4}, custom>}
// CHECK: %[[W0:.*]] = axis.product (%{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
// CHECK: %[[MODEL:.*]] = axis.factor %[[AXES]]#1 : !distributed.physical_comm_axis<2, 1><2, 1>
// CHECK: %[[W1:.*]] = axis.product (%[[MODEL]] : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
// CHECK: %[[W_PIN:.*]] = distributed.AnchorPartitioning %[[W]] axes (%[[W0]] : !axis.factor_group<4>, %[[W1]] : !axis.factor_group<8>)
// CHECK-NEXT: %[[W_BODY:.*]] = stablehlo.custom_call @enzymexla_reshard_point(%[[W_PIN]])
// CHECK: %[[R0:.*]] = axis.product (%[[MODEL]] : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
// CHECK: %[[R1:.*]] = axis.product (%{{.*}} : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
// CHECK: %[[E:.*]] = stablehlo.exponential %[[X_BODY]]
// CHECK: %[[D:.*]] = stablehlo.dot_general %[[E]], %[[W_BODY]]
// CHECK-NEXT: %[[R_BROKEN:.*]] = stablehlo.custom_call @enzymexla_reshard_point(%[[D]]) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, l]) {i=8, j=8, k=8, l=8}, custom>}
// CHECK-NEXT: %[[R_PIN:.*]] = distributed.AnchorPartitioning %[[R_BROKEN]] axes (%[[R0]] : !axis.factor_group<8>, %[[R1]] : !axis.factor_group<8>)
// CHECK-NEXT: return %[[R_PIN]]

// Each pin has exactly one use: an argument only feeds its anchor, and an
// argument anchor only its reshard point.
// USES-LABEL: module @pin_declared_layouts
// USES: %[[X_PIN:.*]] = distributed.AnchorPartitioning %arg0 axes
// USES-NEXT: stablehlo.custom_call @enzymexla_reshard_point(%[[X_PIN]])
// USES: %[[W_PIN:.*]] = distributed.AnchorPartitioning %arg1 axes
// USES-NEXT: stablehlo.custom_call @enzymexla_reshard_point(%[[W_PIN]])
// USES-NOT: %arg0{{[,) ]}}
// USES-NOT: %arg1{{[,) ]}}
// USES-NOT: %[[X_PIN]]{{[,) ]}}
// USES-NOT: %[[W_PIN]]{{[,) ]}}
// USES: return
module @pin_declared_layouts {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}, %w: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model"}, {}]>}) {
    %e = stablehlo.exponential %x : tensor<8x4xf32>
    %d = stablehlo.dot_general %e, %w, contracting_dims = [1] x [0] : (tensor<8x4xf32>, tensor<4x8xf32>) -> tensor<8x8xf32>
    return %d : tensor<8x8xf32>
  }
}

// -----

// Values without a declared sharding (an argument and the result) and a
// declared scalar are not pinned; a dimension its digits cover entirely has
// no device-local factor.
// CHECK-LABEL: module @pin_only_declared_values
// CHECK: func.func @main(%[[X:[^:]*]]: tensor<2x4xf32> {{.*}}, %[[Y:[^:]*]]: tensor<2x4xf32>, %[[S:[^:]*]]: tensor<f32>
// CHECK: %[[TILE:.*]] = axis.factor %{{.*}}#0 : !distributed.physical_comm_axis<2, 2><2, 1>
// CHECK: %[[X0:.*]] = axis.product (%[[TILE]] : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>){{$}}
// CHECK: %[[X1:.*]] = axis.product (%{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>){{$}}
// CHECK: %[[X_PIN:.*]] = distributed.AnchorPartitioning %[[X]] axes (%[[X0]] : !axis.factor_group<2>, %[[X1]] : !axis.factor_group<4>)
// CHECK-NEXT: %[[X_BODY:.*]] = stablehlo.custom_call @enzymexla_reshard_point(%[[X_PIN]])
// CHECK-NOT: AnchorPartitioning
// CHECK-NOT: enzymexla_reshard_point
// CHECK: %[[SUM:.*]] = stablehlo.add %[[X_BODY]], %[[Y]]
// CHECK: %[[SCALED:.*]] = stablehlo.multiply %[[SUM]], %{{.*}}
// CHECK-NEXT: return %[[SCALED]]
module @pin_only_declared_values {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func @main(%x: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}, %y: tensor<2x4xf32>, %s: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) -> tensor<2x4xf32> {
    %sum = stablehlo.add %x, %y : tensor<2x4xf32>
    %broadcast = stablehlo.broadcast_in_dim %s, dims = [] : (tensor<f32>) -> tensor<2x4xf32>
    %scaled = stablehlo.multiply %sum, %broadcast : tensor<2x4xf32>
    return %scaled : tensor<2x4xf32>
  }
}

// -----

// A module whose main declares nothing is left unchanged, with or without a
// PhysicalMesh.
// CHECK-LABEL: module @no_declared_layouts
// CHECK-NOT: GetPhysicalMeshAxes
// CHECK-NOT: AnchorPartitioning
// CHECK: stablehlo.exponential
module @no_declared_layouts {
  func.func @main(%x: tensor<8x4xf32>) -> tensor<8x4xf32> {
    %e = stablehlo.exponential %x : tensor<8x4xf32>
    return %e : tensor<8x4xf32>
  }
}

// -----

// One Shardy axis over two physical axes pins both, major-first.
// CHECK-LABEL: module @map_axis_over_two_physical_axes
// CHECK-DAG: %[[MAJOR:.*]] = axis.factor %{{.*}}#0 : !distributed.physical_comm_axis<2, 2><2, 1>
// CHECK-DAG: %[[MINOR:.*]] = axis.factor %{{.*}}#1 : !distributed.physical_comm_axis<2, 1><2, 1>
// CHECK: axis.product (%[[MAJOR]] : {{.*}}, %[[MINOR]] : {{.*}}, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
module @map_axis_over_two_physical_axes {
  sdy.mesh @mesh = <["a"=4]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x4xf32> {
    return %x : tensor<8x4xf32>
  }
}

// -----

// Two Shardy axes inside one physical axis pin its major and minor digits.
// CHECK-LABEL: module @map_two_axes_in_one_physical_axis
// CHECK: %[[A:.*]] = axis.factor %{{[0-9]+}} : !distributed.physical_comm_axis<4, 1><2, 2>
// CHECK: axis.product (%[[A]] : {{.*}}, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
// CHECK: %[[B:.*]] = axis.factor %{{[0-9]+}} : !distributed.physical_comm_axis<4, 1><2, 1>
// CHECK: axis.product (%[[B]] : {{.*}}, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
module @map_two_axes_in_one_physical_axis {
  sdy.mesh @mesh = <["a"=2, "b"=2]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  func.func @main(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> tensor<8x8xf32> {
    return %x : tensor<8x8xf32>
  }
}

// -----

// A sub-axis "a":(m)k is the digit of "a" whose more major digits have
// product m: "a":(1)2 is the major half of "a"=4, here physical axis 0, and
// "a":(2)2 the minor half, physical axis 1.
// CHECK-LABEL: module @map_sub_axes_across_physical_axes
// CHECK: %[[MAJOR:.*]] = axis.factor %{{.*}}#0 : !distributed.physical_comm_axis<2, 2><2, 1>
// CHECK: axis.product (%[[MAJOR]] : {{.*}}, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
// CHECK: distributed.AnchorPartitioning %arg0
// CHECK: %[[MINOR:.*]] = axis.factor %{{.*}}#1 : !distributed.physical_comm_axis<2, 1><2, 1>
// CHECK: axis.product (%[[MINOR]] : {{.*}}, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
// CHECK: distributed.AnchorPartitioning %arg1
module @map_sub_axes_across_physical_axes {
  sdy.mesh @mesh = <["a"=4]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(1)2}, {}]>}, %y: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a":(2)2}]>}) -> tensor<8x4xf32> {
    return %x : tensor<8x4xf32>
  }
}

// -----

// Sub-axes inside one physical axis pin its strided digits: "a":(2)2 the
// minor (stride 1), "a":(1)2 the major (stride 2).
// CHECK-LABEL: module @map_sub_axes_in_one_physical_axis
// CHECK: %[[MINOR:.*]] = axis.factor %{{[0-9]+}} : !distributed.physical_comm_axis<4, 1><2, 1>
// CHECK: axis.product (%[[MINOR]] : {{.*}}, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
// CHECK: %[[MAJOR:.*]] = axis.factor %{{[0-9]+}} : !distributed.physical_comm_axis<4, 1><2, 2>
// CHECK: axis.product (%[[MAJOR]] : {{.*}}, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
module @map_sub_axes_in_one_physical_axis {
  sdy.mesh @mesh = <["a"=4]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(2)2}, {"a":(1)2}]>}) -> tensor<8x4xf32> {
    return %x : tensor<8x4xf32>
  }
}

// -----

// An argument returned unchanged is pinned on both sides: its argument pin's
// reshard point feeds the result's reshard point and pin.
// CHECK-LABEL: module @pin_returned_argument
// CHECK: %[[X_PIN:.*]] = distributed.AnchorPartitioning %arg0
// CHECK-NEXT: %[[X_BODY:.*]] = stablehlo.custom_call @enzymexla_reshard_point(%[[X_PIN]])
// CHECK: %[[R_BROKEN:.*]] = stablehlo.custom_call @enzymexla_reshard_point(%[[X_BODY]])
// CHECK-NEXT: %[[R_PIN:.*]] = distributed.AnchorPartitioning %[[R_BROKEN]]
// CHECK-NEXT: return %[[R_PIN]]
module @pin_returned_argument {
  sdy.mesh @mesh = <["a"=4]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}]>}) {
    return %x : tensor<8x4xf32>
  }
}

// -----

// A fully replicated declaration is pinned as replicated without reading its
// mesh, even an empty one, or checking the physical axes' order.
// CHECK-LABEL: module @pin_replicated_without_mesh_checks
// CHECK: %[[X0:.*]] = axis.product (%{{.*}} : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
// CHECK: %[[X1:.*]] = axis.product (%{{.*}} : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
// CHECK: %[[X_PIN:.*]] = distributed.AnchorPartitioning %arg0 axes (%[[X0]] : !axis.factor_group<8>, %[[X1]] : !axis.factor_group<4>)
// CHECK-NEXT: stablehlo.custom_call @enzymexla_reshard_point(%[[X_PIN]])
module @pin_replicated_without_mesh_checks {
  sdy.mesh @mesh = <[]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>]
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) -> tensor<8x4xf32> {
    return %x : tensor<8x4xf32>
  }
}

// -----

// A physical axis of extent 1 holds no digit, so its id stride does not count
// against row-major numbering.
// CHECK-LABEL: module @map_with_extent_one_physical_axis
// CHECK: %[[A:.*]] = axis.factor %{{.*}}#1 : !distributed.physical_comm_axis<4, 1><4, 1>
// CHECK: axis.product (%[[A]] : {{.*}}, %{{.*}} : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
module @map_with_extent_one_physical_axis {
  sdy.mesh @mesh = <["a"=4]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<1, 1>, !distributed.physical_comm_axis<4, 1>]
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x4xf32> {
    return %x : tensor<8x4xf32>
  }
}
