// RUN: enzymexlamlir-opt --convert-main-to-distributed-function=dump-value-axes %s 2>&1 | FileCheck %s --check-prefix=CONVERT
// RUN: enzymexlamlir-opt --shardy-to-distributed-pipeline %s 2>/dev/null | FileCheck %s --check-prefix=PIPELINE
// RUN: enzymexlamlir-opt --shardy-to-distributed-pipeline %s 2>/dev/null | FileCheck %s --check-prefix=BOUNDARY

// An argument pinned by a hand-written anchor behind a reshard point, as a
// frozen boundary value is: dimension 0 is the physical axis "tile" (2) over a
// device-local 2, dimension 1 a device-local 4.

// The argument takes exactly the anchor's factors, local ones included, with
// no free digits left over, and the distributed function's partitioning axes
// reuse the anchored physical factor.
// CONVERT: ===== Logical Axes per Value =====
// CONVERT-NEXT: %arg0 : {{\[}}%[[TILE:[0-9]+]], %[[LOCAL0:[0-9]+]](unshardable){{\]}} {{\[}}%[[LOCAL1:[0-9]+]](unshardable){{\]}}{{$}}
// CONVERT: %[[TILE]] = axis.factor %{{[0-9]+}}#0 : !distributed.physical_comm_axis<2, 2><2, 1>
// CONVERT: %[[TILE_GROUP:[0-9]+]] = axis.product (%[[TILE]] : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
// CONVERT: "distributed.DistributedFunction"(%[[TILE_GROUP]],

// The pin's metadata leaves the body, so one GetPhysicalMeshAxes is left, at
// module scope.
// PIPELINE: {{^}}module
// PIPELINE: {{^}}  %{{[0-9]+}}:2 = distributed.GetPhysicalMeshAxes @mesh4
// PIPELINE-NOT: GetPhysicalMeshAxes

// The argument's sharding is exactly the pin (the physical tile and the two
// device-local factors, no logical mesh axis), and the pinned boundary costs
// one collective.
// BOUNDARY-DAG: %[[TILE:[0-9]+]] = axis.factor %{{[0-9]+}}#0 : !distributed.physical_comm_axis<2, 2><2, 1>
// BOUNDARY-DAG: %[[LOCAL0:[0-9]+]] = axis.factor %{{[0-9]+}} : !distributed.device_local_axis<2><2, 1>
// BOUNDARY-DAG: %[[LOCAL1:[0-9]+]] = axis.factor %{{[0-9]+}} : !distributed.device_local_axis<4><4, 1>
// BOUNDARY-DAG: %[[TILE_GROUP:[0-9]+]] = axis.product (%[[TILE]] : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>){{$}}
// BOUNDARY-DAG: %[[LOCAL0_GROUP:[0-9]+]] = axis.product (%[[LOCAL0]] : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>){{$}}
// BOUNDARY-DAG: %[[LOCAL1_GROUP:[0-9]+]] = axis.product (%[[LOCAL1]] : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>){{$}}
// BOUNDARY: "distributed.DistributedFunction"(%[[TILE_GROUP]], %[[LOCAL0_GROUP]], %[[LOCAL1_GROUP]], {{.*}}argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = {{\[\[}}0, 1], [2]] : unreduced_axes = []>]>
// BOUNDARY: distributed.Collective
// BOUNDARY-NOT: distributed.Collective
module {
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func @main(%x: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %p:2 = distributed.GetPhysicalMeshAxes @mesh4 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
    %tile = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2><2, 1>
    %local0 = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
    %local0_factor = axis.factor %local0 : !distributed.device_local_axis<2><2, 1>
    %dim0 = axis.product (%tile : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %local0_factor : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %local1 = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
    %local1_factor = axis.factor %local1 : !distributed.device_local_axis<4><4, 1>
    %dim1 = axis.product (%local1_factor : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
    %anchored = distributed.AnchorPartitioning %x axes (%dim0 : !axis.factor_group<4>, %dim1 : !axis.factor_group<4>) : tensor<4x4xf32>
    %body = stablehlo.custom_call @enzymexla_reshard_point(%anchored) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, l]) {i=4, j=4, k=4, l=4}, custom>} : (tensor<4x4xf32>) -> tensor<4x4xf32>
    %e = stablehlo.exponential %body : tensor<4x4xf32>
    return %e : tensor<4x4xf32>
  }
}
