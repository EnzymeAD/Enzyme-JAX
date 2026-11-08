// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --shardy-to-distributed-pipeline=whole-program=true %s | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=beam beam-size=8 fail-on-bad-candidate" %s 2>/dev/null | FileCheck %s --check-prefix=SEARCH

// A layer written once and called twice, whose body splits the hidden
// dimension of its activation (16 -> 4x4). Nothing breaks between main's
// arguments and the callee's, so main's arguments take the callee's axes and
// feed both calls without a collective. Both call sites share those axes.

module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  func.func private @layer(%h: tensor<8x16xf32>, %w: tensor<16x16xf32>, %cos: tensor<8x4x4xf32>) -> tensor<8x16xf32> {
    %0 = stablehlo.dot_general %h, %w, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %1 = stablehlo.reshape %0 : (tensor<8x16xf32>) -> tensor<8x4x4xf32>
    %2 = stablehlo.multiply %1, %cos : tensor<8x4x4xf32>
    %3 = stablehlo.reshape %2 : (tensor<8x4x4xf32>) -> tensor<8x16xf32>
    %4 = stablehlo.add %h, %3 : tensor<8x16xf32>
    return %4 : tensor<8x16xf32>
  }
  func.func @main(%x: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}, %w0: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}, %w1: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}, %cos: tensor<8x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}) -> tensor<8x16xf32> {
    %0 = func.call @layer(%x, %w0, %cos) : (tensor<8x16xf32>, tensor<16x16xf32>, tensor<8x4x4xf32>) -> tensor<8x16xf32>
    %1 = func.call @layer(%0, %w1, %cos) : (tensor<8x16xf32>, tensor<16x16xf32>, tensor<8x4x4xf32>) -> tensor<8x16xf32>
    return %1 : tensor<8x16xf32>
  }
}

// CHECK: "distributed.DistributedFunction"(%[[A0:[0-9]+]], %[[A1:[0-9]+]], %[[A2:[0-9]+]], %[[A3:[0-9]+]])
// CHECK-SAME: sym_name = "layer"
// The split hidden dimension is one tensor dimension over two axes.
// CHECK: distributed.DistributedKernel {{.*}} <[<dim_partitioning_axes = {{\[}}[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = {{\[}}[0], [1], [2]] : unreduced_axes = []>]>
// CHECK: stablehlo.reshape %{{.*}} : (tensor<8x16xf32>) -> tensor<8x4x4xf32>
// CHECK: "distributed.DistributedFunction"(%[[A0]], %[[A1]], %[[A2]], %[[A3]])
// CHECK-SAME: sym_name = "main"
// CHECK: ^bb0(%[[X:.*]]: tensor<8x16xf32>, %{{.*}}: tensor<16x16xf32>, %{{.*}}: tensor<16x16xf32>, %[[COS:.*]]: tensor<8x4x4xf32>):
// CHECK-DAG: %[[COSL:.*]] = distributed.CastGlobalToLocal %[[COS]]
// CHECK-DAG: %[[XL:.*]] = distributed.CastGlobalToLocal %[[X]]
// CHECK-NOT: distributed.Collective
// CHECK: distributed.DistributedCall @layer (%[[XL]] : tensor<1x1xf32>, %{{.*}} : tensor<1x1xf32>, %[[COSL]] : tensor<1x1x1xf32>)
// CHECK-NEXT: ->
// CHECK-NEXT: axes (%[[A0]] : !axis.factor_group<8>, %[[A1]] : !axis.factor_group<16>, %[[A2]] : !axis.factor_group<4>, %[[A3]] : !axis.factor_group<4>)
// CHECK-NOT: distributed.Collective
// CHECK: distributed.DistributedCall @layer (%{{.*}} : tensor<1x1xf32>, %{{.*}} : tensor<1x1xf32>, %[[COSL]] : tensor<1x1x1xf32>)
// CHECK-NEXT: ->
// CHECK-NEXT: axes (%[[A0]] : !axis.factor_group<8>, %[[A1]] : !axis.factor_group<16>, %[[A2]] : !axis.factor_group<4>, %[[A3]] : !axis.factor_group<4>)

// SEARCH: sym_name = "layer"
// SEARCH: stablehlo.reshape %{{.*}} : (tensor<8x16xf32>) -> tensor<8x4x4xf32>
// SEARCH: sym_name = "main"
// SEARCH: distributed.DistributedCall @layer
// SEARCH: distributed.DistributedCall @layer
