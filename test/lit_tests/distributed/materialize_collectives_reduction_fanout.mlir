// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives %s | FileCheck %s

// reduction_feeds_conflicting_use_before_return: the dot's partial sum is
// returned as is and also read, in a different layout, by a reverse placed
// before the return. The cast pair that anchors the layout collective must
// follow the reduction directly, so it dominates the reverse.
// CHECK-LABEL: module @reduction_feeds_conflicting_use_before_return
// CHECK: stablehlo.dot_general
// CHECK: distributed.Collective {{.+}} reduces
// CHECK: %[[REDUCED:.+]] = distributed.Await
// CHECK-NEXT: %[[GLOBAL:.+]] = distributed.CastLocalToGlobal %[[REDUCED]]
// CHECK-NEXT: %[[RELOCAL:.+]] = distributed.CastGlobalToLocal %[[GLOBAL]]
// CHECK: distributed.Collective %[[RELOCAL]]
// CHECK: stablehlo.reverse
// CHECK: distributed.DistributedYield
module @reduction_feeds_conflicting_use_before_return {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}, %w: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}, tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %p = stablehlo.reverse %a, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : tensor<4x4xf32>
    return %a, %p : tensor<4x4xf32>, tensor<4x4xf32>
  }
}

// -----

// reduction_feeds_interleaved_uses: other-layout reads (two reverses) and
// same-layout reads (negate, abs) of the dot's partial sum alternate, starting
// with an other-layout read. Each reverse's layout collective reads the cast
// pair right after the reduction.
// CHECK-LABEL: module @reduction_feeds_interleaved_uses
// CHECK: stablehlo.dot_general
// CHECK: distributed.Collective {{.+}} reduces
// CHECK: %[[REDUCED:.+]] = distributed.Await
// CHECK-NEXT: %[[GLOBAL:.+]] = distributed.CastLocalToGlobal %[[REDUCED]]
// CHECK-NEXT: %[[RELOCAL:.+]] = distributed.CastGlobalToLocal %[[GLOBAL]]
// CHECK: distributed.Collective %[[RELOCAL]]
// CHECK: stablehlo.reverse
// CHECK: stablehlo.negate
// CHECK: stablehlo.abs
// CHECK: distributed.Collective %[[RELOCAL]]
// CHECK: stablehlo.reverse
// CHECK: distributed.DistributedYield
module @reduction_feeds_interleaved_uses {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}, %w: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}, tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}, tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}, tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %p = stablehlo.reverse %a, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : tensor<4x4xf32>
    %n = stablehlo.negate %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : tensor<4x4xf32>
    %b = stablehlo.abs %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : tensor<4x4xf32>
    %q = stablehlo.reverse %a, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : tensor<4x4xf32>
    return %n, %p, %b, %q : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>
  }
}
