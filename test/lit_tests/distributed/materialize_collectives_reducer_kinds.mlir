// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives %s | FileCheck %s

// A reduce's reduction dimension is split, with a reduction collective after
// the reduce, only when its reducer is a known associative kind (add, max,
// ...; floating-point reassociation is accepted). Any other reducer runs whole
// along the reduced dimension: a reduced dimension that arrives sharded is
// gathered before the reduce, and no reduction collective follows it.

// split_add: an add reducer splits the reduced dimension.
// CHECK-LABEL: module @split_add
// CHECK: stablehlo.reduce
// CHECK: distributed.Collective {{.*}} reduces (%{{.+}} : !axis.factor_group<2>)
// CHECK-NEXT: ^bb0(%[[LHS:.+]]: tensor<f32>, %[[RHS:.+]]: tensor<f32>):
// CHECK-NEXT: stablehlo.add %[[LHS]], %[[RHS]]
module @split_add {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}, %init: tensor<f32>) -> tensor<2xf32> {
    %r = stablehlo.reduce(%x init: %init) applies stablehlo.add across dimensions = [1] : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
    return %r : tensor<2xf32>
  }
}

// -----

// split_max: a max reducer splits the reduced dimension.
// CHECK-LABEL: module @split_max
// CHECK: stablehlo.reduce
// CHECK: distributed.Collective {{.*}} reduces (%{{.+}} : !axis.factor_group<2>)
// CHECK-NEXT: ^bb0(%[[LHS:.+]]: tensor<f32>, %[[RHS:.+]]: tensor<f32>):
// CHECK-NEXT: stablehlo.maximum %[[LHS]], %[[RHS]]
module @split_max {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}, %init: tensor<f32>) -> tensor<2xf32> {
    %r = stablehlo.reduce(%x init: %init) applies stablehlo.maximum across dimensions = [1] : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
    return %r : tensor<2xf32>
  }
}

// -----

// no_split_unknown_kind: a subtract reducer is not associative, so the input,
// sharded along the reduced dimension, is gathered (a collective that reduces
// nothing) before the reduce and no reduction collective follows it.
// CHECK-LABEL: module @no_split_unknown_kind
// CHECK: distributed.Collective {{.*}} reduces ()
// CHECK: stablehlo.reduce
// CHECK-NOT: distributed.Collective
// CHECK: }) :
module @no_split_unknown_kind {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}, %init: tensor<f32>) -> tensor<2xf32> {
    %r = stablehlo.reduce(%x init: %init) across dimensions = [1] : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
     reducer(%a: tensor<f32>, %b: tensor<f32>) {
      %d = stablehlo.subtract %a, %b : tensor<f32>
      stablehlo.return %d : tensor<f32>
    }
    return %r : tensor<2xf32>
  }
}

// -----

// no_split_subtract_two_axes: a subtract reduce over a dimension sharded on
// both mesh axes is not split either: the input is gathered before the reduce.
// Splitting it would give the search a candidate whose all-reduce can't be
// planned.
// CHECK-LABEL: module @no_split_subtract_two_axes
// CHECK: distributed.Collective {{.*}} reduces ()
// CHECK: stablehlo.reduce
// CHECK: stablehlo.subtract
// CHECK-NOT: distributed.Collective
// CHECK: }) :
module @no_split_subtract_two_axes {
  sdy.mesh @mesh = <["data"=2, "model"=2]>
  func.func @main(%x: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"data", "model"}, {}]>}) -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %r = stablehlo.reduce(%x init: %zero) across dimensions = [0] : (tensor<16x8xf32>, tensor<f32>) -> tensor<8xf32>
      reducer(%a: tensor<f32>, %b: tensor<f32>) {
        %s = stablehlo.subtract %a, %b : tensor<f32>
        stablehlo.return %s : tensor<f32>
      }
    return %r : tensor<8xf32>
  }
}
