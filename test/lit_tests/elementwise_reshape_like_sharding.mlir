// RUN: enzymexlamlir-opt --enzyme-hlo-opt="passses=4194304" --split-input-file %s | FileCheck %s
// RUN: enzymexlamlir-opt --enzyme-hlo-opt="passses=4194304" --sdy-insert-explicit-reshards="enable-full-version=true" --split-input-file %s | FileCheck %s --check-prefix=RESHARD

// Sharded broadcast_in_dim + elementwise op: the hoisted add keeps the 1D
// input sharding and the broadcast keeps the 2D output sharding (no rank
// mismatch and no inserted reshard).
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @sharded_bcast_add(
      %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
      %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
      -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
    %2 = stablehlo.add %0, %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xf32>
    return %2 : tensor<4x8xf32>
  }
}

// CHECK-LABEL: func.func @sharded_bcast_add
// CHECK-NEXT:    %[[ADD:.+]] = stablehlo.add %arg0, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<4xf32>
// CHECK-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[ADD]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:    return %[[BCAST]]

// RESHARD-LABEL: func.func @sharded_bcast_add
// RESHARD-NOT:   sdy.reshard
// RESHARD:       stablehlo.add %arg0, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<4xf32>
// RESHARD-NEXT:  stablehlo.broadcast_in_dim %{{.+}}, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}

// -----

// Inherent properties (such as compare direction and compare_type) are
// preserved while discardable shardings are mapped to the matching rank.
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @sharded_bcast_compare(
      %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
      %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
      -> (tensor<4x8xi1> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
    %2 = stablehlo.compare LT, %0, %1, TOTALORDER {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
    return %2 : tensor<4x8xi1>
  }
}

// CHECK-LABEL: func.func @sharded_bcast_compare
// CHECK-NEXT:    %[[CMP:.+]] = stablehlo.compare LT, %arg0, %arg1, TOTALORDER {{{.*}}sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// CHECK-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[CMP]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xi1>) -> tensor<4x8xi1>
// CHECK-NEXT:    return %[[BCAST]]

// RESHARD-LABEL: func.func @sharded_bcast_compare
// RESHARD-NOT:   sdy.reshard
// RESHARD:       stablehlo.compare LT, %arg0, %arg1, TOTALORDER

// -----

// Sharded reshape + elementwise op where op has a different sharding from the
// operand reshapes: the new reshape keeps op's sharding, not operandOp's.
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @sharded_reshape_op_sharding_preserved(
      %arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %arg1: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
      -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) {
    %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
    %1 = stablehlo.reshape %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
    %2 = stablehlo.add %0, %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<32xf32>
    return %2 : tensor<32xf32>
  }
}

// CHECK-LABEL: func.func @sharded_reshape_op_sharding_preserved
// CHECK-NEXT:    %[[ADD:.+]] = stablehlo.add %arg0, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xf32>
// CHECK-NEXT:    %[[R:.+]] = stablehlo.reshape %[[ADD]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
// CHECK-NEXT:    return %[[R]]

// RESHARD-LABEL: func.func @sharded_reshape_op_sharding_preserved
// RESHARD:       stablehlo.add %arg0, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xf32>
// RESHARD:       stablehlo.reshape %{{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>}

// -----

// Negative: operandOp is sharded while op is unannotated (ambiguous between
// open pre-propagation and replicated post-propagation) -> must bail out.
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @operand_sharding_only_bails(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4x8xf32> {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
    %2 = stablehlo.add %0, %1 : tensor<4x8xf32>
    return %2 : tensor<4x8xf32>
  }
}

// CHECK-LABEL: func.func @operand_sharding_only_bails
// CHECK:         stablehlo.broadcast_in_dim %arg0
// CHECK:         stablehlo.broadcast_in_dim %arg1
// CHECK:         stablehlo.add

// RESHARD-LABEL: func.func @operand_sharding_only_bails
// RESHARD:       stablehlo.add

// -----

// Negative: conflicting input shardings (including mixed sharded + unsharded)
// must not rewrite.
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @conflicting_parent_shardings(
      %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
      %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
      -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
    %2 = stablehlo.add %0, %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x8xf32>
    return %2 : tensor<4x8xf32>
  }
}

// CHECK-LABEL: func.func @conflicting_parent_shardings
// CHECK:         stablehlo.broadcast_in_dim %arg0
// CHECK:         stablehlo.broadcast_in_dim %arg1
// CHECK:         stablehlo.add

// RESHARD-LABEL: func.func @conflicting_parent_shardings
// RESHARD:       stablehlo.add

// -----

// Negative: cross-mesh mismatch between parent and op must not move elemOp
// onto a different mesh.
module {
  sdy.mesh @mesh0 = <["x"=2]>
  sdy.mesh @mesh1 = <["x"=2, "y"=2]>
  func.func @cross_mesh_bails(
      %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh0, [{"x"}]>},
      %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh0, [{"x"}]>})
      -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh1, [{"x"}, {"y"}]>}) {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh1, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh1, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x8xf32>
    %2 = stablehlo.add %0, %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh1, [{"x"}, {"y"}]>]>} : tensor<4x8xf32>
    return %2 : tensor<4x8xf32>
  }
}

// CHECK-LABEL: func.func @cross_mesh_bails
// CHECK:         stablehlo.broadcast_in_dim %arg0
// CHECK:         stablehlo.broadcast_in_dim %arg1
// CHECK:         stablehlo.add

// RESHARD-LABEL: func.func @cross_mesh_bails
// RESHARD:       stablehlo.add

// -----

// Negative: mhlo.sharding and mhlo.frontend_attributes must not be copied or
// dropped across a rank change.
module {
  func.func @mhlo_attrs_bail(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] {mhlo.sharding = "{devices=[2,2]<=[4]}"} : (tensor<4xf32>) -> tensor<4x8xf32>
    %1 = stablehlo.broadcast_in_dim %arg1, dims = [0] {mhlo.sharding = "{devices=[2,2]<=[4]}"} : (tensor<4xf32>) -> tensor<4x8xf32>
    %2 = stablehlo.add %0, %1 {mhlo.sharding = "{devices=[2,2]<=[4]}"} : tensor<4x8xf32>

    %3 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %4 = stablehlo.broadcast_in_dim %arg1, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %5 = stablehlo.multiply %3, %4 {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{}, {}]>]>"}} : tensor<4x8xf32>
    return %2, %5 : tensor<4x8xf32>, tensor<4x8xf32>
  }
}

// CHECK-LABEL: func.func @mhlo_attrs_bail
// CHECK:         stablehlo.broadcast_in_dim %arg0, dims = [0] {mhlo.sharding
// CHECK:         stablehlo.add {{.*}} {mhlo.sharding
// CHECK:         stablehlo.multiply {{.*}} {mhlo.frontend_attributes

// RESHARD-LABEL: func.func @mhlo_attrs_bail
// RESHARD:       stablehlo.add {{.*}} {mhlo.sharding
// RESHARD:       stablehlo.multiply {{.*}} {mhlo.frontend_attributes

// -----

// Negative: sharded ops inside sdy.manual_computation bail out conservatively.
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @manual_computation_bails(
      %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
      %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
      -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %0 = sdy.manual_computation(%arg0, %arg1)
        in_shardings=[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>]
        out_shardings=[<@mesh, [{"x"}, {"y"}]>]
        manual_axes={"x"} (%a: tensor<2xf32>, %b: tensor<2xf32>) {
      %b0 = stablehlo.broadcast_in_dim %a, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<2xf32>) -> tensor<2x8xf32>
      %b1 = stablehlo.broadcast_in_dim %b, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<2xf32>) -> tensor<2x8xf32>
      %add = stablehlo.add %b0, %b1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<2x8xf32>
      sdy.return %add : tensor<2x8xf32>
    } : (tensor<4xf32>, tensor<4xf32>) -> tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}

// CHECK-LABEL: func.func @manual_computation_bails
// CHECK:         stablehlo.broadcast_in_dim %arg2
// CHECK:         stablehlo.broadcast_in_dim %arg3
// CHECK:         stablehlo.add

// RESHARD-LABEL: func.func @manual_computation_bails
// RESHARD:       stablehlo.add
