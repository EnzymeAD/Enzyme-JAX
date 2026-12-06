// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives %s | FileCheck %s

// A reduction whose every use reads one layout other than the producer's is a
// single collective into that layout, feeding the uses directly, so the search
// prices it as the one collective the lowering emits (a reduce-scatter when
// the consumer holds a reduced digit). With uses in two layouts the reduction
// keeps the producer's layout and each other layout gets its own relayout.

// A scatter-add read only by a row reverse reduces straight into its layout.
// CHECK-LABEL: module @fused_scatter_feeds_reverse
// CHECK: %[[PRODUCER:.+]] = "stablehlo.scatter"
// CHECK: %[[LOCAL:.+]] = distributed.CastGlobalToLocal %[[PRODUCER]] axes (%[[PRODUCER_ROWS:[0-9]+]] :
// CHECK-NEXT: %[[REDUCE:.+]] = distributed.Collective %[[LOCAL]] {{.+}} reduces (%{{.+}})
// CHECK: %[[REDUCED:.+]] = distributed.Await %[[REDUCE]]
// CHECK-NEXT: %[[GLOBAL:.+]] = distributed.CastLocalToGlobal %[[REDUCED]]
// CHECK-NOT: axes (%[[PRODUCER_ROWS]] :
// CHECK-NEXT: stablehlo.reverse %[[GLOBAL]], dims = [0]
module @fused_scatter_feeds_reverse {
  func.func @main(%table: tensor<512x64xf32>, %ids: tensor<8x1xi32>, %upd: tensor<8x64xf32>) -> tensor<512x64xf32> {
    %s = "stablehlo.scatter"(%table, %ids, %upd) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %r : tensor<f32>
    }) : (tensor<512x64xf32>, tensor<8x1xi32>, tensor<8x64xf32>) -> tensor<512x64xf32>
    %p = stablehlo.reverse %s, dims = [0] : tensor<512x64xf32>
    return %p : tensor<512x64xf32>
  }
}

// -----

// A contraction read only by a row reverse reduces straight into its layout.
// CHECK-LABEL: module @fused_dot_feeds_reverse
// CHECK: %[[PRODUCER:.+]] = stablehlo.dot_general
// CHECK: %[[LOCAL:.+]] = distributed.CastGlobalToLocal %[[PRODUCER]] axes (%[[PRODUCER_ROWS:[0-9]+]] :
// CHECK-NEXT: %[[REDUCE:.+]] = distributed.Collective %[[LOCAL]] {{.+}} reduces (%{{.+}})
// CHECK: %[[REDUCED:.+]] = distributed.Await %[[REDUCE]]
// CHECK-NEXT: %[[GLOBAL:.+]] = distributed.CastLocalToGlobal %[[REDUCED]]
// CHECK-NOT: axes (%[[PRODUCER_ROWS]] :
// CHECK-NEXT: stablehlo.reverse %[[GLOBAL]], dims = [0]
module @fused_dot_feeds_reverse {
  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %p = stablehlo.reverse %a, dims = [0] : tensor<4x4xf32>
    return %p : tensor<4x4xf32>
  }
}

// -----

// A contraction read in two layouts keeps its own and relayouts for each.
// CHECK-LABEL: module @negative_two_conflicting_layouts
// CHECK: stablehlo.dot_general
// CHECK: %[[REDUCE:.+]] = distributed.Collective {{.+}} reduces (%{{.+}})
// CHECK: %[[REDUCED:.+]] = distributed.Await %[[REDUCE]]
// CHECK-NEXT: %[[GLOBAL:.+]] = distributed.CastLocalToGlobal %[[REDUCED]]
// CHECK-NEXT: %[[RELOCAL:.+]] = distributed.CastGlobalToLocal %[[GLOBAL]]
// CHECK-NEXT: %[[RELAYOUT:.+]] = distributed.Collective %[[RELOCAL]] {{.+}} reduces ()
// CHECK-NEXT: %[[MOVED:.+]] = distributed.Await %[[RELAYOUT]]
// CHECK-NEXT: %[[READ:.+]] = distributed.CastLocalToGlobal %[[MOVED]]
// CHECK-NEXT: stablehlo.reverse %[[READ]], dims = [0]
// CHECK: distributed.Collective %[[RELOCAL]] {{.+}} reduces ()
// CHECK: stablehlo.reverse %{{.+}}, dims = [1]
module @negative_two_conflicting_layouts {
  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %p = stablehlo.reverse %a, dims = [0] : tensor<4x4xf32>
    %q = stablehlo.reverse %a, dims = [1] : tensor<4x4xf32>
    return %p, %q : tensor<4x4xf32>, tensor<4x4xf32>
  }
}

// -----

// A contraction also returned in its own layout keeps it and relayouts.
// CHECK-LABEL: module @negative_returned_and_read
// CHECK: stablehlo.dot_general
// CHECK: %[[REDUCE:.+]] = distributed.Collective {{.+}} reduces (%{{.+}})
// CHECK: %[[REDUCED:.+]] = distributed.Await %[[REDUCE]]
// CHECK-NEXT: %[[GLOBAL:.+]] = distributed.CastLocalToGlobal %[[REDUCED]]
// CHECK-NEXT: %[[RELOCAL:.+]] = distributed.CastGlobalToLocal %[[GLOBAL]]
// CHECK-NEXT: %[[RELAYOUT:.+]] = distributed.Collective %[[RELOCAL]] {{.+}} reduces ()
// CHECK-NEXT: %[[MOVED:.+]] = distributed.Await %[[RELAYOUT]]
// CHECK-NEXT: %[[READ:.+]] = distributed.CastLocalToGlobal %[[MOVED]]
// CHECK-NEXT: stablehlo.reverse %[[READ]], dims = [0]
module @negative_returned_and_read {
  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %p = stablehlo.reverse %a, dims = [0] : tensor<4x4xf32>
    return %a, %p : tensor<4x4xf32>, tensor<4x4xf32>
  }
}
