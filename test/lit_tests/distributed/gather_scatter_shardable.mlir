// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh16 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]"' --split-input-file --shardy-to-distributed-pipeline="dump-value-axes=true whole-program=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DUMP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh16 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]"' --split-input-file --shardy-to-distributed-pipeline="dump-operation-axes=true whole-program=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=OPS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh16 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]"' --split-input-file --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-rollouts=20 search-seed=0" --distributed-search-lowering-pipeline %s 2>/dev/null | FileCheck %s --check-prefix=LOWER

// Gather and scatter shard along the dimensions whose lowering needs no device
// position: offset (update window) dimensions the slice covers whole, index
// batch and explicit batch dimensions, except a scatter's index batch
// dimension, which would fill all but one device with the combiner's
// identity. A gather also shards along its collapsed table dimension, which
// its base case lowers with an owner mask. A scatter's indexed table dimension
// stays local at the op; local-edge-breaks keeps that local digit at the op's
// own edge, so the table itself stays shardable along it.

// An embedding lookup with i32 indices feeding a dot. The gather's result
// shares the indices' edge axis and the table's latent axis; the table's row
// axis is the gather's own.
// DUMP: ===== Logical Axes per Value =====
// DUMP-NEXT: %arg0 : {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%[[L:[0-9]+]]{{\]}}{{$}}
// DUMP-NEXT: %arg1 : {{\[}}%[[E:[0-9]+]]{{\]}} [] []{{$}}
// DUMP-NEXT: %arg2 : {{\[}}%[[L]]{{\]}} {{\[}}%{{[0-9]+}}{{\]}}{{$}}
// DUMP-NEXT: %{{[0-9]+}} : {{\[}}%[[E]]{{\]}} [] {{\[}}%[[L]]{{\]}}{{$}}
// DUMP: ===== End Logical Axes per Value =====

// The gather's factors are the edges, the indices' unit dimension, the
// latent, the table's rows and the index vector; all but the index vector are
// shardable.
// OPS: "stablehlo.gather"{{.*}} : {{\[}}%{{[0-9]+}}{{\]}} [] {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%{{[0-9]+}}{{\]}} []{{$}}

// LOWER-LABEL: module @gather_i32_indices
// LOWER: "stablehlo.gather"
// LOWER: stablehlo.dot_general
module @gather_i32_indices {
  func.func public @main(%emb: tensor<512x64xf32>, %ids: tensor<8x1x1xi32>, %w: tensor<64x64xf32>) -> tensor<8x1x64xf32> {
    %g = "stablehlo.gather"(%emb, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 64>}> : (tensor<512x64xf32>, tensor<8x1x1xi32>) -> tensor<8x1x64xf32>
    %y = stablehlo.dot_general %g, %w, contracting_dims = [2] x [0] : (tensor<8x1x64xf32>, tensor<64x64xf32>) -> tensor<8x1x64xf32>
    return %y : tensor<8x1x64xf32>
  }
}

// -----

// A scatter-add into a table feeding a dot. The scatter's result shares the
// table's and the updates' latent axis; its rows are local.
// DUMP: ===== Logical Axes per Value =====
// DUMP-NEXT: %arg0 : {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%[[L:[0-9]+]]{{\]}}{{$}}
// DUMP-NEXT: %arg1 : {{\[}}%{{[0-9]+}}{{\]}} []{{$}}
// DUMP-NEXT: %arg2 : {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%[[L]]{{\]}}{{$}}
// DUMP-NEXT: %arg3 : {{\[}}%[[L]]{{\]}} {{\[}}%{{[0-9]+}}{{\]}}{{$}}
// DUMP-NEXT: %{{[0-9]+}} : {{\[}}a{{[0-9]+}}(unshardable){{\]}} {{\[}}%[[L]]{{\]}}{{$}}
// DUMP: ===== End Logical Axes per Value =====

// The scatter's factors are the edges, the latent, the rows and the index
// vector; the edges and the rows are local.
// OPS: "stablehlo.scatter"{{.*}} : {{\[}}a{{[0-9]+}}(unshardable){{\]}} {{\[}}%{{[0-9]+}}{{\]}} {{\[}}a{{[0-9]+}}(unshardable){{\]}} []{{$}}

// LOWER-LABEL: module @scatter_i32_indices
// LOWER: "stablehlo.scatter"
// LOWER: stablehlo.dot_general
module @scatter_i32_indices {
  func.func public @main(%table: tensor<512x64xf32>, %ids: tensor<8x1xi32>, %upd: tensor<8x64xf32>, %w: tensor<64x64xf32>) -> tensor<512x64xf32> {
    %s = "stablehlo.scatter"(%table, %ids, %upd) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %r : tensor<f32>
    }) : (tensor<512x64xf32>, tensor<8x1xi32>, tensor<8x64xf32>) -> tensor<512x64xf32>
    %y = stablehlo.dot_general %s, %w, contracting_dims = [1] x [0] : (tensor<512x64xf32>, tensor<64x64xf32>) -> tensor<512x64xf32>
    return %y : tensor<512x64xf32>
  }
}

// -----

// A gather batched over its operand and indices, as a vmapped graph network
// is. The batch axis runs through the table, the indices and the result,
// along with the edge and latent axes; the table's row axis is the gather's
// own.
// DUMP: ===== Logical Axes per Value =====
// DUMP-NEXT: %arg0 : {{\[}}%[[B:[0-9]+]]{{\]}} {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%[[L:[0-9]+]]{{\]}}{{$}}
// DUMP-NEXT: %arg1 : {{\[}}%[[B]]{{\]}} {{\[}}%[[E:[0-9]+]]{{\]}} []{{$}}
// DUMP-NEXT: %arg2 : {{\[}}%[[L]]{{\]}} {{\[}}%{{[0-9]+}}{{\]}}{{$}}
// DUMP-NEXT: %{{[0-9]+}} : {{\[}}%[[B]]{{\]}} {{\[}}%[[E]]{{\]}} {{\[}}%[[L]]{{\]}}{{$}}
// DUMP: ===== End Logical Axes per Value =====

// OPS: "stablehlo.gather"{{.*}} : {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%{{[0-9]+}}{{\]}} []{{$}}

// LOWER-LABEL: module @gather_explicit_batch
// LOWER: "stablehlo.gather"
// LOWER: stablehlo.dot_general
module @gather_explicit_batch {
  func.func public @main(%table: tensor<4x512x64xf32>, %ids: tensor<4x8x1xi32>, %w: tensor<64x64xf32>) -> tensor<4x8x64xf32> {
    %g = "stablehlo.gather"(%table, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 64>}> : (tensor<4x512x64xf32>, tensor<4x8x1xi32>) -> tensor<4x8x64xf32>
    %y = stablehlo.dot_general %g, %w, contracting_dims = [2] x [0] : (tensor<4x8x64xf32>, tensor<64x64xf32>) -> tensor<4x8x64xf32>
    return %y : tensor<4x8x64xf32>
  }
}

// -----

// A scatter-add batched over its operand, indices and updates. The batch and
// latent axes run through the scatter; its row and edge factors are local, so
// the indices' and the updates' edge axes stay apart and only the tensors
// themselves can shard along them.
// DUMP: ===== Logical Axes per Value =====
// DUMP-NEXT: %arg0 : {{\[}}%[[B:[0-9]+]]{{\]}} {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%[[L:[0-9]+]]{{\]}}{{$}}
// DUMP-NEXT: %arg1 : {{\[}}%[[B]]{{\]}} {{\[}}%{{[0-9]+}}{{\]}} []{{$}}
// DUMP-NEXT: %arg2 : {{\[}}%[[B]]{{\]}} {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%[[L]]{{\]}}{{$}}
// DUMP: %{{[0-9]+}} : {{\[}}%[[B]]{{\]}} {{\[}}a{{[0-9]+}}(unshardable){{\]}} {{\[}}%[[L]]{{\]}}{{$}}
// DUMP: ===== End Logical Axes per Value =====

// OPS: "stablehlo.scatter"{{.*}} : {{\[}}%{{[0-9]+}}{{\]}} {{\[}}a{{[0-9]+}}(unshardable){{\]}} {{\[}}%{{[0-9]+}}{{\]}} {{\[}}a{{[0-9]+}}(unshardable){{\]}} []{{$}}

// LOWER-LABEL: module @scatter_add_explicit_batch
// LOWER: "stablehlo.scatter"
// LOWER: stablehlo.dot_general
module @scatter_add_explicit_batch {
  func.func public @main(%table: tensor<4x512x64xf32>, %ids: tensor<4x8x1xi32>, %upd: tensor<4x8x64xf32>, %w: tensor<64x64xf32>) -> tensor<4x512x64xf32> {
    %s = "stablehlo.scatter"(%table, %ids, %upd) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [2], inserted_window_dims = [1], input_batching_dims = [0], scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [1], index_vector_dim = 2>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %r : tensor<f32>
    }) : (tensor<4x512x64xf32>, tensor<4x8x1xi32>, tensor<4x8x64xf32>) -> tensor<4x512x64xf32>
    %y = stablehlo.dot_general %s, %w, contracting_dims = [2] x [0] : (tensor<4x512x64xf32>, tensor<64x64xf32>) -> tensor<4x512x64xf32>
    return %y : tensor<4x512x64xf32>
  }
}

// -----

// An overwrite scatter with unique, sorted i64 indices, as a field update
// writes: its combiner isn't a reduction, so its edge factor stays local like
// a scatter-add's, and so does its row factor.
// DUMP: ===== Logical Axes per Value =====
// DUMP-NEXT: %arg0 : {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%[[L:[0-9]+]]{{\]}}{{$}}
// DUMP-NEXT: %arg1 : {{\[}}%{{[0-9]+}}{{\]}} []{{$}}
// DUMP-NEXT: %arg2 : {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%[[L]]{{\]}}{{$}}
// DUMP: %{{[0-9]+}} : {{\[}}a{{[0-9]+}}(unshardable){{\]}} {{\[}}%[[L]]{{\]}}{{$}}
// DUMP: ===== End Logical Axes per Value =====

// OPS: "stablehlo.scatter"{{.*}} : {{\[}}a{{[0-9]+}}(unshardable){{\]}} {{\[}}%{{[0-9]+}}{{\]}} {{\[}}a{{[0-9]+}}(unshardable){{\]}} []{{$}}

// LOWER-LABEL: module @scatter_overwrite_unique_i64_indices
// LOWER: "stablehlo.scatter"
// LOWER: stablehlo.dot_general
module @scatter_overwrite_unique_i64_indices {
  func.func public @main(%field: tensor<512x64xf32>, %ids: tensor<8x1xi64>, %upd: tensor<8x64xf32>, %w: tensor<64x64xf32>) -> tensor<512x64xf32> {
    %s = "stablehlo.scatter"(%field, %ids, %upd) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = true, unique_indices = true}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      stablehlo.return %b : tensor<f32>
    }) : (tensor<512x64xf32>, tensor<8x1xi64>, tensor<8x64xf32>) -> tensor<512x64xf32>
    %y = stablehlo.dot_general %s, %w, contracting_dims = [1] x [0] : (tensor<512x64xf32>, tensor<64x64xf32>) -> tensor<512x64xf32>
    return %y : tensor<512x64xf32>
  }
}

// -----

// A gather whose result feeds a sharding constraint converts.
// DUMP: ===== Logical Axes per Value =====
// DUMP: ===== End Logical Axes per Value =====
// LOWER-LABEL: module @gather_feeds_sharding_constraint
// LOWER: "stablehlo.gather"
module @gather_feeds_sharding_constraint {
  sdy.mesh @mesh = <["x"=4]>
  func.func public @main(%emb: tensor<512x64xf32>, %ids: tensor<8x1x1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>}, %w: tensor<64x64xf32>) -> tensor<8x1x64xf32> {
    %g = "stablehlo.gather"(%emb, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 64>}> : (tensor<512x64xf32>, tensor<8x1x1xi32>) -> tensor<8x1x64xf32>
    %c = sdy.sharding_constraint %g <@mesh, [{}, {}, {"x"}]> : tensor<8x1x64xf32>
    %y = stablehlo.dot_general %c, %w, contracting_dims = [2] x [0] : (tensor<8x1x64xf32>, tensor<64x64xf32>) -> tensor<8x1x64xf32>
    return %y : tensor<8x1x64xf32>
  }
}

// -----

// A custom rule that leaves the table's rows pass-through rather than a
// reduction can't open them: a held pass-through rows factor would leave the
// result full, so the gather's base case wouldn't take it, and Shardy would
// read the rows at their global indices. The rows (first factor) stay
// unshardable.
// OPS: "stablehlo.gather"{{.*}} : {{\[}}a{{[0-9]+}}(unshardable){{\]}} {{\[}}%{{[0-9]+}}{{\]}} {{\[}}%{{[0-9]+}}{{\]}} []{{$}}

// LOWER-LABEL: module @gather_custom_rule_pass_through_rows
// LOWER: "stablehlo.gather"
// LOWER: stablehlo.dot_general
module @gather_custom_rule_pass_through_rows {
  func.func public @main(%emb: tensor<512x64xf32>, %ids: tensor<8x1xi32>, %w: tensor<64x64xf32>) -> tensor<8x64xf32> {
    %g = "stablehlo.gather"(%emb, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 64>}> {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [k, l])->([k, j]) {i=512, j=64, k=8, l=1}, custom>} : (tensor<512x64xf32>, tensor<8x1xi32>) -> tensor<8x64xf32>
    %y = stablehlo.dot_general %g, %w, contracting_dims = [1] x [0] : (tensor<8x64xf32>, tensor<64x64xf32>) -> tensor<8x64xf32>
    return %y : tensor<8x64xf32>
  }
}
