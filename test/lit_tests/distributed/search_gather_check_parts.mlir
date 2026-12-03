// An embedding lookup feeding a dot, searched on a 2x2 mesh where the table's
// rows may be held, so plans include gathers that reduce over held rows,
// which their base case lowers. check-parts=all compares every evaluated
// plan's parts with its lowered IR. The second RUN lowers the search's winner
// through the whole pipeline and verifies it.

// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="check-parts=all search-rollouts=20 search-seed=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS --implicit-check-not=mismatch --implicit-check-not=error
// PARTS: remark: distributed-search-strategies: check-parts lowered sums for search candidate uid={{[0-9]+}}

// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=20 search-seed=1" --distributed-search-lowering-pipeline %s | FileCheck %s --check-prefix=LOWER
// LOWER: "stablehlo.gather"
// LOWER: stablehlo.dot_general

func.func public @main(%table: tensor<512x64xf32>, %ids: tensor<8x1xi32>, %w: tensor<64x64xf32>) -> tensor<8x64xf32> {
  %g = "stablehlo.gather"(%table, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 64>}> : (tensor<512x64xf32>, tensor<8x1xi32>) -> tensor<8x64xf32>
  %y = stablehlo.dot_general %g, %w, contracting_dims = [1] x [0] : (tensor<8x64xf32>, tensor<64x64xf32>) -> tensor<8x64xf32>
  return %y : tensor<8x64xf32>
}
