// A scatter-add into a table feeding a dot, searched on a 2x2 mesh where the
// table's rows and the updates' edges may be held, so plans include scatters
// that hold their rows or reduce over held edges, which their base case
// lowers. check-parts=all compares every evaluated plan's parts with its
// lowered IR. The output is joined onto one line so that a check can stay
// within one remark: some evaluated plan reduces the scatter's result over a
// mesh digit (an atomized collective at the scatter with a reduction group),
// so the base case for held edges was among those compared. The second RUN
// lowers the search's winner through the whole pipeline and verifies it.

// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="check-parts=all search-rollouts=20 search-seed=1" %s -o /dev/null 2>&1 | tr '\n' '|' | FileCheck %s --check-prefix=PARTS --implicit-check-not=mismatch --implicit-check-not=error
// PARTS: remark: distributed-search-strategies: check-parts lowered sums for search candidate uid={{[0-9]+}}
// PARTS: reduction0: mesh{{[^^]*}}%s = "stablehlo.scatter"

// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=20 search-seed=1" --distributed-search-lowering-pipeline %s | FileCheck %s --check-prefix=LOWER
// LOWER: "stablehlo.scatter"
// LOWER: stablehlo.dot_general

func.func public @main(%table: tensor<64x16xf32>, %ids: tensor<8x1xi32>, %upd: tensor<8x16xf32>, %w: tensor<16x16xf32>) -> tensor<64x16xf32> {
  %s = "stablehlo.scatter"(%table, %ids, %upd) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %r = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }) : (tensor<64x16xf32>, tensor<8x1xi32>, tensor<8x16xf32>) -> tensor<64x16xf32>
  %y = stablehlo.dot_general %s, %w, contracting_dims = [1] x [0] : (tensor<64x16xf32>, tensor<16x16xf32>) -> tensor<64x16xf32>
  return %y : tensor<64x16xf32>
}
