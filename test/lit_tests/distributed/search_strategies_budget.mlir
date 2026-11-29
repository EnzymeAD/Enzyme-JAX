// RUN: rm -rf %t.mcts && mkdir -p %t.mcts
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.mcts module-name=testmod" --distributed-search-strategies="strategy=mcts search-samples=20 search-seed=1" %s -o /dev/null 2>/dev/null
// RUN: cat %t.mcts/testmod-*/Main/info.json | FileCheck %s --check-prefix=MCTS_BUDGET
// RUN: rm -rf %t.small && mkdir -p %t.small
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.small module-name=testmod" --distributed-search-strategies="strategy=mcts search-samples=5 search-seed=1" %s -o /dev/null 2>/dev/null
// RUN: cat %t.small/testmod-*/Main/info.json | FileCheck %s --check-prefix=MCTS_SMALL
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="strategy=mcts uct-backup=bogus" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BACKUP

// An MCTS iteration that lands on a finalized node already scored earlier reuses
// that score instead of running the lowering pipeline again. This fixture's tree
// has only about 12 leaves, so 20 iterations must revisit nodes (revisits are
// free) and num_candidates_scored (the real pipeline invocations) stays under
// the budget. See search_mcts_revisit_reuses_score.mlir for the invariant this
// protects: a revisited decision set never gets a second lowering pass or
// overwrites its candidate log entry.
// MCTS_BUDGET: "num_candidates_scored":{{[1-9]|1[0-9]}},

// 5 is below the leaf count, so the budget is what caps the number of scored
// candidates.
// MCTS_SMALL: "num_candidates_scored":{{[1-5]}},

// The backup mode is compared against one spelling, so an unknown value has to
// fail rather than silently selecting the default.
// BACKUP: unknown uct-backup 'bogus' (known: mean, max)

module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(
      %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg1: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
      -> (tensor<8x8xf32>) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<8x16xf32>, tensor<16x8xf32>) -> tensor<8x8xf32>
    return %0 : tensor<8x8xf32>
  }
}
