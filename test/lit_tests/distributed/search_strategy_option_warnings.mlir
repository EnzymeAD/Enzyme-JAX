// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --sdy-propagation-pipeline --shardy-to-distributed-pipeline --cse --canonicalize --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --distributed-search-strategies="beam-size=4 search-samples=4" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DEFAULT
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --sdy-propagation-pipeline --shardy-to-distributed-pipeline --cse --canonicalize --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --distributed-search-strategies="search-strategy=beam beam-size=4 mcts-greedy-complete-after=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BEAM
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --sdy-propagation-pipeline --shardy-to-distributed-pipeline --cse --canonicalize --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --distributed-search-strategies="search-strategy=mcts search-samples=4" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MCTS --allow-empty

// Options that only one search strategy reads warn when another strategy
// runs, so an option meant for one search is not silently dropped by another.
// The default strategy is mcts, so beam-size without search-strategy warns.
// DEFAULT: warning: distributed-search-strategies: beam-size only applies to search-strategy=beam and is ignored for 'mcts'

// MCTS-NOT: warning

// BEAM-NOT: beam-size only applies
// BEAM: warning: distributed-search-strategies: mcts-greedy-complete-after only applies to search-strategy=mcts and is ignored for 'beam'
// BEAM-NOT: beam-size only applies
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%a: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}, %b: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<4x4xf32> {
    %r = stablehlo.add %a, %b : tensor<4x4xf32>
    return %r : tensor<4x4xf32>
  }
}
