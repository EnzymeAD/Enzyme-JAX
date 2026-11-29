// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="strategy=mcts positions=top position-prior=uniform search-samples=4" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TOP --allow-empty
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="strategy=mcts positions=all position-prior=uniform search-samples=4" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=QUIET --allow-empty

// An option that only applies to one position mode warns when it is set where
// it has no effect, so it is not silently dropped.
// An explicit position-prior has nothing to order under positions=top.
// TOP: warning: distributed-search-strategies: position-prior only applies to positions=all and is ignored for 'top'

// An explicit position-prior under positions=all is valid, so nothing warns.
// QUIET-NOT: warning
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%a: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}, %b: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<4x4xf32> {
    %r = stablehlo.add %a, %b : tensor<4x4xf32>
    return %r : tensor<4x4xf32>
  }
}
