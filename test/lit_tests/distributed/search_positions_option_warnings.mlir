// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="positions=top position-prior=uniform search-samples=4" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TOP --allow-empty
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="positions=all search-strategy=twostage search-samples=8 surrogate-train=4" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWOSTAGE --allow-empty
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="positions=all surrogate-prior=0.5 search-samples=4" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRIOR --allow-empty
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="positions=all position-prior=uniform search-samples=4" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=QUIET --allow-empty

// Options that only apply to one position mode or search configuration warn
// when they are set where they have no effect, so they are not silently dropped.
// An explicit position-prior has nothing to order under positions=top.
// TOP: warning: distributed-search-strategies: position-prior only applies to positions=all and is ignored for 'top'
// TOP-NOT: surrogate keys

// The surrogate keys decisions by axis and option index, which positions=all
// does not keep stable: twostage and a surrogate prior both warn.
// TWOSTAGE: warning: distributed-search-strategies: the surrogate keys decisions by axis and option index
// PRIOR: warning: distributed-search-strategies: the surrogate keys decisions by axis and option index

// An explicit position-prior and the default mcts under positions=all are both
// valid, so nothing warns.
// QUIET-NOT: warning
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%a: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}, %b: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<4x4xf32> {
    %r = stablehlo.add %a, %b : tensor<4x4xf32>
    return %r : tensor<4x4xf32>
  }
}
