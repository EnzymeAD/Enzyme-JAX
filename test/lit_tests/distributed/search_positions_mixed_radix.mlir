// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-seed=1 search-samples=1 positions=all log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s

// A symbol whose extent is not a prime power (12) is decided as under
// positions=top, so its first decision offers one chunk per free physical
// factor rather than position-placed chunks.
// CHECK: parent at axis depth 0 of 1, extent remaining 12
// CHECK: took chunk
// CHECK-NOT: placed the chunk
func.func @main(%a: tensor<12xf32>, %b: tensor<12xf32>) -> tensor<12xf32> {
  %0 = stablehlo.add %a, %b : tensor<12xf32>
  return %0 : tensor<12xf32>
}
