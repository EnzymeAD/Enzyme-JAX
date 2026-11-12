// RUN: enzymexlamlir-opt --shardy-to-distributed-pipeline --cse --canonicalize %s | FileCheck %s --check-prefix=INPUT
// RUN: enzymexlamlir-opt --shardy-to-distributed-pipeline --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1" %s | FileCheck %s --check-prefix=SEARCH

// The pipeline's CSE deletes the unused GetPhysicalMeshAxes, so the search
// input has only the PhysicalMesh.
// INPUT-NOT: GetPhysicalMeshAxes
// INPUT: distributed.PhysicalMesh @mesh2

// The search builds one GetPhysicalMeshAxes from the PhysicalMesh and
// completes.
// SEARCH: distributed.GetPhysicalMeshAxes @mesh2
// SEARCH-NOT: GetPhysicalMeshAxes
// SEARCH: distributed.DistributedKernel
module @exponential {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}
  func.func @main(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
    %y = stablehlo.exponential %x : tensor<8x8xf32>
    return %y : tensor<8x8xf32>
  }
}
