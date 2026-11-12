// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]"' --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1 check-parts=all" %s -o /dev/null 2>&1 | FileCheck %s

// A search on the 16-device mesh, whose axes have extent 4: each unit's plan
// is placed on prime mesh digits (radix-2 atoms, two digits per axis), and the
// lowered parts of every candidate sum to what the search priced.
// CHECK-NOT: error
// CHECK-NOT: mismatch
// CHECK: check-parts lowered sums for search candidate uid={{[0-9]+}}
// CHECK-NOT: mismatch
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
