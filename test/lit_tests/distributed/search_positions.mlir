// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=8 check-parts=all disable-verifier=false positions=all" %s -o /dev/null 2>&1 | FileCheck %s --allow-empty --implicit-check-not=error --implicit-check-not=mismatch --implicit-check-not="candidates failed"
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=8 positions=all" --distributed-search-lowering-pipeline %s 2>&1 | FileCheck %s --check-prefix=LOWER --implicit-check-not=error --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term

// With positions=all, a chunk of mesh digits may sit anywhere in its symbol,
// so a symbol can read local, mesh, local. The test checks that:
//  - every scored candidate prices, and its parts match the lowered kernels and
//    collectives (check-parts),
//  - the winner lowers.
// Which positions the search visits is not pinned.

// A 4096-point fft. 4096 = 2^12 is a prime power, so its digits can be placed freely.
// CHECK: check-parts lowered sums for search candidate
// LOWER: stablehlo.fft
func.func @main(%a: tensor<4096xcomplex<f32>>) -> tensor<4096xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4096] : (tensor<4096xcomplex<f32>>) -> tensor<4096xcomplex<f32>>
  return %0 : tensor<4096xcomplex<f32>>
}

// -----

// A symbol whose extent is not a prime power (12) is decided as under positions=top.
// CHECK: check-parts lowered sums for search candidate
// LOWER: stablehlo.add
func.func @main(%a: tensor<12xf32>, %b: tensor<12xf32>) -> tensor<12xf32> {
  %0 = stablehlo.add %a, %b : tensor<12xf32>
  return %0 : tensor<12xf32>
}
