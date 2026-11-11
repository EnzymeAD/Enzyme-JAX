// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=3 check-parts=all disable-verifier=false positions=all" %s -o /dev/null 2>&1 | FileCheck %s --allow-empty --implicit-check-not=error --implicit-check-not=mismatch --implicit-check-not="candidates failed"
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=8 positions=all" --distributed-search-lowering-pipeline %s 2>&1 | FileCheck %s --check-prefix=LOWER --implicit-check-not=error --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term

// A two-dimensional fft: both of its axes are prime powers, so each axis's mesh
// digits can be placed freely, and the two axes' placements interact through the
// one kernel. Candidates must price, their parts must match the lowered kernels
// and collectives (check-parts), and the winner lowers. Which placements the
// search visits is not pinned.
// CHECK: check-parts lowered sums for search candidate
// LOWER: stablehlo.fft
func.func @main(%a: tensor<32x32xcomplex<f32>>) -> tensor<32x32xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [32, 32] : (tensor<32x32xcomplex<f32>>) -> tensor<32x32xcomplex<f32>>
  return %0 : tensor<32x32xcomplex<f32>>
}
