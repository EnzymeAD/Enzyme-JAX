// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=3 check-parts=all disable-verifier=false positions=all" %s -o /dev/null 2>&1 | FileCheck %s --allow-empty --implicit-check-not=error --implicit-check-not=mismatch --implicit-check-not="candidates failed"
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=8 positions=all" --distributed-search-lowering-pipeline %s 2>&1 | FileCheck %s --check-prefix=LOWER --implicit-check-not=error --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term

// An fft, a pointwise product, and an inverse fft over one 4096-point axis, so
// the product's kernel shares that axis with both ffts. Digit placement as in
// search_positions.mlir.
// CHECK: check-parts lowered sums for search candidate
// LOWER: stablehlo.fft
// LOWER: stablehlo.multiply
// LOWER: stablehlo.fft
func.func @main(%a: tensor<4096xcomplex<f32>>, %b: tensor<4096xcomplex<f32>>) -> tensor<4096xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4096] : (tensor<4096xcomplex<f32>>) -> tensor<4096xcomplex<f32>>
  %1 = stablehlo.multiply %0, %b : tensor<4096xcomplex<f32>>
  %2 = stablehlo.fft %1, type = IFFT, length = [4096] : (tensor<4096xcomplex<f32>>) -> tensor<4096xcomplex<f32>>
  return %2 : tensor<4096xcomplex<f32>>
}

