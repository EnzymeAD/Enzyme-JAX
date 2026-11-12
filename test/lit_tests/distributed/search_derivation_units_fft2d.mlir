// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1" %s 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1 check-parts=all" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1" --distributed-search-lowering-pipeline %s 2>&1 | FileCheck %s --check-prefix=LOWER --implicit-check-not=error --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term --implicit-check-not='{{^ +%.* = distributed\.(DistributedKernel|Collective)}}'

// The search and lowering of an fft over two dimensions, apart from
// search_derivation_units.mlir to stay within the lit timeout. Its plan's
// relayouts group each fft dimension's atoms together, while a dft's output
// lists one dimension per atom: the manifest converts each dft's output into
// the relayout's input view before its edge, both for every candidate
// (check-parts) and on the winner.

// A 4x4 fft, length [4, 4].
// CHECK-NOT: error
// CHECK-NOT: scored candidates failed
// CHECK: DistributedKernel
// CHECK: stablehlo.fft {{.*}}length = [4, 4]
// CHECK: } {distributed.derivation_unit{{.*}}}
// PARTS-NOT: mismatch
// PARTS: check-parts lowered sums for search candidate uid={{[0-9]+}}
// PARTS-NOT: mismatch
// LOWER: stablehlo.fft
func.func @main(%a: tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4, 4] : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %0 : tensor<4x4xcomplex<f32>>
}
