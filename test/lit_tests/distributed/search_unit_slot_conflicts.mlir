// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=12 check-parts=all disable-verifier=false" %s 2>&1 | FileCheck %s --implicit-check-not=error --implicit-check-not=mismatch

// A derivation unit's slots conflict only where its chosen string says, so the
// search may bind one physical mesh factor to an input slot and an output slot
// of an fft. Every candidate it scores must still price, and its parts must
// match the lowered kernels and collectives, with that sharing allowed. The
// size is one where sharding the fft pays. The op verifier runs on the bound
// candidates (disable-verifier=false); nothing here may print an error or a
// mismatch.
// CHECK: check-parts lowered sums for search candidate
// CHECK: } {distributed.derivation_unit, distributed.slot_conflicts =
// CHECK-NOT: scored candidates failed
func.func @main(%a: tensor<4096xcomplex<f32>>) -> tensor<4096xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4096] : (tensor<4096xcomplex<f32>>) -> tensor<4096xcomplex<f32>>
  return %0 : tensor<4096xcomplex<f32>>
}
