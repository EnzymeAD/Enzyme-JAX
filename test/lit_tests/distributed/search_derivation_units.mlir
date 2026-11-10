// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=beam beam-size=8" %s 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-strategy=beam beam-size=8 check-parts=2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS

// The search prices a derivation unit from its fixed plan, so with
// derive-operators every candidate holding an fft unit is priced: the search
// fails outright on the first candidate it can't price (fail-on-bad-candidate),
// and the winner keeps the unit kernel, which isn't lowered yet. check-parts
// compares a candidate holding a unit on its readings only.

// A 4x8 fft, length [8].
// CHECK-NOT: error
// CHECK-NOT: scored candidates failed
// CHECK: DistributedKernel
// CHECK: stablehlo.fft {{.*}}length = [8]
// CHECK: } {distributed.derivation_unit}
// PARTS: check-parts compares search candidate uid={{[0-9]+}} on its readings only: it holds a derivation unit
// PARTS-NOT: mismatch
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// A 64-point fft, whose candidates bind its input pieces finer than the chosen
// string's (c0(16) as 2*2*4 or 2*8).
// CHECK-NOT: error
// CHECK-NOT: scored candidates failed
// CHECK: DistributedKernel
// CHECK: stablehlo.fft {{.*}}length = [64]
// CHECK: } {distributed.derivation_unit}
// PARTS: check-parts compares search candidate uid={{[0-9]+}} on its readings only: it holds a derivation unit
// PARTS-NOT: mismatch
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
