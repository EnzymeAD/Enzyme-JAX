// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-samples=20 search-seed=1" %s -o %t 2>%t.err
// RUN: FileCheck %s --input-file=%t
// RUN: FileCheck %s --check-prefix=ERR --allow-empty --input-file=%t.err
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-samples=20 search-seed=1 check-parts=all" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-samples=20 search-seed=1" --distributed-search-lowering-pipeline=check-lowered-units=true %s 2>&1 | FileCheck %s --check-prefix=LOWER --implicit-check-not=error --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term --implicit-check-not='{{^ +%.* = distributed\.(DistributedKernel|Collective)}}'

// ERR-NOT: error
// ERR-NOT: scored candidates failed

// The search prices a derivation unit from its fixed plan, so with
// derive-operators every candidate holding an fft unit is priced: the search
// fails outright on the first candidate it can't price (fail-on-bad-candidate),
// and the winner keeps the unit kernel. check-parts compares every candidate's
// units term by term with the kernels and edges their manifested plans become,
// and lowers each candidate. The winner's lowering manifests its unit, so no
// unit, distributed.Term, kernel or collective is left. It also checks each
// term kernel against the term the search priced (check-lowered-units), where
// a mismatch is an error.
// LOWER: check-lowered-units: unit {{[0-9]+}}: {{[1-9][0-9]*}} terms compared

// A 4x8 fft, length [8].
// CHECK: DistributedKernel
// CHECK: stablehlo.fft {{.*}}length = [8]
// CHECK: } {distributed.derivation_unit{{.*}}}
// PARTS-NOT: mismatch
// PARTS: check-parts lowered sums for search candidate uid={{[0-9]+}}
// PARTS-NOT: mismatch
// LOWER: stablehlo.fft
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// A 64-point fft, whose candidates bind its input pieces finer than the chosen
// string's (c0(16) as 2*2*4 or 2*8).
// CHECK: DistributedKernel
// CHECK: stablehlo.fft {{.*}}length = [64]
// CHECK: } {distributed.derivation_unit{{.*}}}
// PARTS-NOT: mismatch
// PARTS: check-parts lowered sums for search candidate uid={{[0-9]+}}
// PARTS-NOT: mismatch
// LOWER: stablehlo.fft
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
