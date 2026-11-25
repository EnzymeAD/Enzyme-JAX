// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1,3" %s -o /dev/null 2>&1 | FileCheck %s

// digits_unit_slot_conflicts: a derivation unit's logical axes conflict only
// as its recorded slot conflicts say (see unit_slot_conflicts.mlir), which need
// not relate every pair of its slots. The 64-point fft's input reads as axes 0,
// 1 and 2, which conflict among themselves; the output's sharded axis 3
// conflicts with none of them, so it may share a group with axis 1.
// CHECK: logical axis 0: primes [2] conflicts [0 1 2]
// CHECK: logical axis 1: primes [2 2 2 2] conflicts [0 1 2]
// CHECK: logical axis 2: primes [2] conflicts [0 1 2]
// CHECK: logical axis 3: primes [2 2 2 2 2] conflicts [3]
// CHECK: plan [2:{1,3}]: legal
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
