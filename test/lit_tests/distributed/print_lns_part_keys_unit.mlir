// RUN: (enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 part-keys=true" %s -o /dev/null 2>&1; enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=1 part-keys=true" %s -o /dev/null 2>&1) > %t
// RUN: FileCheck %s --check-prefix=UNIT_POSITIONAL < %t
// RUN: FileCheck %s --check-prefix=UNIT_KEYS < %t

// How the plan search's part cache keys a derivation unit's core, on a
// 64-point fft unit over a 2x2 mesh.

// unit_key_positional: a derivation unit's price holds relayouts that move
// its digits on their links, so its key lists the mesh digit its sharded
// axis 1 is bound to, and moving that group changes it.
// UNIT_POSITIONAL: remark: part keys
// UNIT_POSITIONAL-NEXT: kernel 0: positional axes {{.*}} key {{\[}}[[KEY:[0-9 ]+]]{{\]}}
// UNIT_POSITIONAL: remark: part keys
// UNIT_POSITIONAL-NEXT: kernel 0: positional axes
// UNIT_POSITIONAL-NOT: key {{\[}}[[KEY]]{{\]}}
// UNIT_POSITIONAL-SAME: {{$}}
// UNIT_KEYS-COUNT-2: kernel 0: positional axes {{.*}} key {{\[}}{{[0-9 ]+}}{{\]}}
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
