// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<6, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3:0 moves=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MOVES-OTHER-PRIME

// moves_other_prime: on a 6-way mesh axis, a 3-extent axis (0) and a 2-extent
// axis (1) of separate tensors do not conflict, yet axis 1's prime-2 digit may
// not join axis 0's prime-3 group, only start a new one.
// MOVES-OTHER-PRIME: logical axis 0: primes [3] conflicts [0]
// MOVES-OTHER-PRIME: logical axis 1: primes [2] conflicts [1]
// MOVES-OTHER-PRIME: remark: moves{{$}}
// MOVES-OTHER-PRIME-NEXT: sharded [0@0]
// MOVES-OTHER-PRIME-NEXT: addable axis 1 prime 2: groups [new]
// MOVES-OTHER-PRIME-NEXT: add axis 1 prime 2 at new: [2:{1} 3:{0}]
func.func @main(%a: tensor<3xf32>, %b: tensor<2xf32>) -> (tensor<3xf32>, tensor<2xf32>) {
  %0 = stablehlo.negate %a : tensor<3xf32>
  %1 = stablehlo.negate %b : tensor<2xf32>
  return %0, %1 : tensor<3xf32>, tensor<2xf32>
}
