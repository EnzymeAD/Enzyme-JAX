// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<6, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3:0;1 binding=1,0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEGAL
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<6, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3:0;1 binding=1,0 leaf=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEAF
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<6, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3:1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO-THREE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<6, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 moves=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MOVES-MIXED-RADIX

// digits_mixed_radix: on a 6-way mesh axis, a 12-extent logical axis (0) has
// digits of primes 2 and 3, and a 4-extent one (1) only of prime 2. The mesh
// axis gives a prime-2 digit of stride 3 and a prime-3 digit of stride 1.
// LEGAL: logical axis 0: primes [2 2 3] conflicts [0 1]
// LEGAL: logical axis 1: primes [2 2] conflicts [0 1]
// LEGAL: remark: mesh digits
// LEGAL-NEXT: mesh digit 0: physical axis 0 stride 3 prime 2 swap class 0
// LEGAL-NEXT: mesh digit 1: physical axis 0 stride 1 prime 3 swap class 0

// A prime-3 group of the 12-extent axis is legal, and the plan's id orders its
// groups by prime.
// LEGAL: plan [3:{0} 2:{1}]: legal
// LEGAL-NEXT: id [2:{1} 3:{0}]
// LEGAL-NEXT: canonical binding [1 0]

// A prime-3 group of the 4-extent axis, which has no digit of 3, is illegal.
// NO-THREE: plan [3:{1}]: illegal: axis 1 shards 1 digits of prime 3 but has 0

// leaf_mixed_radix: the prime-3 group's mesh digit reads as a 3-extent factor
// at the top of the 12-extent axis, with the remaining 4 local.
// LEAF: remark: leaf{{$}}
// LEAF-NEXT: logical axis 0: [3@1, 4 local]
// LEAF-NEXT: logical axis 1: [2@0, 2 local]
// LEAF-NEXT: cost: kernels {{.*}} collectives
// LEAF: remark: leaf parts match the applied IR

// moves_mixed_radix: with the one prime-2 mesh digit used by axis 0, only axis
// 0's prime-3 digit is addable, as a new group, since no prime-3 group exists.
// MOVES-MIXED-RADIX: remark: moves{{$}}
// MOVES-MIXED-RADIX-NEXT: sharded [0@0]
// MOVES-MIXED-RADIX-NEXT: addable axis 0 prime 3: groups [new]
// MOVES-MIXED-RADIX-NEXT: add axis 0 prime 3 at new: [2:{0} 3:{0}]
// MOVES-MIXED-RADIX-NEXT: drop 0@0: []
func.func @main(%a: tensor<12x4xf32>, %b: tensor<12x4xf32>) -> tensor<12x4xf32> {
  %0 = stablehlo.add %a, %b : tensor<12x4xf32>
  return %0 : tensor<12x4xf32>
}
