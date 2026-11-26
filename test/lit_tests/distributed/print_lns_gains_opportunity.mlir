// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e12, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;2 binding=0,1 gains=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OPPORTUNITY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e12, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;1 binding=0,1 gains=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=HELD_EVERYWHERE

// The opportunity cost of a digit with no legal group: what clearing a group
// for it is estimated to be worth. The program is print_plan_digits.mlir's
// matmul, whose three logical axes all conflict, on a mesh of two mesh digits
// (slow mesh digit 0, fast mesh digit 1) that the plan uses both of, so no
// unsharded digit has a legal group.

// opportunity: groups {1} on mesh digit 0 and {2} on mesh digit 1. Their
// digits' net scores (heuristics=true on the same plan) are -6127.23 for 1@0,
// whose all-reduce is blamed, and 0.768 for 2@1.
//  - Axis 0 could take either group; group 0, whose blocker has the least net,
//    is cleared. Without 1@0 the draft is {2} with group 0 emptied, and axis 0
//    in a new group halves the critical matmul, 1.024 to 0.512 ns, adding no
//    communication: value 0.512 - -6127.23 = 6127.74.
//  - Axis 1 is held by group 0, so only group 1 is a candidate.
// OPPORTUNITY: remark: gains draft [2:{1} 2:{2}] hints [0 1] model
// OPPORTUNITY-NEXT: opportunity 0:2: value 6127.74 clear 0 blockers [1@0]{{$}}
// OPPORTUNITY-NEXT: opportunity 1:2: value {{[-0-9.]+}} clear 1 blockers [2@1]{{$}}
// OPPORTUNITY-NEXT: opportunity 2:2: value 6127.74 clear 0 blockers [1@0]{{$}}

// held_everywhere: both groups hold axis 1, so no group could take another
// of its digits, and it is not listed.
// HELD_EVERYWHERE: remark: gains draft [2:{1} 2:{1}] hints [0 1] model
// HELD_EVERYWHERE-NEXT: opportunity 0:2: value
// HELD_EVERYWHERE-NOT: opportunity 1:2
// HELD_EVERYWHERE: opportunity 2:2: value
func.func @main(%a: tensor<2x16xf32>, %b: tensor<16x32xf32>) -> tensor<2x32xf32> {
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x16xf32>, tensor<16x32xf32>) -> tensor<2x32xf32>
  return %0 : tensor<2x32xf32>
}
