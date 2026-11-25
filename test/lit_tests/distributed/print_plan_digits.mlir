// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DIGITS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1;2 binding=2,1,0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BINDING
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONFLICT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1;2;1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TOO-MANY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COUNT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;;1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 leaf=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEAF-ONE-GROUP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;2 binding=2,0 leaf=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEAF-TWO-DIGITS

// The plan search's view of a matmul on a 2x4 mesh, and the algebra of plans
// over it. Each RUN line is one case, named by its check prefix. Logical axes
// are numbered in walk order: 0 is the 2-extent row axis, 1 the 16-extent
// contracting axis, 2 the 32-extent column axis.

// digits_matmul: each logical axis splits into its prime digits, and all three
// conflict, since they meet in the one kernel. The 4-way physical axis gives
// two mesh digits, stride 2 then stride 1, each its own axis's link class.
// DIGITS: logical axis 0: primes [2] conflicts [0 1 2]
// DIGITS: logical axis 1: primes [2 2 2 2] conflicts [0 1 2]
// DIGITS: logical axis 2: primes [2 2 2 2 2] conflicts [0 1 2]
// DIGITS: remark: mesh digits
// DIGITS-NEXT: mesh digit 0: physical axis 0 stride 1 prime 2 link class 0
// DIGITS-NEXT: mesh digit 1: physical axis 1 stride 2 prime 2 link class 1
// DIGITS-NEXT: mesh digit 2: physical axis 1 stride 1 prime 2 link class 1

// plan_legal_canonical_binding: groups {0} and {1} are bound in reverse order
// to the two mesh digits of physical axis 1 and canonicalise to rising order
// by their axes; group {2}, bound to physical axis 0, keeps that class.
// BINDING: plan [2:{0} 2:{1} 2:{2}]: legal
// BINDING-NEXT: id [2:{0} 2:{1} 2:{2}]
// BINDING-NEXT: canonical binding [1 2 0]

// plan_illegal_conflict: two conflicting axes in one group.
// CONFLICT: plan [2:{0,1}]: illegal: axes 0 and 1 in group 0 conflict

// plan_illegal_too_many_groups: four prime-2 groups for three mesh digits.
// TOO-MANY: plan [2:{0} 2:{1} 2:{2} 2:{1}]: illegal: more groups of prime 2 (4) than mesh digits of it (3)

// plan_illegal_count: axis 0 has one digit but is sharded in two groups.
// COUNT: plan [2:{0} 2:{0}]: illegal: axis 0 shards 2 digits of prime 2 but has 1

// plan_illegal_empty_group: an empty entry, written `;;`, is an empty group.
// EMPTY: plan [2:{0} 2:{} 2:{1}]: illegal: group 1 is empty

// leaf_matmul_one_group: the contracting axis's one sharded digit reads as
// the factor of mesh digit 0, major-most, then a local factor of the rest; the
// unsharded axes are one local factor each.
// LEAF-ONE-GROUP: remark: leaf{{$}}
// LEAF-ONE-GROUP-NEXT: logical axis 0: [2 local]
// LEAF-ONE-GROUP-NEXT: logical axis 1: [2@0, 8 local]
// LEAF-ONE-GROUP-NEXT: logical axis 2: [32 local]
// LEAF-ONE-GROUP-NEXT: cost: kernels {{.*}} collectives
// LEAF-ONE-GROUP: remark: leaf parts match the applied IR

// leaf_two_digits_one_axis: two groups of the column axis, bound to mesh
// digits 2 and 0, read in rising mesh-digit order.
// LEAF-TWO-DIGITS: remark: leaf{{$}}
// LEAF-TWO-DIGITS: logical axis 2: [2@0, 2@2, 8 local]
// LEAF-TWO-DIGITS-NEXT: cost: kernels {{.*}} collectives
// LEAF-TWO-DIGITS: remark: leaf parts match the applied IR
func.func @main(%a: tensor<2x16xf32>, %b: tensor<16x32xf32>) -> tensor<2x32xf32> {
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x16xf32>, tensor<16x32xf32>) -> tensor<2x32xf32>
  return %0 : tensor<2x32xf32>
}
