// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DIGITS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1;2 binding=2,1,0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BINDING
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;2 binding=2,0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWINS-SWAPPED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;2 binding=0,2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWINS-SWAPPED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;2 binding=2,1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWINS-ONE-CLASS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONFLICT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1;2;1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TOO-MANY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COUNT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;;1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 leaf=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEAF-ONE-GROUP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;2 binding=2,0 leaf=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEAF-TWO-DIGITS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 moves=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MOVES-CONFLICT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1;2 moves=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MOVES-FULL
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;2;0 moves=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MOVES-FIRST-FIT-ORDER
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;2;1 moves=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MOVES-FIRST-FIT-ORDER
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 binding=0,1 fixes=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIX-NONE

// The plan search's view of a matmul on a 2x4 mesh, and the algebra of plans
// over it. Each RUN line is one case, named by its check prefix. Logical axes
// are numbered in walk order: 0 is the 2-extent row axis, 1 the 16-extent
// contracting axis, 2 the 32-extent column axis.

// digits_matmul: each logical axis splits into its prime digits, and all three
// conflict, since they meet in the one kernel. The 4-way physical axis gives
// two mesh digits, stride 2 then stride 1, each its own axis's swap class.
// DIGITS: logical axis 0: primes [2] conflicts [0 1 2]
// DIGITS: logical axis 1: primes [2 2 2 2] conflicts [0 1 2]
// DIGITS: logical axis 2: primes [2 2 2 2 2] conflicts [0 1 2]
// DIGITS: remark: mesh digits
// DIGITS-NEXT: mesh digit 0: physical axis 0 stride 1 prime 2 swap class 0
// DIGITS-NEXT: mesh digit 1: physical axis 1 stride 2 prime 2 swap class 1
// DIGITS-NEXT: mesh digit 2: physical axis 1 stride 1 prime 2 swap class 1

// plan_legal_canonical_binding: groups {0} and {1} are bound in reverse order
// to the two mesh digits of physical axis 1 and canonicalise to rising order
// by their axes; group {2}, bound to physical axis 0, keeps that class.
// BINDING: plan [2:{0} 2:{1} 2:{2}]: legal
// BINDING-NEXT: id [2:{0} 2:{1} 2:{2}]
// BINDING-NEXT: canonical binding [1 2 0]

// canonical_binding_twins_swapped: twin groups of the column axis on mesh
// digits of physical axes 1 and 0, given in either order, are one canon and
// canonicalise alike: the first twin is dealt the lesser class, axis 0's.
// TWINS-SWAPPED: plan [2:{2} 2:{2}]: legal
// TWINS-SWAPPED-NEXT: id [2:{2} 2:{2}]
// TWINS-SWAPPED-NEXT: canonical binding [0 1]

// canonical_binding_twins_one_class: twin groups both on physical axis 1's
// class take its two mesh digits in rising order.
// TWINS-ONE-CLASS: plan [2:{2} 2:{2}]: legal
// TWINS-ONE-CLASS-NEXT: id [2:{2} 2:{2}]
// TWINS-ONE-CLASS-NEXT: canonical binding [1 2]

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

// moves_conflict: the three axes all conflict, so beside the sharded digit of
// axis 1 every unsharded digit, axis 1's next one included, may only start a
// new group.
// MOVES-CONFLICT: remark: moves{{$}}
// MOVES-CONFLICT-NEXT: sharded [1@0]
// MOVES-CONFLICT-NEXT: addable axis 0 prime 2: groups [new]
// MOVES-CONFLICT-NEXT: addable axis 1 prime 2: groups [new]
// MOVES-CONFLICT-NEXT: addable axis 2 prime 2: groups [new]
// MOVES-CONFLICT-NEXT: add axis 0 prime 2 at new: [2:{0} 2:{1}]
// MOVES-CONFLICT-NEXT: add axis 1 prime 2 at new: [2:{1} 2:{1}]
// MOVES-CONFLICT-NEXT: add axis 2 prime 2 at new: [2:{1} 2:{2}]
// MOVES-CONFLICT-NEXT: drop 1@0: []

// moves_full: with all three mesh digits used and every group holding a
// conflicting axis, the remaining digits of axes 1 and 2 have no legal group.
// MOVES-FULL: remark: moves{{$}}
// MOVES-FULL-NEXT: sharded [0@0 1@1 2@2]
// MOVES-FULL-NOT: add
// MOVES-FULL-NEXT: drop 0@0: [2:{1} 2:{2}]

// fix_none: every Kempe exchange of conflicting axes swaps whole groups or
// moves a group's one member to the spare mesh digit, so each gives back the
// parent's plan and the fix destroy has nothing to rank.
// FIX-NONE: remark: fixes model
// FIX-NONE-NOT: chain

// moves_first_fit_order: one plan given in two group orders gets one binding,
// listed per group of its id: groups take mesh digits in id order, so group
// {0} takes mesh digit 0, then {1} and {2} the two of physical axis 1.
// MOVES-FIRST-FIT-ORDER: id [2:{0} 2:{1} 2:{2}]
// MOVES-FIRST-FIT-ORDER: first-fit binding [0 1 2]
func.func @main(%a: tensor<2x16xf32>, %b: tensor<16x32xf32>) -> tensor<2x32xf32> {
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x16xf32>, tensor<16x32xf32>) -> tensor<2x32xf32>
  return %0 : tensor<2x32xf32>
}
