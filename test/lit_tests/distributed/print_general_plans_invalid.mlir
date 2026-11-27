// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=mode=solve" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MODE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=mode=describe" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OPERATORS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=derivation=b1,,base" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=derivation=b1:x" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NUMBER
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=derivation=:3" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO-RULE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=derivation=base:0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BASE-CHOICE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=derivation=block" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RULE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=derivation=b1:1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHOICE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=derivation=b1,base" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SHORT
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=derivation=base,base" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LONG
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=mode=price" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO-HOLDINGS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=mode=price holdings=-,-,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NODES
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=mode=price holdings=-,-;-,-,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ENTRIES
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=mode=price holdings=x,-,-;-,-,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MALFORMED
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=mode=price holdings=9,-,-;-,-,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CARRY
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=mode=price holdings=-,-,0;-,-,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EXTENT
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=mode=price holdings=0,0,-;-,-,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWICE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-general-plans=mode=price holdings=-,-,-;-,-,-|-,-,-" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PLAN-INDEX

// distributed-print-general-plans rejects malformed options, each with the
// reason. The operator is a sort of 12 on a mesh of axes 2, 2 and 3. Its base
// derivation has two tensor nodes, each carrying the plan digits d0 (2), d1
// (2) and d2 (3), and a holding lists the mesh digits 0 (2), 1 (2) and 2 (3).

// MODE: error: unknown `mode` 'solve': expected `describe` or `price`
// EMPTY: error: the derivation 'b1,,base' has an empty step: expected `base`, `<rule>` or `<rule>:<choice>`
// NUMBER: error: the derivation step 'b1:x' has a choice that isn't a number
// NO-RULE: error: the derivation step ':3' has a choice but no rule
// BASE-CHOICE: error: the derivation step 'base:0' gives a choice to `base`, which takes none
// RULE: error: derivation step 0 names rule `block`, which sort roles {{.*}} doesn't have; its rules are [b1, b1-break]
// CHOICE: error: derivation step 0 takes choice 1 of rule `b1`, which has 1 choices on sort roles
// SHORT: error: the derivation ends before choosing a step of merge_bitonic roles
// LONG: error: the derivation has 2 steps, more than the derivation it spells takes
// NO-HOLDINGS: error: `mode=price` needs `holdings`: one holding per tensor node
// NODES: error: `holdings` has 1 tensor nodes, but the derivation has 2
// ENTRIES: error: the holding of tensor 0 has 2 entries, but the mesh has 3 digits of extent at least 2
// MALFORMED: error: the holding of tensor 0 has entry 'x': expected a plan digit or `-`
// CARRY: error: the holding of tensor 0 holds plan digit 9, which the tensor doesn't carry
// EXTENT: error: the holding of tensor 0 holds plan digit 0 of extent 2 on mesh digit 2 of extent 3
// TWICE: error: the holding of tensor 0 holds plan digit 0 twice
// With several plans, the error names the plan.
// PLAN-INDEX: error: `holdings` has 1 tensor nodes, but the derivation has 2
// PLAN-INDEX: error: in plan 1 of `holdings`
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 6>, !distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]
func.func @negative_malformed_options(%a: tensor<12xf32>) -> tensor<12xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=12}> : (tensor<12xf32>) -> tensor<12xf32>
  return %0 : tensor<12xf32>
}

// -----

// The module must hold one operator.
// OPERATORS: error: expected exactly one operator of a registered grammar kind, found 2
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_two_operators(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  %1 = distributed.Term "sort"(%0) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %1 : tensor<8xf32>
}
