// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,x" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=PARSE-AXIS
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=y:0" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=PARSE-PRIME
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=4:0" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=NOT-PRIME
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=z" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=PARSE-DIGIT
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=AXIS-RANGE
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,0" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=REPEATED-AXIS
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="binding=0" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=NO-PLAN
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 binding=0" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=BINDING-LENGTH
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=2" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=DIGIT-RANGE
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 binding=0,0" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=REPEATED-DIGIT
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=1" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=DIGIT-PRIME
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="leaf=true" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=LEAF-NO-PLAN
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 leaf=true" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=LEAF-NO-BINDING
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,1 binding=0 leaf=true" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=LEAF-ILLEGAL
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true vector-width=0" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=VECTOR-WIDTH
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true event-memory-factor=-1" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=EVENT-FACTOR
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true event-memory-factor=inf" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=EVENT-FACTOR-INF
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>]"' --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="order=true" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=ORDER-NO-MAIN
// RUN: not enzymexlamlir-opt --distributed-print-plan-digits %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=NO-MESH

// Malformed distributed-print-plan-digits options are errors that fail the
// pass. Each RUN line is one case, named by its check prefix. On this 2x3 mesh,
// mesh digit 0 has prime 2 and mesh digit 1 prime 3; the program has logical
// axes 0 and 1.

// PARSE-AXIS: error: can't parse logical axis 'x'
// PARSE-PRIME: error: can't parse prime 'y'
// NOT-PRIME: error: group prime 4 is not prime
// PARSE-DIGIT: error: can't parse mesh digit 'z'
// AXIS-RANGE: error: logical axis 2 is out of range (2)
// REPEATED-AXIS: error: logical axis 0 is repeated in group 0
// NO-PLAN: error: binding needs a plan
// BINDING-LENGTH: error: binding has 1 mesh digits for 2 groups
// DIGIT-RANGE: error: mesh digit 2 is out of range (2)
// REPEATED-DIGIT: error: mesh digit 0 is bound twice
// DIGIT-PRIME: error: mesh digit 1 has prime 3 but group 0 has prime 2
// LEAF-NO-PLAN: error: leaf needs a plan and a binding
// LEAF-NO-BINDING: error: leaf needs a plan and a binding
// LEAF-ILLEGAL: error: leaf needs a legal plan
// VECTOR-WIDTH: error: vector-width must be positive
// EVENT-FACTOR: error: event-memory-factor must be finite and non-negative, got -1{{$}}
// EVENT-FACTOR-INF: error: event-memory-factor must be finite and non-negative, got inf{{$}}

// Without the distributed pipeline main is still a func.func, so there is no
// program order to build.
// ORDER-NO-MAIN: error: program order needs a distributed function @main

// Without the distributed pipeline the module has no physical mesh.
// NO-MESH: error: expected exactly one distributed physical mesh in module, found 0
func.func @main(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
