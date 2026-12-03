// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = [\"ring\", \"switch\"]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RING
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = [\"switch\", \"switch\"]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SWITCH
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = [\"ring\", \"switch\"]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;2 binding=1,3" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CANON-RING
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = [\"line\", \"line\"]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LINE

// The plan search's view of a matmul on a 4x4 mesh whose physical axis 0 may
// be a ring or a line. Each RUN line is one case, named by its check prefix.
// Logical axes are numbered in walk order: 0 is the 2-extent row axis, 1 the
// 16-extent contracting axis, 2 the 32-extent column axis.

// digits_ring_axis_own_classes: on [ring<4>, switch<4>], each of the ring's
// two digits has a swap class of its own, numbered past the two axes, while
// the switch's digits share their axis's class. The machine names the ring
// link's topology only.
// RING: remark: mesh digits
// RING-NEXT: mesh digit 0: physical axis 0 stride 2 prime 2 swap class 2
// RING-NEXT: mesh digit 1: physical axis 0 stride 1 prime 2 swap class 3
// RING-NEXT: mesh digit 2: physical axis 1 stride 2 prime 2 swap class 1
// RING-NEXT: mesh digit 3: physical axis 1 stride 1 prime 2 swap class 1
// RING: remark: machine
// RING-NEXT: link 0: {{.*}} in flight 2 topology ring{{$}}
// RING-NEXT: link 1: {{.*}} in flight 2{{$}}

// negative_digits_switch_shared_classes: every axis declared a switch reads
// as a mesh that declares no topologies: each axis's digits share its class,
// and no link names a topology.
// SWITCH: remark: mesh digits
// SWITCH-NEXT: mesh digit 0: physical axis 0 stride 2 prime 2 swap class 0
// SWITCH-NEXT: mesh digit 1: physical axis 0 stride 1 prime 2 swap class 0
// SWITCH-NEXT: mesh digit 2: physical axis 1 stride 2 prime 2 swap class 1
// SWITCH-NEXT: mesh digit 3: physical axis 1 stride 1 prime 2 swap class 1
// SWITCH: remark: machine
// SWITCH-NEXT: link 0: {{.*}} in flight 2{{$}}
// SWITCH-NEXT: link 1: {{.*}} in flight 2{{$}}

// canonical_binding_ring_digit_kept: a group on the ring's stride-1 digit
// keeps it, as no other digit shares its class, while a group on the
// switch's stride-1 digit canonicalises to the first digit of its class.
// CANON-RING: plan [2:{1} 2:{2}]: legal
// CANON-RING-NEXT: id [2:{1} 2:{2}]
// CANON-RING-NEXT: canonical binding [1 2]

// digits_line_axes_own_classes: on two lines, every digit has a class of its
// own, numbered past the axes in mesh-digit order.
// LINE: remark: mesh digits
// LINE-NEXT: mesh digit 0: physical axis 0 stride 2 prime 2 swap class 2
// LINE-NEXT: mesh digit 1: physical axis 0 stride 1 prime 2 swap class 3
// LINE-NEXT: mesh digit 2: physical axis 1 stride 2 prime 2 swap class 4
// LINE-NEXT: mesh digit 3: physical axis 1 stride 1 prime 2 swap class 5
// LINE: remark: machine
// LINE-NEXT: link 0: {{.*}} topology line{{$}}
// LINE-NEXT: link 1: {{.*}} topology line{{$}}
func.func @main(%a: tensor<2x16xf32>, %b: tensor<16x32xf32>) -> tensor<2x32xf32> {
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x16xf32>, tensor<16x32xf32>) -> tensor<2x32xf32>
  return %0 : tensor<2x32xf32>
}
