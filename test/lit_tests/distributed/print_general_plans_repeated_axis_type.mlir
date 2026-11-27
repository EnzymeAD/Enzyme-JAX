// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=b1-break,base,base,base holdings=0,-;0,-;-,-;-,-" %s 2>&1 >/dev/null | FileCheck %s

// Relayout pricing keeps one atom per mesh axis when two axes share a type.
// The sort of 8 through b1-break on two <2, 1> axes, its first digit held by
// mesh digit 0 (axis 0) until the relayout gathers it: axis 1, held by
// neither side, is a no-op rather than merged into axis 0.
// CHECK-LABEL: remark: general plan: derivation b1-break
// CHECK: term 1 relayout cost
// CHECK-NEXT: part collective
// CHECK-NEXT: mesh0.0: extent 2 {{.*}} => all-gather
// CHECK-NEXT: mesh1.0: extent 2 {{.*}} => no-op
// CHECK: total {{[0-9.]+$}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 1>]
func.func @relayout_on_repeated_axis_type(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
