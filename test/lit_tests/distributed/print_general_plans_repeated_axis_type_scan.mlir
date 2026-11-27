// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=0,4;0,4;0,4;-,-;-,-;0,4;0,4" %s 2>&1 >/dev/null | FileCheck %s

// The scan's relayout of the totals gathers over each mesh axis separately
// when two axes share a type. The add scan of print_general_plans_scan.mlir
// on two <2, 1> axes, with the blocks' digits held one per axis.
// CHECK-LABEL: remark: general plan: derivation block
// CHECK: term 2 relayout cost
// CHECK-NEXT: part collective
// CHECK-NEXT: mesh0.0: extent 2 {{.*}} => all-gather
// CHECK-NEXT: mesh1.0: extent 2 {{.*}} => all-gather
// CHECK: total {{[0-9.]+$}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 1>]
func.func @scan_relayout_on_repeated_axis_type(%a: tensor<16x4xf32>) -> tensor<16x4xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=4}> params {monoid = "add"} : (tensor<16x4xf32>) -> tensor<16x4xf32>
  return %0 : tensor<16x4xf32>
}
