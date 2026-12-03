// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<1, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=1" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<1, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=1 leaf=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEAF

// digits_extent_one_axis: on a 2x1x2 mesh the extent-1 physical axis 1 gives
// no mesh digit, so the digit of physical axis 2 is mesh digit 1. Its term mesh
// index is 2, since refineToPrimeMesh keeps a digit for the extent-1 axis.
// Bindings are indexed by mesh digit.
// CHECK: remark: mesh digits
// CHECK-NEXT: mesh digit 0: physical axis 0 stride 1 prime 2 swap class 0 term mesh index 0
// CHECK-NEXT: mesh digit 1: physical axis 2 stride 1 prime 2 swap class 2 term mesh index 2
// CHECK-NOT: mesh digit 2:
// CHECK: plan [2:{0}]: legal
// CHECK: canonical binding [1]

// leaf_extent_one_mesh_axis: the leaf writes mesh digit 1 as the factor of
// physical axis 2, so its parts match the applied IR.
// LEAF: remark: leaf{{$}}
// LEAF-NEXT: logical axis 0: [2@1, 2 local]
// LEAF-NEXT: logical axis 1: [8 local]
// LEAF-NEXT: cost: kernels {{.*}} collectives
// LEAF: remark: leaf parts match the applied IR
func.func @main(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
