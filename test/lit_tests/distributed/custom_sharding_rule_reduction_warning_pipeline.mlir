// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function --materialize-distributed-collectives --cluster-distributed-kernels %s -o /dev/null 2>&1 | FileCheck %s

// Each analysis build queries the op's description again, but the warning
// about a custom rule's reduction factors comes once per op. (-verify-diagnostics
// would not show a repeat, so the stderr is checked directly.)
// CHECK: warning: custom sharding rule has reduction factors; they are treated as additions
// CHECK-NOT: warning: custom sharding rule has reduction factors
module {
  func.func @main(%a: tensor<4x8xf32>) -> tensor<4xf32> {
    %0 = stablehlo.custom_call @my_reduce(%a) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i]) {i=4, j=8} reduction={j}, custom>} : (tensor<4x8xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
