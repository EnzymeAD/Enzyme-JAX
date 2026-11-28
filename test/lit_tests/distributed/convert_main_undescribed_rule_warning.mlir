// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function %s -o /dev/null 2>&1 | FileCheck %s

// An op whose sharding rule leaves factors describing no dimension gets no
// description, which fails the logical axis analysis. The warning naming the
// factors still comes, ahead of the analysis's error.
// CHECK: warning: sharding rule leaves factors i, j describing no dimension; the op is left undescribed
// CHECK: error:
module {
  func.func @main(%a: tensor<8xf32>) -> tensor<8xf32> {
    %0 = stablehlo.custom_call @my_op(%a) {sdy.sharding_rule = #sdy.op_sharding_rule<([ij])->([ij]) {i=2, j=3}, custom>} : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
