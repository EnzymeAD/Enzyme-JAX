// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --distributed-strip-shardy --convert-main-to-distributed-function=report-breaks=true %s 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --shardy-to-distributed-pipeline="report-breaks=true whole-program=true" %s 2>&1 | FileCheck %s --check-prefix=PIPE

// An sdy.reshard that transposes the mesh axes is replaced by its operand, so
// both add operands read the argument and nothing breaks.
module {
  sdy.mesh @mesh = <["a"=2, "b"=2]>
  func.func @main(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
    %r = sdy.reshard %x <@mesh, [{"b"}, {"a"}]> : tensor<8x8xf32>
    %y = stablehlo.add %r, %x : tensor<8x8xf32>
    return %y : tensor<8x8xf32>
  }
}

// CHECK: End break report: 0 breaks
// CHECK: ^bb0(%[[X:.*]]: tensor<8x8xf32>):
// CHECK-NEXT: stablehlo.add %[[X]], %[[X]]

// PIPE: End break report: 0 breaks
// PIPE-NOT: sdy.reshard
// PIPE-NOT: distributed.Collective
