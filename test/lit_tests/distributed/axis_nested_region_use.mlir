// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function="dump-value-axes=true" -o /dev/null %s 2>&1 | FileCheck %s

// A top-level value used by a reshard point inside a region is not an endpoint
// of a propagation edge: the analysis gives that reshard point no symbols, so
// the analysis completes and the value keeps its own axis.
module @reshard_in_region_use {
  func.func @main(
      %x: tensor<8xf32>,
      %p: tensor<i1>) -> tensor<8xf32> {
    %0 = "stablehlo.if"(%p) ({
      %r = stablehlo.custom_call @enzymexla_reshard_point(%x) {sdy.sharding_rule = #sdy.op_sharding_rule<([i])->([j]) {i=8, j=8}, custom>} : (tensor<8xf32>) -> tensor<8xf32>
      stablehlo.return %r : tensor<8xf32>
    }, {
      stablehlo.return %x : tensor<8xf32>
    }) : (tensor<i1>) -> tensor<8xf32>
    return %x : tensor<8xf32>
  }
}

// CHECK: ===== Logical Axes per Value =====
// CHECK-NEXT: %arg0 : {{\[}}a{{[0-9]+}}{{\]}}
