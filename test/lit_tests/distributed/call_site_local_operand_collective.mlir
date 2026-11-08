// RUN: enzymexlamlir-opt --shardy-to-distributed-pipeline --cse %s 2>/dev/null | FileCheck %s

// A concatenate keeps its concatenated dimension local and feeds a call whose
// callee argument dimension is free. The call-site cast states the callee's
// layout, but the local edge rule applies to it like any other edge, so the
// callee's axis stays a logical mesh axis and a collective at the call moves
// the operand onto it.
// CHECK-DAG: %[[LOGICAL:[0-9]+]] = axis.factor %{{[0-9]+}} : !distributed.logical_mesh_axis<2><2, 1>
// CHECK-DAG: %[[CALLEE_DIM1:[0-9]+]] = axis.product (%[[LOGICAL]] : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>){{$}}
// CHECK: "distributed.DistributedFunction"(%{{[0-9]+}}, %[[CALLEE_DIM1]]) {{.*}}sym_name = "callee"
// CHECK: sym_name = "main"
// CHECK: distributed.Collective
// CHECK: distributed.DistributedCall @callee
module @concat_into_call {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func private @callee(%x: tensor<8x2xf32>) -> tensor<8x2xf32> {
    %y = stablehlo.negate %x : tensor<8x2xf32>
    return %y : tensor<8x2xf32>
  }
  func.func @main(%a: tensor<8x1xf32>, %b: tensor<8x1xf32>) -> tensor<8x2xf32> {
    %c = stablehlo.concatenate %a, %b, dim = 1 : (tensor<8x1xf32>, tensor<8x1xf32>) -> tensor<8x2xf32>
    %r = func.call @callee(%c) : (tensor<8x2xf32>) -> tensor<8x2xf32>
    return %r : tensor<8x2xf32>
  }
}
