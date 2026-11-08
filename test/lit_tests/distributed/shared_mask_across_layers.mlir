// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline %s | FileCheck %s --check-prefix=IOTA
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline %s | FileCheck %s --check-prefix=MASK

// Two attention layers each build the same causal mask from an iota. The
// pipeline merges the copies before it assigns any axes, so one mask feeds
// both layers instead of one value being bound to two layouts.
// IOTA-LABEL: module @shared_causal_mask
// IOTA: stablehlo.iota
// IOTA-NOT: stablehlo.iota
// MASK-LABEL: module @shared_causal_mask
// MASK: stablehlo.compare GE
// MASK-NOT: stablehlo.compare
module @shared_causal_mask {
  func.func public @main(%x: tensor<64x32xf32>, %w1: tensor<32x32xf32>, %w2: tensor<32x32xf32>) -> tensor<64x32xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<64x64xf32>
    %i1 = stablehlo.iota dim = 0 : tensor<64xi32>
    %c1 = stablehlo.reshape %i1 : (tensor<64xi32>) -> tensor<64x1xi32>
    %r1 = stablehlo.reshape %i1 : (tensor<64xi32>) -> tensor<1x64xi32>
    %a1 = stablehlo.broadcast_in_dim %c1, dims = [0, 1] : (tensor<64x1xi32>) -> tensor<64x64xi32>
    %b1 = stablehlo.broadcast_in_dim %r1, dims = [0, 1] : (tensor<1x64xi32>) -> tensor<64x64xi32>
    %m1 = stablehlo.compare GE, %a1, %b1, SIGNED : (tensor<64x64xi32>, tensor<64x64xi32>) -> tensor<64x64xi1>
    %q1 = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0] : (tensor<64x32xf32>, tensor<32x32xf32>) -> tensor<64x32xf32>
    %s1 = stablehlo.dot_general %q1, %x, contracting_dims = [1] x [1] : (tensor<64x32xf32>, tensor<64x32xf32>) -> tensor<64x64xf32>
    %p1 = stablehlo.select %m1, %s1, %z : tensor<64x64xi1>, tensor<64x64xf32>
    %y1 = stablehlo.dot_general %p1, %x, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x32xf32>) -> tensor<64x32xf32>
    %i2 = stablehlo.iota dim = 0 : tensor<64xi32>
    %c2 = stablehlo.reshape %i2 : (tensor<64xi32>) -> tensor<64x1xi32>
    %r2 = stablehlo.reshape %i2 : (tensor<64xi32>) -> tensor<1x64xi32>
    %a2 = stablehlo.broadcast_in_dim %c2, dims = [0, 1] : (tensor<64x1xi32>) -> tensor<64x64xi32>
    %b2 = stablehlo.broadcast_in_dim %r2, dims = [0, 1] : (tensor<1x64xi32>) -> tensor<64x64xi32>
    %m2 = stablehlo.compare GE, %a2, %b2, SIGNED : (tensor<64x64xi32>, tensor<64x64xi32>) -> tensor<64x64xi1>
    %q2 = stablehlo.dot_general %y1, %w2, contracting_dims = [1] x [0] : (tensor<64x32xf32>, tensor<32x32xf32>) -> tensor<64x32xf32>
    %s2 = stablehlo.dot_general %q2, %y1, contracting_dims = [1] x [1] : (tensor<64x32xf32>, tensor<64x32xf32>) -> tensor<64x64xf32>
    %p2 = stablehlo.select %m2, %s2, %z : tensor<64x64xi1>, tensor<64x64xf32>
    %y2 = stablehlo.dot_general %p2, %y1, contracting_dims = [1] x [0] : (tensor<64x64xf32>, tensor<64x32xf32>) -> tensor<64x32xf32>
    return %y2 : tensor<64x32xf32>
  }
}

