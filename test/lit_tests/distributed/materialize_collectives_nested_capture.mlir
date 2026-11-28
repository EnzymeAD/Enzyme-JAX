// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives %s | FileCheck %s

// A read from a nested op has no sharding rule of its own: every device
// evaluates the op on the whole value, so the read takes it unpartitioned and
// fully reduced, through the collectives a direct read of that layout would
// take, placed before the op that holds the read.

// capture_reads_reduced_value: the reducer captures the dot's partial sum. It
// reads the dot's reduction, anchored at the top level, not the dot's own
// result. A capturing reducer is not a known associative kind, so no reduction
// collective follows the reduce.
// CHECK-LABEL: module @capture_reads_reduced_value
// CHECK: %[[DOT:.+]] = stablehlo.dot_general
// CHECK: distributed.Collective
// CHECK: %[[AWAITED:.+]] = distributed.Await
// CHECK: distributed.CastLocalToGlobal
// CHECK: %[[ANCHORED:.+]] = distributed.AnchorPartitioning %[[AWAITED]]
// CHECK-NEXT: stablehlo.reduce
// CHECK-NOT: %[[DOT]] :
// CHECK: stablehlo.multiply %{{.+}}, %[[ANCHORED]]
// CHECK: stablehlo.return
// CHECK-NOT: distributed.Collective
// CHECK: }) :
module @capture_reads_reduced_value {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<2x2xf32>, %y: tensor<2xf32>, %z: tensor<2xf32>, %init: tensor<f32>) -> tensor<2xf32> {
    %k = stablehlo.dot_general %y, %z, contracting_dims = [0] x [0] : (tensor<2xf32>, tensor<2xf32>) -> tensor<f32>
    %r = stablehlo.reduce(%x init: %init) across dimensions = [1] : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
     reducer(%a: tensor<f32>, %b: tensor<f32>) {
      %s = stablehlo.add %a, %b : tensor<f32>
      %t = stablehlo.multiply %s, %k : tensor<f32>
      stablehlo.return %t : tensor<f32>
    }
    return %r : tensor<2xf32>
  }
}
