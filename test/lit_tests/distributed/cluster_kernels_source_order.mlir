// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives --cluster-distributed-kernels=kernel-order=source %s | FileCheck %s

// Under kernel-order=source each kernel is created at its first member's
// position and the block is ordered by the section list schedule, so kernels
// keep the order of their first members wherever dependencies allow.
// --verify-each checks that every use still follows its definition.

// source_order_by_first_member: the multiply reads the first dot through its
// reduction, and the second dot is independent of both. Source order keeps the
// multiply's kernel before the second dot's. Waves would put both dots first:
// neither waits on a collective, so the sort's first sweep places them.
// CHECK-LABEL: module @source_order_by_first_member
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.dot_general
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.multiply
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.dot_general
module @source_order_by_first_member {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %1 = stablehlo.multiply %0, %0 : tensor<1x1xf32>
    %2 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    return %1, %2 : tensor<1x1xf32>, tensor<1x1xf32>
  }
}

// -----

// source_order_waits_for_producer: the negate and the multiply share a kernel
// created at the negate's position, before the dot. The multiply reads the
// dot's reduction, so the kernel moves after the dot's kernel and the
// reduction's await.
// CHECK-LABEL: module @source_order_waits_for_producer
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.dot_general
// CHECK: distributed.Collective
// CHECK: distributed.Await
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.negate
// CHECK: stablehlo.multiply
module @source_order_waits_for_producer {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg1: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg2: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.negate %arg0 : tensor<1x1xf32>
    %1 = stablehlo.dot_general %arg1, %arg2, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %2 = stablehlo.multiply %0, %1 : tensor<1x1xf32>
    return %2 : tensor<1x1xf32>
  }
}

// -----

// source_order_nested_capture: the reducer reads the dot's result only through
// an implicit capture, which reaches its kernel as an input: the awaited
// reduction of the dot. The reduce's kernel is created at the negate's
// position, before the dot, so the schedule must count reads inside nested
// regions to place it after the dot's kernel. The init value is an argument so
// that no other dependency places it there.
// CHECK-LABEL: module @source_order_nested_capture
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.dot_general
// CHECK: distributed.Await
// CHECK: distributed.DistributedKernel ({{.*}}, %{{.+}} : tensor<f32>)
// CHECK: ^bb0({{.*}}, %[[CAPTURED:.+]]: tensor<f32>):
// CHECK: stablehlo.reduce
// CHECK: stablehlo.multiply %{{.+}}, %[[CAPTURED]]
module @source_order_nested_capture {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%x: tensor<2x2xf32>, %y: tensor<2xf32>, %z: tensor<2xf32>, %init: tensor<f32>) -> (tensor<2xf32>, tensor<2x2xf32>) {
    %n = stablehlo.negate %x : tensor<2x2xf32>
    %k = stablehlo.dot_general %y, %z, contracting_dims = [0] x [0] : (tensor<2xf32>, tensor<2xf32>) -> tensor<f32>
    %r = stablehlo.reduce(%n init: %init) across dimensions = [1] : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
     reducer(%a: tensor<f32>, %b: tensor<f32>) {
      %s = stablehlo.add %a, %b : tensor<f32>
      %t = stablehlo.multiply %s, %k : tensor<f32>
      stablehlo.return %t : tensor<f32>
    }
    %m = stablehlo.multiply %n, %n : tensor<2x2xf32>
    return %r, %m : tensor<2xf32>, tensor<2x2xf32>
  }
}
