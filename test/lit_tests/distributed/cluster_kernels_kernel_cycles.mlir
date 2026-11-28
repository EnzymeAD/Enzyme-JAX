// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --verify-each --distributed-strip-shardy --convert-main-to-distributed-function --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s

// Clustering must not make two kernels depend on each other, also when the
// dependence only closes through a third kernel. In every case:
// - the two dots share a bucket (their contraction is sharded on "y");
// - the negate and the multiply share another (no shardable axes), which is
//   formed first.
// In the negative cases the negate feeds the first dot and the second dot's
// reduction feeds the multiply, and no op-level order between the dots rules
// out merging them.

// The negate feeds the first dot but nothing the dots compute feeds the
// multiply, so the dots share a kernel.
// CHECK-LABEL: module @merge_dots_without_kernel_cycle
// CHECK: stablehlo.dot_general
// CHECK-NEXT: stablehlo.dot_general
// CHECK-NEXT: distributed.DistributedYield
module @merge_dots_without_kernel_cycle {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg1: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg2: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %a = stablehlo.negate %arg0 : tensor<1x1xf32>
    %xl = stablehlo.broadcast_in_dim %a, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x2xf32>
    %x = stablehlo.dot_general %xl, %arg2, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %y = stablehlo.dot_general %arg1, %arg2, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %b = stablehlo.multiply %arg0, %arg0 : tensor<1x1xf32>
    return %b, %x, %y : tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>
  }
}

// -----

// The walk upstream from the second dot's broadcast crosses the
// negate/multiply kernel without reaching the dots' kernel, so the dots share
// a kernel.
// CHECK-LABEL: module @merge_dots_walk_through_other_kernel
// CHECK: stablehlo.dot_general
// CHECK-NOT: distributed.DistributedYield
// CHECK: stablehlo.dot_general
module @merge_dots_walk_through_other_kernel {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg1: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg2: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %a = stablehlo.negate %arg0 : tensor<1x1xf32>
    %b = stablehlo.multiply %arg0, %arg0 : tensor<1x1xf32>
    %xl = stablehlo.broadcast_in_dim %a, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x2xf32>
    %x = stablehlo.dot_general %xl, %arg2, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %yl = stablehlo.broadcast_in_dim %b, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x2xf32>
    %y = stablehlo.dot_general %yl, %arg2, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    return %x, %y : tensor<1x1xf32>, tensor<1x1xf32>
  }
}

// -----

// With the first dot's broadcast seeding the dots' kernel, the walk downstream
// from the second dot through the multiply's kernel reaches it: each dot ends
// its own kernel.
// CHECK-LABEL: module @negative_no_merge_through_other_kernel_downstream
// CHECK: stablehlo.dot_general
// CHECK-NEXT: distributed.DistributedYield
// CHECK: stablehlo.dot_general
// CHECK-NEXT: distributed.DistributedYield
module @negative_no_merge_through_other_kernel_downstream {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg1: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg2: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %a = stablehlo.negate %arg0 : tensor<1x1xf32>
    %xl = stablehlo.broadcast_in_dim %a, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x2xf32>
    %x = stablehlo.dot_general %xl, %arg2, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %y = stablehlo.dot_general %arg1, %arg2, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %b = stablehlo.multiply %arg0, %y : tensor<1x1xf32>
    return %b, %x : tensor<1x1xf32>, tensor<1x1xf32>
  }
}

// -----

// With the second dot seeding the dots' kernel, the walk upstream from the
// first dot's broadcast through the negate's kernel reaches it: each dot ends
// its own kernel.
// CHECK-LABEL: module @negative_no_merge_through_other_kernel_upstream
// CHECK: stablehlo.dot_general
// CHECK-NEXT: distributed.DistributedYield
// CHECK: stablehlo.dot_general
// CHECK-NEXT: distributed.DistributedYield
module @negative_no_merge_through_other_kernel_upstream {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg1: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg2: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %a = stablehlo.negate %arg0 : tensor<1x1xf32>
    %y = stablehlo.dot_general %arg1, %arg2, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %xl = stablehlo.broadcast_in_dim %a, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x2xf32>
    %x = stablehlo.dot_general %xl, %arg2, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %b = stablehlo.multiply %arg0, %y : tensor<1x1xf32>
    return %b, %x : tensor<1x1xf32>, tensor<1x1xf32>
  }
}
