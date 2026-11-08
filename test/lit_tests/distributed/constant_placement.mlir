// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --shardy-to-distributed-pipeline=whole-program=true %s | FileCheck %s

// Constants are computation of the body that uses them: the pipeline clusters
// a scalar reduction init and a non-scalar constant into kernels, and none is
// left at module scope, which the exported func.func cannot reach.
// CHECK-NOT: stablehlo.constant
// CHECK: "distributed.DistributedFunction"
// CHECK: stablehlo.constant {{.*}}dense<0.000000e+00> : tensor<f32>
// CHECK: %[[BIAS:.*]] = stablehlo.constant {{.*}}dense<{{\[}}1.000000e+00
// CHECK: stablehlo.add %{{.*}}, %[[BIAS]]
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<8xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %bias = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
    %sum = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<8x4xf32>, tensor<f32>) -> tensor<8xf32>
    %r = stablehlo.add %sum, %bias : tensor<8xf32>
    return %r : tensor<8xf32>
  }
}
