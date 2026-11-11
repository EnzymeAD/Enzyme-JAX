// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --shardy-to-distributed-pipeline=whole-program=true %s | FileCheck %s

// A reshard point feeding the return, breaking both dimensions. The function
// result is delivered in the reshard point's output axes, so erasing it must
// leave a collective between the negate and the return.

module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
    %0 = stablehlo.negate %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
    %1 = stablehlo.custom_call @enzymexla_reshard_point(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, l]) {i=8, j=8, k=8, l=8}, custom>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
    return %1 : tensor<8x8xf32>
  }
}

// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.negate
// CHECK: %[[OUT:.*]] = distributed.CastLocalToGlobal
// CHECK: %[[LOCAL:.*]] = distributed.CastGlobalToLocal %[[OUT]]
// CHECK: %[[C:.*]] = distributed.Collective %[[LOCAL]] {{.*}} reduces ()
// CHECK: %[[AWAIT:.*]] = distributed.Await %[[C]]
// CHECK: %[[RES:.*]] = distributed.CastLocalToGlobal %[[AWAIT]]
// CHECK: %[[ANCHORED:.*]] = distributed.AnchorPartitioning %[[RES]]
// CHECK-NEXT: distributed.DistributedYield (%[[ANCHORED]] : tensor<8x8xf32>)
