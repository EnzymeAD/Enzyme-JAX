// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2 binding=0 gains=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EXACT

// exact: for a serial program on one physical axis of one link class, a gain
// is the critical-path model's difference exactly. The program runs serially on one physical axis of
// extent 4 (mesh digits 0 and 1): the reduce reads the argument, the edge
// after it reads the reduce, and the fused broadcast and negate read the
// edge, so every kernel is on the critical path and the model sums every
// event. With one link class every assumed link is the median link, so each
// communication event's estimate is its time alone, and saved less added is
// the model's difference. Axis 0 (the reduced dimension) adds an all-reduce,
// joining group 0 or starting a new group; axes 1 and 2 only start one.
// EXACT: remark: gains draft [2:{2}] hints [0] model
// EXACT-NEXT: 0:2 into 0: gain [[G0:[^ ]+]] saved {{.*}} added {{[1-9][0-9.]*}} model [[G0]]{{$}}
// EXACT-NEXT: 0:2 into new: gain [[G1:[^ ]+]] saved {{.*}} added {{[1-9][0-9.]*}} model [[G1]]{{$}}
// EXACT-NEXT: 0:2 regret
// EXACT-NEXT: 1:2 into new: gain [[G2:[^ ]+]] saved {{.*}} model [[G2]]{{$}}
// EXACT-NEXT: 1:2 regret
// EXACT-NEXT: 2:2 into new: gain [[G3:[^ ]+]] saved {{.*}} model [[G3]]{{$}}
module {
  sdy.mesh @mesh = <["x"=4]>
  func.func @main(
      %arg0: tensor<4x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
      -> (tensor<1024x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %0 = stablehlo.reduce(%arg0 init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<4x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [0] : (tensor<1024xf32>) -> tensor<1024x4xf32>
    %2 = stablehlo.negate %1 : tensor<1024x4xf32>
    return %2 : tensor<1024x4xf32>
  }
}
