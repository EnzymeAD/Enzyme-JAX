// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true" %s -o /dev/null 2>&1 | FileCheck %s

// events_shared_callee: a layer called twice (see
// search_mode_shared_callee_split.mlir), with its contracting axis (logical
// axis 1) on mesh digit 0. Each call's events appear once per call: the
// matmul's all-reduce and a local slice into the residual add. The second
// call's matmul reads the first call's result (event 4), and its residual add
// reads it again. The leaf's sum of parts counts the callee twice, so the
// times alone still match it.
// CHECK: remark: events{{$}}
// CHECK-NEXT: event 0: kernel step 0 seconds {{[0-9.e-]+}} bytes {{[0-9]+}} inputs []
// CHECK-NEXT: event 1: all-reduce step 1 chain 0 latency 6000 ns volume [0:512] digits [0] after 0
// CHECK-NEXT: event 2: kernel step 2 seconds {{[0-9.e-]+}} bytes {{[0-9]+}} inputs [1]
// CHECK-NEXT: event 3: local-slice step 3 chain 0 latency 0 ns volume [] digits [0] after 2
// CHECK-NEXT: event 4: kernel step 4 seconds {{[0-9.e-]+}} bytes {{[0-9]+}} inputs [3]
// CHECK-NEXT: event 5: kernel step 5 seconds {{[0-9.e-]+}} bytes {{[0-9]+}} inputs [4]
// CHECK-NEXT: event 6: all-reduce step 6 chain 0 latency 6000 ns volume [0:512] digits [0] after 5
// CHECK-NEXT: event 7: kernel step 7 seconds {{[0-9.e-]+}} bytes {{[0-9]+}} inputs [6]
// CHECK-NEXT: event 8: local-slice step 8 chain 0 latency 0 ns volume [] digits [0] after 7
// CHECK-NEXT: event 9: kernel step 9 seconds {{[0-9.e-]+}} bytes {{[0-9]+}} inputs [4 8]
// CHECK-NEXT: event 10: kernel step 10 seconds 0 bytes 0 inputs [9]
// CHECK: remark: events match the sum of parts
module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  func.func private @layer(%h: tensor<8x16xf32>, %w: tensor<16x16xf32>, %cos: tensor<8x4x4xf32>) -> tensor<8x16xf32> {
    %0 = stablehlo.dot_general %h, %w, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %1 = stablehlo.reshape %0 : (tensor<8x16xf32>) -> tensor<8x4x4xf32>
    %2 = stablehlo.multiply %1, %cos : tensor<8x4x4xf32>
    %3 = stablehlo.reshape %2 : (tensor<8x4x4xf32>) -> tensor<8x16xf32>
    %4 = stablehlo.add %h, %3 : tensor<8x16xf32>
    return %4 : tensor<8x16xf32>
  }
  func.func @main(%x: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}, %w0: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}, %w1: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}, %cos: tensor<8x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}) -> tensor<8x16xf32> {
    %0 = func.call @layer(%x, %w0, %cos) : (tensor<8x16xf32>, tensor<16x16xf32>, tensor<8x4x4xf32>) -> tensor<8x16xf32>
    %1 = func.call @layer(%0, %w1, %cos) : (tensor<8x16xf32>, tensor<16x16xf32>, tensor<8x4x4xf32>) -> tensor<8x16xf32>
    return %1 : tensor<8x16xf32>
  }
}
