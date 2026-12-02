// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e9], device_flops = 1.0e12, device_mem_bandwidth = 1.0e15}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true kernel-order=source" --cse --canonicalize --distributed-print-plan-digits="plan=2:1,4 binding=0 rollout=true schedule-rollout=true schedule-write=true" %s -o - 2>&1 | FileCheck %s

// print_lns_schedule_write.mlir's program with a call between the
// exponential and the large dot: the schedule still holds dot0's all-reduce,
// but the large dot stays after the call, as no kernel passes over a call.
// CHECK: moved 0 of 6
// CHECK: holds [{{[0-9]+}} after {{[0-9]+}}: {{[0-9]+}}]
// CHECK: stablehlo.exponential
// CHECK: distributed.DistributedCall @callee
// CHECK: tensor<1024x1024xf32>

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func private @callee(%a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.tanh %a : tensor<16x16xf32>
    return %0 : tensor<16x16xf32>
  }
  func.func @main(
      %arg0: tensor<256x512xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<512x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<16x512xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg3: tensor<512x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg4: tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg5: tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg6: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
      -> (tensor<256x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<256x512xf32>, tensor<512x256xf32>) -> tensor<256x256xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] : (tensor<16x512xf32>, tensor<512x16xf32>) -> tensor<16x16xf32>
    %2 = stablehlo.exponential %1 : tensor<16x16xf32>
    %c = func.call @callee(%arg6) : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %3 = stablehlo.dot_general %arg4, %arg5, contracting_dims = [1] x [0] : (tensor<1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    return %0, %2, %3, %c : tensor<256x256xf32>, tensor<16x16xf32>, tensor<1024x1024xf32>, tensor<16x16xf32>
  }
}
