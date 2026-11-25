// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh16 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 8>, !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e8, 2.5e8, 3.0e8], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;4;7 walk=true" %s -o /dev/null 2>&1 | FileCheck %s

// walk_halves_back_along_path: a path whose end the rollout rejects. The mesh
// has a slow axis (mesh digit 0), a medium one (digit 1) and a fast axis of
// extent 4 (digits 2 and 3), whose two digits share one link in the rollout
// but not in the model. Three independent matmuls all-reduce 96 KiB (logical
// axis 1), 208 KiB (axis 4) and 96 KiB (axis 7); first-fit puts them on digits
// 0, 1 and 2. The descent moves the first to the free fast digit, then the
// second onto the fast axis, swapping the first back to the medium link (its
// tie with the swap that moves the third there goes to the first move
// listed). In the rollout the two all-reduces sharing the fast link lose to
// the start, so the halfway point is rolled out and kept. The descent from it
// retraces the rejected point and stops.
// CHECK: remark: walk start [0,1,2]
// CHECK-NEXT: path 0: [2,1,3]
// CHECK-NEXT: path 0: [1,2,3]
// CHECK-NEXT: trial [1,2,3] rollout {{[0-9]+}} ns lost
// CHECK-NEXT: trial [2,1,3] rollout {{[0-9]+}} ns kept
// CHECK-NEXT: path 1: [1,2,3]
// CHECK-NEXT: walk end [2,1,3] rollout {{[0-9]+}} ns, 2 trials,
module {
  sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>
  func.func @main(
      %arg0: tensor<384x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<832x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>},
      %arg4: tensor<384x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"z"}]>},
      %arg5: tensor<2x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"z"}, {}]>})
      -> (tensor<384x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<832x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<384x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<384x2xf32>, tensor<2x64xf32>) -> tensor<384x64xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<832x2xf32>, tensor<2x64xf32>) -> tensor<832x64xf32>
    %2 = stablehlo.dot_general %arg4, %arg5, contracting_dims = [1] x [0] :
      (tensor<384x2xf32>, tensor<2x64xf32>) -> tensor<384x64xf32>
    return %0, %1, %2 : tensor<384x64xf32>, tensor<832x64xf32>, tensor<384x64xf32>
  }
}
