// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;4;7 walk=true" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BEST

// walk_descends_two_steps: the binding walk's descent on a 2x2x2 mesh whose
// physical axes carry 1, 10 and 100 B/ns, so mesh digits 0, 1 and 2 are slow,
// medium and fast. Three independent matmuls all-reduce 256 KiB (logical axis
// 1), 16 KiB (axis 4) and 64 KiB (axis 7), and first-fit puts them on digits
// 0, 1 and 2 in that order. Only the heavy all-reduce is critical. The best
// first move swaps it with the light one onto the medium link (the model's
// time falls to about 32 us, against 72 us for the swap that leaves the
// 64 KiB one on the slow link); it is still critical there, and the second
// move swaps it with the 64 KiB one onto the fast link. The path's end is
// rolled out and kept.
// CHECK: remark: walk start [0,1,2]
// CHECK-NEXT: path 0: [1,0,2]
// CHECK-NEXT: path 0: [2,0,1]
// CHECK-NEXT: trial [2,0,1] rollout {{[0-9]+}} ns kept
// CHECK-NEXT: walk end [2,0,1] rollout

// walk_takes_best_move: only the heavy all-reduce's axis grouped, first-fit
// on the slow digit 0. Both other digits speed it; the step takes the fast
// digit 2, which gains most, over the medium digit 1 listed first.
// BEST: remark: walk start [0]
// BEST-NEXT: path 0: [2]
// BEST-NEXT: trial [2] rollout {{[0-9]+}} ns kept
// BEST-NEXT: walk end [2]
module {
  sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>
  func.func @main(
      %arg0: tensor<256x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<64x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>},
      %arg4: tensor<128x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"z"}]>},
      %arg5: tensor<2x128xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"z"}, {}]>})
      -> (tensor<256x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<128x128xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<256x2xf32>, tensor<2x256xf32>) -> tensor<256x256xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<64x2xf32>, tensor<2x64xf32>) -> tensor<64x64xf32>
    %2 = stablehlo.dot_general %arg4, %arg5, contracting_dims = [1] x [0] :
      (tensor<128x2xf32>, tensor<2x128xf32>) -> tensor<128x128xf32>
    return %0, %1, %2 : tensor<256x256xf32>, tensor<64x64xf32>, tensor<128x128xf32>
  }
}
