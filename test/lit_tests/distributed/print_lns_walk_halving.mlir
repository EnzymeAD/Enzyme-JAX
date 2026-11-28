// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh48 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 24>, !distributed.physical_comm_axis<2, 12>, !distributed.physical_comm_axis<3, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.0e7, 5.0e7, 8.3e7, 1.0e9, 1.0e9], device_flops = 1.0e15, device_mem_bandwidth = 1.0e10}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2:1;2:4;3:7 binding=0,1,2 walk=true event-memory-factor=8" %s -o /dev/null 2>&1 | FileCheck %s

// walk_halves_back_along_path: a path whose end the rollout rejects, because
// the model ignores memory contention. Two small matmuls all-reduce 96 KiB
// each (logical axes 1 and 4) and a chain of two memory-bound kernels (an
// exponential, 157286 ns alone, then a matmul, 101581 ns) ends in an
// all-reduce of 128 KiB over the 3-way axis (logical axis 7, prime 3), which
// has the only digit of its prime and so never moves. Memory carries 10 B/ns
// and each all-reduce moves 8 B over memory per byte of volume.
// - Start [0,1,2]: both small all-reduces on 0.05 B/ns links (1966080 ns
//   each); the later one ends the model at 1992099 ns. The chain ends at
//   1867067 ns in the model (its all-reduce takes 9000 + 1579181 ns on
//   0.083 B/ns).
// - The descent moves the critical one (group 1) to the first free 1 B/ns
//   digit, 3 (model 1982090 ns, the other small all-reduce), then group 0
//   to the other, 4 (model 1867067 ns, the chain).
// - Rolled out, the end [4,3,2] loses: both fast all-reduces now move their
//   2 x 786432 B of memory traffic while the exponential runs, delaying the
//   chain by about 157 us to 2024354 ns, above the start's 1992266 ns.
// - The halfway point [0,3,2] delays the chain by about half that, staying
//   below the slow all-reduce's 1982090 ns, so it is kept. The descent from
//   it retraces the rejected point and stops.
// CHECK: remark: walk start [0,1,2]
// CHECK-NEXT: path 0: [0,3,2]
// CHECK-NEXT: path 0: [4,3,2]
// CHECK-NEXT: trial [4,3,2] rollout {{[0-9]+}} ns lost
// CHECK-NEXT: trial [0,3,2] rollout {{[0-9]+}} ns kept
// CHECK-NEXT: path 1: [4,3,2]
// CHECK-NEXT: walk end [0,3,2] rollout {{[0-9]+}} ns, 2 trials,
module {
  sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>
  func.func @main(
      %arg0: tensor<384x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<384x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>},
      %arg4: tensor<384x1536xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"z"}]>},
      %arg5: tensor<1536x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"z"}, {}]>})
      -> (tensor<384x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<384x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<384x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<384x2xf32>, tensor<2x64xf32>) -> tensor<384x64xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<384x2xf32>, tensor<2x64xf32>) -> tensor<384x64xf32>
    %e = stablehlo.exponential %arg4 : tensor<384x1536xf32>
    %2 = stablehlo.dot_general %e, %arg5, contracting_dims = [1] x [0] :
      (tensor<384x1536xf32>, tensor<1536x64xf32>) -> tensor<384x64xf32>
    return %0, %1, %2 : tensor<384x64xf32>, tensor<384x64xf32>, tensor<384x64xf32>
  }
}
