// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=1 events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ALL-REDUCE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=1 events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MEMORY-BOUND

// The events a bound plan forces on two independent matmuls on a 2x2 mesh.
// Logical axis 0 is the first dot_general's contracting axis, 1 the second's.
// Each RUN line is one case, named by its check prefix.

// events_matmul_all_reduce: the second dot's axis on mesh digit 1. Two kernel
// events, none for the first kernel's identity edge (step 2), and one
// all-reduce step after the second kernel: launch + round + 4 bytes over
// 50 B/ns, on physical axis 1 alone. `end` reads the first kernel through its
// identity edge and the all-reduce. The times alone match the leaf's sum of
// parts: the step's isolated duration rounds its 0.08 ns transfer away.
// ALL-REDUCE: remark: events{{$}}
// ALL-REDUCE-NEXT: event 0: kernel step 0 seconds {{[0-9.e-]+}} bytes 20 inputs []
// ALL-REDUCE-NEXT: event 1: kernel step 1 seconds {{[0-9.e-]+}} bytes 12 inputs []
// ALL-REDUCE-NEXT: event 2: all-reduce step 3 chain 0 latency 6000 ns volume [1:4] digits [1] after 1
// ALL-REDUCE-NEXT: event 3: kernel step 4 seconds 0 bytes 0 inputs [0 2]
// ALL-REDUCE-NEXT: events alone 6000.08 ns, sum of parts 6000 ns
// ALL-REDUCE: remark: events match the sum of parts

// events_memory_bound: at 1 B/ns of memory the all-reduce's memory traffic
// (2 x 4 bytes) outlasts its transfer, so its time alone is 8 ns above its
// isolated duration and the times alone exceed the sum of parts.
// MEMORY-BOUND: event 2: all-reduce step 3 chain 0 latency 6000 ns volume [1:4] digits [1] after 1
// MEMORY-BOUND: warning: events alone take {{[0-9.]+}} ns but the parts sum to {{[0-9.]+}} ns
// MEMORY-BOUND-NOT: events match the sum of parts
module {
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
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    return %0, %1 : tensor<1x1xf32>, tensor<1x1xf32>
  }
}
