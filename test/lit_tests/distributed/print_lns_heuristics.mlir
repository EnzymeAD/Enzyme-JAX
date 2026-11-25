// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;3 binding=0,1 rollout=true heuristics=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CRITICAL_ONLY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,3;1 binding=1,0 heuristics=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPLIT
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=1 heuristics=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_BINDING
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=0,1 binding=0 heuristics=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ILLEGAL_PLAN

// The credit and blame of a bound plan's digits, as the LNS's blamed destroy
// ranks them, beside the rollout they are read from. Each RUN line is one
// case, named by its check prefix. Logical axes 0, 1 and 2 are the first
// dot_general's rows, contracting axis and columns; axis 3 is the second's
// contracting axis. The first dot moves a 4 MiB replicated result and takes
// 2 x 1024 x 1024 x 2 flop at 1e6 flop/ns, 4.1943 ns unsharded. The second
// dot's 4-byte result is negated before it is returned, and its kernels take
// millionths of a nanosecond.

// critical_only: axis 1 on mesh digit 0 and axis 3 on mesh digit 1, each
// all-reduce on its own link. The negate waits 6000 ns for the second
// all-reduce (event 3), but `end` waits for the first (event 2) until
// 89888 ns, so the rollout's critical path is the first dot, its all-reduce
// and `end`, and the negate is off it.
//  - Blame: `end` is the only critical kernel with a delay, and its delays
//    name 1@0 alone, 83886 ns. 3@1 gets nothing from the negate's 6000 ns,
//    which is off the critical path.
//  - Credit: the first dot (step 0) is critical and carries 1@0 alone, which
//    saves 4.1943 - 2.09715 ns. The second dot (step 1) is off the path, so
//    3@1 earns nothing.
// CRITICAL_ONLY: op 4: step 4
// CRITICAL_ONLY-SAME: delays [3@1:6000]{{$}}
// CRITICAL_ONLY-NEXT: op 5: step 5
// CRITICAL_ONLY-SAME: delays [1@0:83886]{{$}}
// CRITICAL_ONLY: rollout critical [0 2 5]
// CRITICAL_ONLY: remark: heuristics
// CRITICAL_ONLY-NEXT: digit 1@0: credit 2.09715 blame 83886 net -83883.9
// CRITICAL_ONLY-NEXT: digit 3@1: credit 0 blame 0 net 0
// CRITICAL_ONLY-NEXT: step 0: unsharded 4.1943 sharded 2.09715 critical 1
// CRITICAL_ONLY-NEXT: step 1: unsharded {{.*}} critical 0
// CRITICAL_ONLY-NEXT: step 4: unsharded {{.*}} critical 0

// split: axes 0 and 3 in group 0 on mesh digit 1, axis 1 in group 1 on mesh
// digit 0. The first dot carries 0@0 and 1@1, so its saving, 4.1943 -
// 1.04858 ns, is split evenly between them: 1.57286 ns each.
// SPLIT: remark: heuristics
// SPLIT-NEXT: digit 0@0: credit 1.57286 blame
// SPLIT-NEXT: digit 3@0: credit 0 blame
// SPLIT-NEXT: digit 1@1: credit 1.57286 blame
// SPLIT-NEXT: step 0: unsharded 4.1943 sharded 1.04858 critical 1

// no_binding: heuristics reads a bound plan.
// NO_BINDING: error: heuristics needs a plan and a binding

// illegal_plan: axes 0 and 1, the first dot's rows and contracting axis,
// conflict, so no group holds both.
// ILLEGAL_PLAN: error: heuristics needs a legal plan
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1024x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1024x2xf32>, tensor<2x1024xf32>) -> tensor<1024x1024xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %2 = stablehlo.negate %1 : tensor<1x1xf32>
    return %0, %2 : tensor<1024x1024xf32>, tensor<1x1xf32>
  }
}
