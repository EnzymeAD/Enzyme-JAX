// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;2 binding=0,1 events=true rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OWNER_GATHER
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,4 binding=0 events=true rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OWNER_MOVE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1,3;0,4 binding=0,1 events=true rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OWNER_SPLIT

// The owners of an edge's communication events: the sharded digits the edge
// moves off its mesh digits. The reshard point gives the tensor's first two
// dimensions new logical axes and keeps the third: the edge's input side is
// axes 0, 1 and 2, its output side axes 3, 4 and 2. Each RUN line is one
// case, named by its check prefix.

// owner_gather: axis 0 on mesh digit 0 and axis 2 on mesh digit 1. The edge
// gathers axis 0, which is on the input side only, so it owns the gather.
// Axis 2 stays on mesh digit 1, which the gather doesn't cover.
// OWNER_GATHER: event 0: all-gather step 0 chain 0 {{.*}} digits [0]
// OWNER_GATHER: rollout time
// OWNER_GATHER: event 0: {{.*}} owners [0@0:1.00]{{$}}

// owner_move: axes 0 and 4 in one group on mesh digit 0, so the edge moves the
// digit from the first dimension to the second in one all-to-all. Axis 0
// leaves the digit and owns the event; axis 4 arrives there and owns nothing.
// OWNER_MOVE: event 0: all-to-all step 0 chain 0 {{.*}} digits [0]
// OWNER_MOVE: rollout time
// OWNER_MOVE: event 0: {{.*}} owners [0@0:1.00]{{$}}

// owner_split: two groups on the two mesh digits of one physical axis of
// extent 4, each moving a digit from one dimension to another: axis 1 leaves
// mesh digit 0 for axis 3, axis 0 leaves mesh digit 1 for axis 4. One permute
// covers both mesh digits, so it splits evenly over them, each owned by its
// leaving axis: 0.50 each. The kernel's delay, all of it the permute's slice,
// splits the same way. Both lists go by group, then axis.
// OWNER_SPLIT: event 0: permute step 0 chain 0 {{.*}} digits [0 1]
// OWNER_SPLIT: rollout time
// OWNER_SPLIT: op 1: step 1 {{.*}} slices [0: 6010] delays [1@0:3005 0@1:3005]{{$}}
// OWNER_SPLIT: event 0: {{.*}} owners [1@0:0.50 0@1:0.50]{{$}}
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%a: tensor<8x8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {"y"}]>}) -> (tensor<8x8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>}) {
    %0 = stablehlo.custom_call @enzymexla_reshard_point(%a) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, m])->([k, l, m]) {i=8, j=8, k=8, l=8, m=8}, custom>} : (tensor<8x8x8xf32>) -> tensor<8x8x8xf32>
    %1 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>} : tensor<8x8x8xf32>
    return %1 : tensor<8x8x8xf32>
  }
}
