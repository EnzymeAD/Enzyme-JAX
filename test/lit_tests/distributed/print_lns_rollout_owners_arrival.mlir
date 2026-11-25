// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<8, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;4;1,3 binding=0,1,2 events=true rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OWNER_ARRIVAL

// owner_arrival: print_lns_rollout_owners.mlir's edge (input side axes 0, 1
// and 2, output side 3, 4 and 2) on the three mesh digits of one physical axis
// of extent 8, one permute covering all three. Axis 0 leaves mesh digit 0 and
// owns it; axis 4 arrives at mesh digit 1, which owns nothing; axis 1 leaves
// mesh digit 2 for axis 3 and owns it. The step is on one physical axis, so
// the two owned mesh digits split it evenly, and the kernel's delay with it.
// OWNER_ARRIVAL: event 0: permute step 0 chain 0 {{.*}} digits [0 1 2]
// OWNER_ARRIVAL: rollout time
// OWNER_ARRIVAL: op 1: step 1 {{.*}} slices [0: 6010] delays [0@0:3005 1@2:3005]{{$}}
// OWNER_ARRIVAL: event 0: {{.*}} owners [0@0:0.50 1@2:0.50]{{$}}
module {
  sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>
  func.func @main(%a: tensor<8x8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {"y"}]>}) -> (tensor<8x8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>}) {
    %0 = stablehlo.custom_call @enzymexla_reshard_point(%a) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, m])->([k, l, m]) {i=8, j=8, k=8, l=8, m=8}, custom>} : (tensor<8x8x8xf32>) -> tensor<8x8x8xf32>
    %1 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>} : tensor<8x8x8xf32>
    return %1 : tensor<8x8x8xf32>
  }
}
