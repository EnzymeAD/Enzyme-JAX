// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=defaultmod" --verify-each --distributed-search-strategies="search-rollouts=20" %s -o /dev/null
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=listmod" --verify-each --distributed-search-strategies="search-rollouts=20 rollout-order=list" %s -o /dev/null
// RUN: cat %t.dir/listmod-*/Main/info.json | FileCheck %s --check-prefix=LIST
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=nowinner" --verify-each --distributed-search-strategies="search-rollouts=20 rollout-order=greedy schedule-winner=false chunks=off" %s -o /dev/null
// RUN: cat %t.dir/nowinner-*/Main/info.json | FileCheck %s --check-prefix=NO_WINNER
// RUN: cat %t.dir/defaultmod-*/Main/info.json | FileCheck %s
// RUN: test $(sed -n 's/.*"schedule":{[^}]*"passes":\([0-9]*\).*/\1/p' %t.dir/defaultmod-*/Main/info.json) -le $((4 * $(sed -n 's/.*"schedule":{[^}]*"lists":\([0-9]*\).*/\1/p' %t.dir/defaultmod-*/Main/info.json)))
// RUN: test $(( $(sed -n 's/.*"schedule":{[^}]*"lists":\([0-9]*\).*/\1/p' %t.dir/defaultmod-*/Main/info.json) + $(sed -n 's/.*"schedule":{[^}]*"reused":\([0-9]*\).*/\1/p' %t.dir/defaultmod-*/Main/info.json) )) -ge $(sed -n 's/.*"rollouts":\([0-9]*\).*/\1/p' %t.dir/defaultmod-*/Main/info.json)
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=walkmod" --verify-each --distributed-search-strategies="search-rollouts=20 rollout-order=greedy-walk" %s -o /dev/null
// RUN: cat %t.dir/walkmod-*/Main/info.json | FileCheck %s
// RUN: test $(( $(sed -n 's/.*"schedule":{[^}]*"lists":\([0-9]*\).*/\1/p' %t.dir/walkmod-*/Main/info.json) + $(sed -n 's/.*"schedule":{[^}]*"reused":\([0-9]*\).*/\1/p' %t.dir/walkmod-*/Main/info.json) )) -ge $(sed -n 's/.*"rollouts":\([0-9]*\).*/\1/p' %t.dir/walkmod-*/Main/info.json)
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=capmod" --verify-each --distributed-search-strategies="search-rollouts=20 rollout-order=greedy memory-capacity=100000" %s -o /dev/null
// RUN: cat %t.dir/capmod-*/Main/info.json | FileCheck %s
// RUN: test $(( $(sed -n 's/.*"schedule":{[^}]*"lists":\([0-9]*\).*/\1/p' %t.dir/capmod-*/Main/info.json) + $(sed -n 's/.*"schedule":{[^}]*"reused":\([0-9]*\).*/\1/p' %t.dir/capmod-*/Main/info.json) )) -ge $(sed -n 's/.*"rollouts":\([0-9]*\).*/\1/p' %t.dir/capmod-*/Main/info.json)

// The fixture of search_lns_logging.mlir searched under the default rollout
// order (greedy), greedy-walk and greedy with a memory capacity. Every binding
// rolled out is scheduled (lists) or reuses a kept schedule (reused), so lists
// plus reused is at least the rollouts; a list takes at most four scheduler
// passes. The counts are otherwise matched loosely.
// CHECK: "cpu_seconds":{{{.*}}"schedule":{{[-+.e0-9]+}},
// CHECK-SAME: "schedule":{"held":{{[0-9]+}},"lists":{{[1-9][0-9]*}},"moved":{{[0-9]+}},"pairs_broken":{{[0-9]+}},"passes":{{[1-9][0-9]*}},"reused":{{[0-9]+}}}

// Under rollout-order=list no rollout is scheduled, so nothing is counted.
// LIST: "lns":{
// LIST-NOT: "schedule":{

// Without schedule-winner the answer's schedule is neither written nor
// logged. Chunking is off, since chunk runs under greedy need schedule-winner.
// NO_WINNER-NOT: "winner_schedule"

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
