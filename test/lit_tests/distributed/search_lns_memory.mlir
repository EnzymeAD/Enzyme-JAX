// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=40 memory-capacity=1000 memory-entry=off memory-check=true log-progress=true dump-best=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CAPACITY
// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.dir module-name=memory" --distributed-search-strategies="chunks=off search-rollouts=40 memory-capacity=1000 memory-entry=off" %s -o /dev/null
// RUN: cat %t.dir/memory-*/Main/info.json | FileCheck %s --check-prefix=MAIN_INFO
// RUN: cat %t.dir/memory-*/Candidates/1/info.json | FileCheck %s --check-prefix=CANDIDATE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=40 log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_CAPACITY

// The plan search under a device memory capacity, on print_lns_memory.mlir's
// chain, whose plans hold up to 2560 bytes at their fullest point. Each check
// prefix is one case. No winner is pinned. The search starts from nothing
// sharded (memory-entry=off), so that its first record overflows.

// search_memory_check: every evaluated plan's account agrees with its parts
// (a difference would fail the search), plans overflow the capacity of 1000
// bytes, and the answer's overflow is reported.
// CAPACITY: // rollout {{.*}} ns, overflow {{[0-9]+}} B
// CAPACITY: lns memory: capacity 1000, answer overflow {{[0-9]+}} B, {{[1-9][0-9]*}} overflowing rollouts, {{[1-9][0-9]*}} checks

// search_memory_logs: Main/info.json reports the memory counters and their
// CPU, and each candidate log its overflow; the start plan, nothing sharded,
// overflows by 2560 - 1000 bytes. Chunking is off: the first check reads
// cpu_seconds up to memory, which chunking's own CPU object would break.
// MAIN_INFO: "cpu_seconds":{{[{][^}]*}}"memory":
// MAIN_INFO: "memory":{"answer_overflow":{{[0-9]+}},"capacity":1000,"checks":0,
// MAIN_INFO-DAG: "held_overflow":true
// MAIN_INFO-DAG: "overflowing_rollouts":{{[1-9][0-9]*}}
// MAIN_INFO-DAG: "entry":"off"
// MAIN_INFO-DAG: "entry_plans":0
// MAIN_INFO-DAG: "entry_unfit":0
// MAIN_INFO-DAG: "entry_draws":0
// MAIN_INFO-DAG: "entry_relief_steps":0
// MAIN_INFO-DAG: "entry_evictions":0
// MAIN_INFO-DAG: "start_draws":0
// MAIN_INFO-DAG: "start_violation":{{[1-9][0-9]*}}
// MAIN_INFO-DAG: "repair":"pressure"
// MAIN_INFO-DAG: "pressure_repairs":{{[0-9]+}}
// MAIN_INFO-DAG: "pressure_relief_steps":{{[0-9]+}}
// MAIN_INFO-DAG: "pressure_evictions":{{[0-9]+}}
// MAIN_INFO-DAG: "pressure_fit":{{[0-9]+}}
// MAIN_INFO-DAG: "pressure_improved":{{[0-9]+}}
// MAIN_INFO-DAG: "pressure_parent_again":{{[0-9]+}}
// MAIN_INFO-DAG: "moves_over":{{[0-9]+}}
// MAIN_INFO-DAG: "moves_in_band":{{[0-9]+}}
// MAIN_INFO-DAG: "overflow_falls":{{[0-9]+}}
// MAIN_INFO-DAG: "early_stop_held":{{[0-9]+}}
// CANDIDATE: "overflow":1560

// search_no_capacity: without a capacity the search reports no memory.
// NO_CAPACITY: lns: {{[0-9]+}} rollouts
// NO_CAPACITY-NOT: lns memory
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %a: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %w: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
      -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %x = stablehlo.negate %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    %x2 = stablehlo.custom_call @enzymexla_reshard_point(%x) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %y = stablehlo.exponential %x2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    %z = stablehlo.add %y, %w {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}
