// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 lns-repairs=random,greedy,regret search-rollouts=40 search-moves=300 memory-capacity=1000 memory-check=true log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SCREEN
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 lns-repairs=random,greedy,regret search-rollouts=40 search-moves=300 memory-capacity=1000 memory-check=true log-progress=true memory-screen=off" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OFF
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 lns-repairs=random,greedy,regret search-rollouts=40 search-moves=300 memory-check=true log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NOCAP

// RUN: rm -rf %t.dominance0.logs && mkdir -p %t.dominance0.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.dominance0.logs module-name=exact" --distributed-search-strategies="lns-repairs=random,greedy,regret search-rollouts=100000 search-moves=3000 search-seed=0 memory-capacity=1000 memory-entry=off log-progress=true memory-screen=dominance early-stop=off" %s -o %t.dominance0.mlir 2> %t.dominance0.log
// RUN: awk 1 %t.dominance0.logs/exact-*/Candidates/*/info.json | sed -E 's/.*"binding":(\[[^]]*\]).*"parent_uid":([^,]*),"plan":(\[.*\]),"plan_id".*"rollout_time":([^,}]*).*"uid":([0-9]+).*/\5 \2 \3 \1 \4/' | sort > %t.dominance0.candidates
// RUN: rm -rf %t.off0.logs && mkdir -p %t.off0.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.off0.logs module-name=exact" --distributed-search-strategies="lns-repairs=random,greedy,regret search-rollouts=100000 search-moves=3000 search-seed=0 memory-capacity=1000 memory-entry=off log-progress=true memory-screen=off early-stop=off" %s -o %t.off0.mlir 2> %t.off0.log
// RUN: awk 1 %t.off0.logs/exact-*/Candidates/*/info.json | sed -E 's/.*"binding":(\[[^]]*\]).*"parent_uid":([^,]*),"plan":(\[.*\]),"plan_id".*"rollout_time":([^,}]*).*"uid":([0-9]+).*/\5 \2 \3 \1 \4/' | sort > %t.off0.candidates
// RUN: sed 's/distributed.logging_root = "[^"]*"//' %t.dominance0.mlir > %t.dominance0.module
// RUN: sed 's/distributed.logging_root = "[^"]*"//' %t.off0.mlir > %t.off0.module
// RUN: diff %t.dominance0.module %t.off0.module
// RUN: comm -23 %t.dominance0.candidates %t.off0.candidates | FileCheck %s --allow-empty --check-prefix=SUBSET
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.dominance0.log > %t.dominance0.moves
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.off0.log > %t.off0.moves
// RUN: diff %t.dominance0.moves %t.off0.moves
// RUN: FileCheck %s --check-prefix=GUARD --input-file=%t.dominance0.log
// RUN: rm -rf %t.dominance11.logs && mkdir -p %t.dominance11.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.dominance11.logs module-name=exact" --distributed-search-strategies="lns-repairs=random,greedy,regret search-rollouts=100000 search-moves=3000 search-seed=11 memory-capacity=1000 memory-entry=off log-progress=true memory-screen=dominance early-stop=off" %s -o %t.dominance11.mlir 2> %t.dominance11.log
// RUN: awk 1 %t.dominance11.logs/exact-*/Candidates/*/info.json | sed -E 's/.*"binding":(\[[^]]*\]).*"parent_uid":([^,]*),"plan":(\[.*\]),"plan_id".*"rollout_time":([^,}]*).*"uid":([0-9]+).*/\5 \2 \3 \1 \4/' | sort > %t.dominance11.candidates
// RUN: rm -rf %t.off11.logs && mkdir -p %t.off11.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.off11.logs module-name=exact" --distributed-search-strategies="lns-repairs=random,greedy,regret search-rollouts=100000 search-moves=3000 search-seed=11 memory-capacity=1000 memory-entry=off log-progress=true memory-screen=off early-stop=off" %s -o %t.off11.mlir 2> %t.off11.log
// RUN: awk 1 %t.off11.logs/exact-*/Candidates/*/info.json | sed -E 's/.*"binding":(\[[^]]*\]).*"parent_uid":([^,]*),"plan":(\[.*\]),"plan_id".*"rollout_time":([^,}]*).*"uid":([0-9]+).*/\5 \2 \3 \1 \4/' | sort > %t.off11.candidates
// RUN: sed 's/distributed.logging_root = "[^"]*"//' %t.dominance11.mlir > %t.dominance11.module
// RUN: sed 's/distributed.logging_root = "[^"]*"//' %t.off11.mlir > %t.off11.module
// RUN: diff %t.dominance11.module %t.off11.module
// RUN: comm -23 %t.dominance11.candidates %t.off11.candidates | FileCheck %s --allow-empty --check-prefix=SUBSET
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.dominance11.log > %t.dominance11.moves
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.off11.log > %t.off11.moves
// RUN: diff %t.dominance11.moves %t.off11.moves
// RUN: FileCheck %s --check-prefix=GUARD --input-file=%t.dominance11.log

// Dominance screening under a device memory capacity, on print_lns_memory.mlir's
// chain, whose plans hold 768 to 2048 bytes at their fullest point, so that at
// a capacity of 1000 bytes most plans overflow. Each check prefix is one case,
// and each run compares every evaluated plan's account with its parts. No
// winner or rollout count is pinned. Every search names every repair, since
// here the random repair is the one that gives children other than the
// current plan.

// dominance_screens: once the current plan overflows less than some children,
// those children are screened without a rollout.
// SCREEN: lns memory: capacity 1000, {{.*}} screened {{[1-9][0-9]*}},

// dominance_off: with memory-screen=off every child is rolled out.
// OFF: lns memory: capacity 1000, {{.*}} screened 0, screened again 0, rolled out after screening 0

// dominance_exact: on links of different bandwidths, so that a plan's
// binding changes its record, and with an unbounded rollout budget, the same
// move cap and the early stop off (it counts rollouts, which screening
// saves), screening changes no move. The answer and the counts of
// restarts, new bests and accepted moves equal those of memory-screen=off, and
// every plan rolled out has the uid, parent, plan in its group order, record
// binding and record time it has there. The seeds cover a restart to a plan
// screened before (seed 0) and a screened child met again and accepted (seed
// 11); each must be rolled out in the group order it was first met in. The
// guard keeps the case from passing without those paths.
// SUBSET-NOT: {{.}}
// GUARD: rolled out after screening {{[1-9][0-9]*}}

// dominance_no_capacity: without a capacity nothing is screened.
// NOCAP: lns memory: capacity none, {{.*}} screened 0, screened again 0, rolled out after screening 0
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
