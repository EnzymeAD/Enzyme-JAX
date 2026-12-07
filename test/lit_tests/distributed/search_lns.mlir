// The large neighbourhood search on two independent matmuls (search_leaf_parts'
// input). Its counts depend on the random walk, so only properties of them are
// checked.

// The winner applies: the output verifies and main reads no logical axis. The
// products it replaces are erased, so no product on a logical axis is left at
// module level. (The other unused module-level definitions are left for
// canonicalization.)
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=30" %s | FileCheck %s --check-prefixes=WINNER,NODEAD
// NODEAD-NOT: axis.product ({{.*}}logical_mesh_axis
// WINNER: "distributed.DistributedFunction"
// WINNER-NOT: logical_mesh_axis

// With a budget of one rollout the start plan is the answer and no move is made.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=1 log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET_ONE
// BUDGET_ONE: distributed-search-strategies: lns: 1 rollouts, 0 moves, 0 met-plan hits, 0 restarts,

// The rollouts stay within the budget, which holds because this fixture's
// links are equal, so its walks roll out no trials; and plans plus met-plan
// hits count the start plan, one child per move and one plan per restart.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 log-progress=true" %s -o /dev/null 2> %t.evaluations
// RUN: FileCheck %s --check-prefix=EVALUATIONS < %t.evaluations
// RUN: test $(sed -n 's/.* lns: \([0-9]*\) rollouts.*/\1/p' %t.evaluations) -le 40
// RUN: test "$(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves, \([0-9]*\) met-plan hits, \([0-9]*\) restarts, .*, \([0-9]*\) plans,.*/\4 \1 \2 \3/p' %t.evaluations | awk '{ print $1 + $3 - 1 - $2 - $4 }')" = 0
// EVALUATIONS: distributed-search-strategies: lns: {{[0-9]+}} rollouts,

// The same seed gives the same output, IR and counters both, all but the
// end line's CPU seconds.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=30 search-seed=7 log-progress=true" %s > %t.first 2>&1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=30 search-seed=7 log-progress=true" %s > %t.second 2>&1
// RUN: FileCheck %s --check-prefix=SAME_SEED < %t.first
// RUN: diff <(sed 's/, [0-9.]* s CPU$//' %t.first) <(sed 's/, [0-9.]* s CPU$//' %t.second)
// SAME_SEED: distributed-search-strategies: lns: {{[0-9]+}} rollouts,

// Reading cores through the part cache changes no decision: the output and
// the counters (all but the end line's CPU seconds) are the same with the
// cache off, and in positional mode. The
// program has five plans, so the search runs to its move cap; a lower cap
// keeps the uncached estimates cheap.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=1000 log-progress=true part-cache=off" %s > %t.cache_off 2>&1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=1000 log-progress=true part-cache=on" %s > %t.cache_on 2>&1
// RUN: FileCheck %s --check-prefix=PART_CACHE_SAME < %t.cache_on
// RUN: diff <(sed 's/, [0-9.]* s CPU$//' %t.cache_off) <(sed 's/, [0-9.]* s CPU$//' %t.cache_on)
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=1000 log-progress=true part-cache=positional" %s > %t.cache_positional 2>&1
// RUN: diff <(sed 's/, [0-9.]* s CPU$//' %t.cache_off) <(sed 's/, [0-9.]* s CPU$//' %t.cache_positional)
// PART_CACHE_SAME: distributed-search-strategies: lns: {{[0-9]+}} rollouts,

// Every cache hit agrees with a fresh read of the same part.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=1000 log-progress=true part-cache=check" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PART_CACHE_CHECK
// PART_CACHE_CHECK: distributed-search-strategies: lns: {{[0-9]+}} rollouts,

// The same holds for a communicating term kernel on a mesh whose links differ,
// whose price reads those links.
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=20 log-progress=true part-cache=check" %S/search_lns_term_kernel_links.mlir.txt -o /dev/null 2>&1 | FileCheck %s --check-prefix=PART_CACHE_CHECK_LINKS
// PART_CACHE_CHECK_LINKS: distributed-search-strategies: lns: {{[0-9]+}} rollouts,

// Main/info.json counts the cache's hits and misses; with the cache off it is
// never consulted.
// RUN: rm -rf %t.counts && mkdir -p %t.counts/on %t.counts/off
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.counts/on module-name=countsmod" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 lns-destroys=random,blamed,color-group,operator-neighborhood,fix lns-repairs=random" %s -o /dev/null
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.counts/off module-name=countsmod" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=1000 part-cache=off" %s -o /dev/null
// RUN: cat %t.counts/on/countsmod-*/Main/info.json | FileCheck %s --check-prefix=PART_CACHE_COUNTS
// RUN: cat %t.counts/off/countsmod-*/Main/info.json | FileCheck %s --check-prefix=PART_CACHE_COUNTS_OFF
// PART_CACHE_COUNTS: "part_cache":{"detail_reads":{{[0-9]+}},"edges":{"hits":{{[1-9][0-9]*}},"misses":{{[1-9][0-9]*}}},"hits":{{[1-9][0-9]*}},"kernels":{"hits":{{[1-9][0-9]*}},"misses":{{[1-9][0-9]*}}},"misses":{{[1-9][0-9]*}}}
// PART_CACHE_COUNTS_OFF: "part_cache":{"detail_reads":{{[0-9]+}},"edges":{"hits":0,"misses":0},"hits":0,"kernels":{"hits":0,"misses":0},"misses":0}

// This fixture's links are equal, so every plan's assignment is skipped: its
// start stays first-fit and, with no operator that estimates gains (the `on`
// run above), the median part cache reads nothing.
// RUN: cat %t.counts/on/countsmod-*/Main/info.json | FileCheck %s --check-prefix=UNIFORM_MEDIAN
// RUN: test "$(sed -n 's/.*"assignment":{"fallbacks":\([0-9]*\),"moved":\([0-9]*\),"skipped":\([0-9]*\),"solved":\([0-9]*\)}.*"plans":\([0-9]*\),.*/\1 \2 \3 \4 \5/p' %t.counts/on/countsmod-*/Main/info.json | awk '{ print ($1 == 0) && ($4 == 0) && ($3 == $5) }')" = 1
// UNIFORM_MEDIAN: "median_part_cache":{"detail_reads":0,"edges":{"hits":0,"misses":0},"hits":0,"kernels":{"hits":0,"misses":0},"misses":0}

// The fix destroy is available only where an exchange scores. On this
// fixture's equal links no exchange changes the model's time, so every fix
// draw is unavailable and the random destroy is drawn instead: fix is never
// used, and random serves every move, so an unavailable draw spends no move.
// RUN: rm -rf %t.fix && mkdir -p %t.fix/unavailable %t.fix/with
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.fix/unavailable module-name=fixmod" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=30 search-moves=300 lns-destroys=fix,random" %s -o /dev/null
// RUN: cat %t.fix/unavailable/fixmod-*/Main/info.json | FileCheck %s --check-prefix=UNAVAILABLE_FIX
// UNAVAILABLE_FIX: "destroys":{{.*}}"fix":{"unavailable":{{[1-9][0-9]*}},"used":0},{{.*}}"random":{"unavailable":0,"used":[[MOVES:[1-9][0-9]*]]}}
// UNAVAILABLE_FIX-SAME: "moves":[[MOVES]],

// The opportunity destroy is available only where a digit is blocked. Here
// each dot has one digit, its contracting axis, and the mesh two mesh digits,
// so no digit is ever blocked: every opportunity draw is unavailable and the
// random destroy serves every move.
// RUN: rm -rf %t.opportunity && mkdir -p %t.opportunity
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.opportunity module-name=opportunitymod" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=30 search-moves=300 lns-destroys=opportunity,random" %s -o /dev/null
// RUN: cat %t.opportunity/opportunitymod-*/Main/info.json | FileCheck %s --check-prefix=UNAVAILABLE_OPPORTUNITY
// UNAVAILABLE_OPPORTUNITY: "destroys":{{.*}}"opportunity":{"unavailable":{{[1-9][0-9]*}},"used":0},"random":{"unavailable":0,"used":[[MOVES:[1-9][0-9]*]]}}
// UNAVAILABLE_OPPORTUNITY-SAME: "moves":[[MOVES]],

// On two link classes a restart can make current a plan that splits the two
// contracting axes over the slow and the fast link, where merging them onto
// the fast one gains on the model: the fix is used, and the winner applies.
// The early stop is off and the patience short, so that the search spends
// its moves on restarts, and random repairs also reach the split plan.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.fix/with module-name=fixmod" --verify-each --distributed-search-strategies="search-rollouts=40 search-moves=2000 lns-destroys=fix,random lns-repairs=random,greedy,regret patience=30 early-stop=off" %s -o %t.fix/with.out
// RUN: FileCheck %s --check-prefix=WINNER < %t.fix/with.out
// RUN: cat %t.fix/with/fixmod-*/Main/info.json | FileCheck %s --check-prefix=WITH_FIX
// WITH_FIX: "fix":{"unavailable":{{[0-9]+}},"used":{{[1-9][0-9]*}}}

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
