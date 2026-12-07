// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=testmod commit=deadbeef" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 chunks=off search-rollouts=20 log-progress=true dump-best=true" %s -o %t.out 2> %t.stderr
// RUN: cat %t.dir/testmod-*/Main/info.json | FileCheck %s --check-prefix=MAIN_INFO
// RUN: test $(ls -d %t.dir/testmod-*/Candidates/*/ | wc -l) -eq $(sed -n 's/.*"plans":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json)
// RUN: test $(sed -n 's/.*"rollouts":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json) -ge $(sed -n 's/.*"plans":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json)
// RUN: test $(cat %t.dir/testmod-*/Candidates/*/info.json | grep -o '"plan_id":"[^"]*"' | sort -u | wc -l) -eq $(ls -d %t.dir/testmod-*/Candidates/*/ | wc -l)
// RUN: cat %t.dir/testmod-*/Candidates/$(sed -n 's/.*"best_candidate_uid":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json)/info.json | FileCheck %s --check-prefix=WINNER
// RUN: test "$(sed -n 's/.* lns: \([0-9]*\) rollouts, [0-9]* moves, \([0-9]*\) met-plan hits.*/\1 \2/p' %t.stderr)" = "$(sed -n 's/.*"met_plan_hits":\([0-9]*\).*"rollouts":\([0-9]*\).*/\2 \1/p' %t.dir/testmod-*/Main/info.json)"
// RUN: test "$(sed -n 's/.*distributed.logging_candidate_uid = \([0-9]*\) : i64.*/\1/p' %t.out)" = "$(sed -n 's/.*"best_candidate_uid":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json)"
// RUN: FileCheck %s --check-prefix=DUMP_BEST < %t.stderr

// The 2-axis fixture of search_candidate_summary_schedule.mlir, searched with
// a logging root. Its mesh's physical axis 0 is the slower link, so a plan's
// assignment has links to choose between. The checks cover the logs' structure
// and match every search-dependent number loosely.

// llvm::json sorts keys alphabetically, so this pins Main/info.json's key set,
// all but the early stop's own (search_lns_early_stop.mlir): the run's
// identity and counts, and the `lns` counters, budget, CPU and wall seconds,
// convergence trace (search_lns_convergence_trace.mlir) and early stop.
// The defaults add more:
//  - unit-plans=sparse, the units' counters and the winner's units
//    (search_lns_sparse.mlir checks them);
//  - rollout-order=greedy, the schedule counters and CPU
//    (search_lns_rollout_order.mlir checks them);
//  - schedule-winner, the winner's schedule.
// chunks=off leaves out the default chunking's counters and CPU (the
// search_lns_chunks lits check them).
// Every built destroy but opportunity and fix is always available, so only
// those two can count as unavailable.
// MAIN_INFO: {"best_candidate_uid":{{[0-9]+}},"commit_or_version":"deadbeef","input_module_name":"testmod","lns":{"accepted":{{[0-9]+}},"assignment":{"fallbacks":{{[0-9]+}},"moved":{{[0-9]+}},"skipped":{{[0-9]+}},"solved":{{[0-9]+}}},"best_trace":[{{.*}}],"budget":20,"cpu_seconds":{"binding":{{[-+.e0-9]+}},"estimates":{{[-+.e0-9]+}},"events":{{[-+.e0-9]+}},"fix":{{[-+.e0-9]+}},"heuristics":{{[-+.e0-9]+}},"logging":{{[-+.e0-9]+}},"moves":{{[-+.e0-9]+}},"parts":{{[-+.e0-9]+}},"schedule":{{[-+.e0-9]+}},"simulation":{{[-+.e0-9]+}},"total":{{[-+.e0-9]+}},"units":{"sparse":{{[-+.e0-9]+}}},"walk":{{[-+.e0-9]+}}},"destroys":{"blamed":{"unavailable":0,"used":{{[0-9]+}}},"color-group":{"unavailable":0,"used":{{[0-9]+}}},"fix":{"unavailable":{{[0-9]+}},"used":{{[0-9]+}}},"operator-neighborhood":{"unavailable":0,"used":{{[0-9]+}}},"opportunity":{"unavailable":{{[0-9]+}},"used":{{[0-9]+}}},"random":{"unavailable":0,"used":{{[0-9]+}}}},"early_stop":{{[{][^[]*}},"episodes":[{{.*}}],"estimates":{"gains":{{[0-9]+}},"links":"hinted","unpriceable":{{[0-9]+}}},"infeasible":{{[0-9]+}},"median_part_cache":{"detail_reads":{{[0-9]+}},"edges":{"hits":{{[0-9]+}},"misses":{{[0-9]+}}},"hits":{{[0-9]+}},"kernels":{"hits":{{[0-9]+}},"misses":{{[0-9]+}}},"misses":{{[0-9]+}}},"met_plan_hits":{{[0-9]+}},"moves":{{[0-9]+}},"new_bests":{{[0-9]+}},"part_cache":{"detail_reads":{{[0-9]+}},"edges":{"hits":{{[0-9]+}},"misses":{{[0-9]+}}},"hits":{{[0-9]+}},"kernels":{"hits":{{[0-9]+}},"misses":{{[0-9]+}}},"misses":{{[0-9]+}}},"plans":[[PLANS:[1-9][0-9]*]],"repairs":{"greedy":{"used":{{[0-9]+}}},"random":{"used":{{[0-9]+}}},"regret":{"used":{{[0-9]+}}}},"restarts":{{[0-9]+}},"rollouts":{{[1-9][0-9]*}},"schedule":{{[{][^}]*}}},"units":{"answers":{{.*}}},"walk_kept":{{[0-9]+}},"walk_ratings":{{[0-9]+}},"wall_seconds":{{[-+.e0-9]+}},"winner_schedule":{"held":{{[0-9]+}},"model_time":{{[-+.e0-9]+}},"moved":{{[0-9]+}},"pairs_broken":{{[0-9]+}},"rollout_time":{{[-+.e0-9]+}},"written":true},"winner_units":[{{.*}}]},"num_candidates_scored":[[PLANS]],"num_logical_axes":2}

// The shell tests above check that:
//  - there is one candidate directory per plan evaluated for the first time,
//    so a met plan writes no log (search_lns_walk.mlir checks that walk
//    trials write none);
//  - each plan takes at least one rollout (the assignment starts each plan on
//    the fast link here, so its walk may roll out no trial);
//  - the candidate logs' plan ids are distinct: no plan is rolled out twice;
//  - the counters line on stderr and Main/info.json agree on the rollouts and
//    the met-plan hits;
//  - the winner's uid on the output module, which names its IR checkpoints, is
//    Main/info.json's best_candidate_uid.

// The winner's candidate log has every field, feasible and with its summary.
// WINNER: {"axis_bindings":[{"logging_id":{{[0-9]+}},"physical_factors":[{{.*}}]},{"logging_id":{{[0-9]+}},"physical_factors":[{{.*}}]}],"binding":[{{[0-9,]*}}],"infeasible":null,"parent_uid":{{[0-9]+|null}},"plan":[{{.*}}],"plan_id":"[{{.*}}]","priced_ok":true,"rollouts":{{[1-9][0-9]*}},"running_best_rollout_time":{{[-+.e0-9]+}},"scored_at_ms":{{[0-9]+}},"scored_sequence":{{[0-9]+}},"start_rollout_time":{{[-+.e0-9]+}},"strategy":"lns","summary":{"communication_time":{{[-+.e0-9]+}},"compute_time":{{[-+.e0-9]+}},"rollout_time":{{[-+.e0-9]+}},"total_time":{{[-+.e0-9]+}}},"uid":{{[0-9]+}}}

// dump-best and the logging root are read by the search, so no option is
// reported ignored, and the best candidate is dumped with its rollout time.
// DUMP_BEST-NOT: ignores
// DUMP_BEST: // Best search candidate (ok):
// DUMP_BEST-NEXT: // uid={{[0-9]+}}
// DUMP_BEST-NEXT: // rollout {{.*}} ns, sum of parts {{.*}} ns
// DUMP_BEST: distributed-search-strategies: lns: {{[0-9]+}} rollouts

// The assignments' median reads hit the median part cache, and every hit, and
// every part one part cache reuses from the other, agrees with a fresh read.
// The operators that estimate gains are left out: their reads are many, and
// search_lns_repairs.mlir checks them.
// RUN: rm -rf %t.check && mkdir -p %t.check
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.check module-name=checkmod" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=20 part-cache=check lns-destroys=random,blamed,color-group,operator-neighborhood,fix lns-repairs=random" %s -o /dev/null
// RUN: cat %t.check/checkmod-*/Main/info.json | FileCheck %s --check-prefix=MEDIAN_CACHE_CHECK
// MEDIAN_CACHE_CHECK: "median_part_cache":{"detail_reads":{{[0-9]+}},"edges":{"hits":{{[0-9]+}},"misses":{{[0-9]+}}},"hits":{{[1-9][0-9]*}},

// The candidate logs under part-cache=off equal those under on, except for
// the cache field of each priced part and the wall-clock time. When the walk
// keeps a plan's start binding, the plan's log is written from parts read
// before the walk rated other bindings, so this fails if an off-mode read
// overwrites the parts of an earlier one.
// RUN: rm -rf %t.modes && mkdir -p %t.modes/off %t.modes/on
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.modes/off module-name=modesmod" --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=20 part-cache=off" %s -o /dev/null
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.modes/on module-name=modesmod" --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=20 part-cache=on" %s -o /dev/null
// RUN: cat %t.modes/off/modesmod-*/Candidates/*/*.json | sed -e 's/"scored_at_ms":[0-9]*,//g' -e 's/"cache":"[a-z]*",\{0,1\}//g' > %t.modes/off.txt
// RUN: cat %t.modes/on/modesmod-*/Candidates/*/*.json | sed -e 's/"scored_at_ms":[0-9]*,//g' -e 's/"cache":"[a-z]*",\{0,1\}//g' > %t.modes/on.txt
// RUN: diff %t.modes/off.txt %t.modes/on.txt
// The walk rated at least one binding, without which the diff has nothing to
// catch.
// RUN: cat %t.modes/off/modesmod-*/Main/info.json | FileCheck %s --check-prefix=MODES_RATED
// MODES_RATED: "walk_ratings":{{[1-9][0-9]*}}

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
