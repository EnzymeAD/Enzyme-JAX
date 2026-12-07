// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/greedy module-name=m" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-repairs=greedy" %s -o /dev/null
// RUN: cat %t.dir/greedy/m-*/Main/info.json | FileCheck %s --check-prefix=ONLY_GREEDY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/regret module-name=m" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-repairs=regret" %s -o /dev/null
// RUN: cat %t.dir/regret/m-*/Main/info.json | FileCheck %s --check-prefix=ONLY_REGRET
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/all module-name=m" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-repairs=random,greedy,regret" %s -o /dev/null
// RUN: test "$(sed -n 's/.*"estimates":{"gains":\([0-9]*\),.*"moves":\([0-9]*\),.*"repairs":{"greedy":{"used":\([0-9]*\)},"random":{"used":\([0-9]*\)},"regret":{"used":\([0-9]*\)}}.*/\1 \2 \3 \4 \5/p' %t.dir/all/m-*/Main/info.json | awk '{ print ($3 + $4 + $5 == $2) && ($2 > 0) && ($1 > 0) }')" = 1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-repairs=random,greedy,regret search-seed=3 log-progress=true" %s > %t.first 2>&1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-repairs=random,greedy,regret search-seed=3 log-progress=true" %s > %t.second 2>&1
// RUN: FileCheck %s --check-prefix=SAME_SEED < %t.first
// RUN: diff <(sed 's/, [0-9.]* s CPU$//' %t.first) <(sed 's/, [0-9.]* s CPU$//' %t.second)
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/check module-name=m" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-repairs=random,greedy,regret part-cache=check" %s -o /dev/null
// RUN: cat %t.dir/check/m-*/Main/info.json | FileCheck %s --check-prefix=CHECK_READS

// The LNS's repairs selected by lns-repairs, with every destroy. Each case is
// named by its check prefix. Checks are relations between Main/info.json's
// counters, not search outcomes; each search's winner is applied and verified
// (--verify-each). Main/info.json sorts its keys, so `estimates` comes before
// `moves` and `repairs` after it.
//
// The program is search_lns_destroys.mlir's (two dots, the second's result
// negated), on two link classes, so the gains the estimates give depend on
// the link a group is assumed to keep.

// Each single repair: every move used it and no other, and it estimated
// gains.
// ONLY_GREEDY: "estimates":{"gains":{{[1-9][0-9]*}},
// ONLY_GREEDY-SAME: "moves":[[MOVES:[1-9][0-9]*]],
// ONLY_GREEDY-SAME: "repairs":{"greedy":{"used":[[MOVES]]},"random":{"used":0},"regret":{"used":0}}
// ONLY_REGRET: "estimates":{"gains":{{[1-9][0-9]*}},
// ONLY_REGRET-SAME: "moves":[[MOVES:[1-9][0-9]*]],
// ONLY_REGRET-SAME: "repairs":{"greedy":{"used":0},"random":{"used":0},"regret":{"used":[[MOVES]]}}

// ALL (the shell test above): with every repair enabled, the repairs' uses
// sum to the moves, and gains were estimated.

// Two searches with every operator and one seed print the same winner and
// counters, all but the end line's CPU seconds.
// SAME_SEED: distributed-search-strategies: lns: {{[0-9]+}} rollouts, {{[0-9]+}} moves,

// CHECK (the last search): with every operator under part-cache=check, every
// part a gain estimate reads from the median part cache equals a fresh read,
// or the search fails. The estimates computed gains and hit the median cache,
// so the check had reads to compare.
// CHECK_READS: "estimates":{"gains":{{[1-9][0-9]*}},
// CHECK_READS-SAME: "median_part_cache":{"detail_reads":{{[0-9]+}},"edges":{"hits":{{[0-9]+}},"misses":{{[0-9]+}}},"hits":{{[1-9][0-9]*}},

// Part cache modes (the repairs): part-cache=check finds every hit equal to a
// fresh read, with both kernel and edge hits. The on, positional and off modes
// give the same progress line and the same plan id and binding for each
// candidate. One candidate's parts.json is the same under on and off except for
// the cache flags.
// RUN: rm -rf %t.modes && mkdir -p %t.modes
// RUN: for mode in on positional off check; do enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.modes/$mode module-name=m" --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 log-progress=true part-cache=$mode" %s -o /dev/null 2> %t.modes/$mode.err || exit 1; done
// RUN: cat %t.modes/check/m-*/Main/info.json | FileCheck %s --check-prefix=MODES_CHECK
// RUN: for mode in on positional off; do sed -n 's/.* lns: /lns: /p' %t.modes/$mode.err > %t.modes/$mode.line; cat %t.modes/$mode/m-*/Candidates/*/info.json | sed -n 's/.*"binding":\(\[[^]]*\]\).*"plan_id":\("[^"]*"\).*"uid":\([0-9]*\).*/\3 \1 \2/p' | sort -n > %t.modes/$mode.candidates; done
// RUN: diff %t.modes/on.line %t.modes/off.line && diff %t.modes/positional.line %t.modes/off.line
// RUN: diff %t.modes/on.candidates %t.modes/off.candidates && diff %t.modes/positional.candidates %t.modes/off.candidates
// RUN: test -s %t.modes/on.candidates
// RUN: uid=$(ls %t.modes/on/m-*/Candidates | sort -n | tail -1) && diff <(sed 's/"cache":[a-z]*//g' %t.modes/on/m-*/Candidates/$uid/parts.json) <(sed 's/"cache":[a-z]*//g' %t.modes/off/m-*/Candidates/$uid/parts.json)
// MODES_CHECK: "part_cache":{"detail_reads":{{[0-9]+}},"edges":{"hits":{{[1-9][0-9]*}},"misses":{{[0-9]+}}},"hits":{{[0-9]+}},"kernels":{"hits":{{[1-9][0-9]*}},

// The modes' searches give no LNS or early-stop options but the floor's (0 s,
// so that the runs compared don't depend on the machine), so the off mode's
// shows the defaults: the min stall is 60 rollouts and the idle moves twice
// the patience of 100, and no move used the random repair.
// RUN: cat %t.modes/off/m-*/Main/info.json | FileCheck %s --check-prefix=DEFAULTS
// DEFAULTS: "early_stop":{{[{].*}}"idle_moves":200,"min_rollouts":null,"min_seconds":0,"min_stall":60,
// DEFAULTS: "repairs":{"greedy":{"used":{{[0-9]+}}},"random":{"used":0},"regret":{"used":{{[0-9]+}}}}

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
