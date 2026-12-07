// RUN: rm -rf %t.dir %t.dump-first-fit %t.dump-assigned && mkdir -p %t.dir %t.dump-first-fit %t.dump-assigned
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=walkmod" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 lns-repairs=random,greedy,regret search-moves=20 log-progress=true binding-start=first-fit dump-kernel-modules-to=%t.dump-first-fit" %s -o /dev/null 2> %t.walk
// RUN: FileCheck %s --check-prefix=WALK < %t.walk
// RUN: test "$(sed -n 's/.* lns: \([0-9]*\) rollouts, .*, \([0-9]*\) plans, \([0-9]*\) walk trials kept.*/\1 \2 \3/p' %t.walk | awk '{ print ($1 > $2) && ($3 >= 1) }')" = 1
// RUN: awk 1 %t.dir/walkmod-*/Candidates/*/info.json | FileCheck %s --check-prefix=WALK_LOG
// RUN: test $(ls -d %t.dir/walkmod-*/Candidates/*/ | wc -l) -eq $(sed -n 's/.*"plans":\([0-9]*\).*/\1/p' %t.dir/walkmod-*/Main/info.json)
// RUN: test "$(awk 1 %t.dir/walkmod-*/Candidates/*/info.json | sed -n 's/.*"binding":\[1\].*"start_rollout_time":\([-+.e0-9]*\),.*"summary":{.*"rollout_time":\([-+.e0-9]*\),.*/\2 \1/p' | awk '{ print $1 < $2 }')" = 1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 lns-repairs=random,greedy,regret search-moves=20 log-progress=true binding-walk=false" %s -o /dev/null 2> %t.nowalk
// RUN: FileCheck %s --check-prefix=NO_WALK < %t.nowalk
// RUN: test "$(sed -n 's/.* lns: \([0-9]*\) rollouts, .*, \([0-9]*\) plans, \([0-9]*\) walk trials kept.*/\1 \2 \3/p' %t.nowalk | awk '{ print ($1 == $2) && ($3 == 0) }')" = 1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 lns-repairs=random,greedy,regret search-moves=20 log-progress=true binding-start=first-fit binding-walk-moves=1" %s -o /dev/null 2> %t.capped
// RUN: test "$(sed -n 's/.* lns: \([0-9]*\) rollouts, .*, \([0-9]*\) plans, \([0-9]*\) walk trials kept.*/\1 \2 \3/p' %t.capped | awk '{ print ($1 > $2) && ($3 >= 1) }')" = 1

// With binding-start=first-fit, the search walks each new plan's binding from
// its first-fit start. The program is one matmul whose contracting axis, of
// extent 2, is its only logical axis, on a 2x2 mesh whose physical axis 0
// carries 1 B/ns and axis 1 100 B/ns. Two plans are legal: nothing sharded,
// which starts the search, and the axis on a mesh digit, which first-fit binds
// to the slow mesh digit 0. From nothing sharded, a move's child is the
// sharded plan with probability 1/2, so 20 moves meet it with probability
// 1 - 2^-20. The searches name every repair, since only the random repair,
// which uses no gain estimate, adds the sharded digit. The shell tests check the counters on the progress line and the
// logs:
//  - with the walk, the sharded plan's all-reduce is on the model's critical
//    path and faster on the fast digit, so its walk rolls out a trial there
//    and keeps it: rollouts exceed plans and a walk trial is kept;
//  - there is one candidate directory per plan: walk trials write none;
//  - with binding-walk=false, each plan is rolled out once, at its start
//    binding: rollouts equal plans and no walk trial is kept.
//  - with binding-walk-moves=1, a walk step rates one move, the sharded
//    plan's only one, so its walk still keeps a trial on the fast digit.
// WALK: distributed-search-strategies: lns: {{[0-9]+}} rollouts, 20 moves,
// NO_WALK: distributed-search-strategies: lns: {{[0-9]+}} rollouts, 20 moves,

// The sharded plan's candidate log is written for its record binding, the
// fast mesh digit 1 its walk kept, and counts the walk's trial among its
// rollouts; its axis bindings are on the fast physical axis, and its rollout
// time beats its start binding's.
// WALK_LOG: "physical_factors":["!axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>"]}],"binding":[1],{{.*}}"rollouts":{{[2-9]|[1-9][0-9]+}},

// Walk trials count toward the budget: with search-rollouts=3 and first-fit
// starts, the sharded plan's start rollout and its trial use up the search
// phase's share, so the search stops long before the 5000-move cap. Under
// the assignment the walk rolls out no trial here, and two plans never use up
// the share.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 lns-repairs=random,greedy,regret search-rollouts=3 log-progress=true binding-start=first-fit" %s -o /dev/null 2> %t.budget
// RUN: test "$(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves,.*/\1/p' %t.budget)" -lt 5000

// The re-read of a walked plan's record binding, from a first-fit start, hits
// the part cache and agrees with a fresh read.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 lns-repairs=random,greedy,regret search-moves=20 log-progress=true part-cache=check binding-start=first-fit" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WALK_CACHE_CHECK
// WALK_CACHE_CHECK: distributed-search-strategies: lns: {{[0-9]+}} rollouts,

// Under the default binding-start=assignment, the sharded plan's all-reduce is
// charged less on the fast mesh digit 1, so its start binding is already the
// walk's record: rollouts equal plans, no walk trial is kept, and its log is at
// binding [1] after one rollout. Main/info.json counts it as moved off
// first-fit, and every plan as solved, skipped or a fallback. The median reads
// meet the kernels first and dump each, as many as the first-fit search dumps.
// RUN: rm -rf %t.assigned && mkdir -p %t.assigned
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.assigned module-name=walkmod" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 lns-repairs=random,greedy,regret search-moves=20 log-progress=true dump-kernel-modules-to=%t.dump-assigned" %s -o /dev/null 2> %t.assign
// RUN: FileCheck %s --check-prefix=ASSIGNED < %t.assign
// RUN: test "$(sed -n 's/.* lns: \([0-9]*\) rollouts, .*, \([0-9]*\) plans, \([0-9]*\) walk trials kept.*/\1 \2 \3/p' %t.assign | awk '{ print ($1 == $2) && ($3 == 0) }')" = 1
// RUN: awk 1 %t.assigned/walkmod-*/Candidates/*/info.json | FileCheck %s --check-prefix=ASSIGNED_LOG
// RUN: test "$(sed -n 's/.*"assignment":{"fallbacks":\([0-9]*\),"moved":\([0-9]*\),"skipped":\([0-9]*\),"solved":\([0-9]*\)}.*"plans":\([0-9]*\),.*/\1 \2 \3 \4 \5/p' %t.assigned/walkmod-*/Main/info.json | awk '{ print ($2 >= 1) && ($1 + $3 + $4 == $5) }')" = 1
// RUN: test $(ls %t.dump-assigned | wc -l) -ge 1
// RUN: test $(ls %t.dump-assigned | wc -l) -eq $(ls %t.dump-first-fit | wc -l)
// ASSIGNED: distributed-search-strategies: lns: {{[0-9]+}} rollouts, 20 moves,
// ASSIGNED_LOG: "binding":[1],{{.*}}"rollouts":1,

// Part cache modes (the walk): part-cache=check finds every hit equal to a
// fresh read, with both kernel and edge hits. The on, positional and off modes
// give the same progress line and the same plan id and binding for each
// candidate. One candidate's parts.json is the same under on and off except for
// the cache flags.
// RUN: rm -rf %t.modes && mkdir -p %t.modes
// RUN: for mode in on positional off check; do enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.modes/$mode module-name=m" --distributed-search-strategies="early-stop-min-seconds=0 lns-repairs=random,greedy,regret search-moves=20 binding-start=first-fit log-progress=true part-cache=$mode" %s -o /dev/null 2> %t.modes/$mode.err || exit 1; done
// RUN: cat %t.modes/check/m-*/Main/info.json | FileCheck %s --check-prefix=MODES_CHECK
// RUN: for mode in on positional off; do sed -n 's/.* lns: /lns: /p' %t.modes/$mode.err > %t.modes/$mode.line; cat %t.modes/$mode/m-*/Candidates/*/info.json | sed -n 's/.*"binding":\(\[[^]]*\]\).*"plan_id":\("[^"]*"\).*"uid":\([0-9]*\).*/\3 \1 \2/p' | sort -n > %t.modes/$mode.candidates; done
// RUN: diff %t.modes/on.line %t.modes/off.line && diff %t.modes/positional.line %t.modes/off.line
// RUN: diff %t.modes/on.candidates %t.modes/off.candidates && diff %t.modes/positional.candidates %t.modes/off.candidates
// RUN: test -s %t.modes/on.candidates
// RUN: uid=$(ls %t.modes/on/m-*/Candidates | sort -n | tail -1) && diff <(sed 's/"cache":[a-z]*//g' %t.modes/on/m-*/Candidates/$uid/parts.json) <(sed 's/"cache":[a-z]*//g' %t.modes/off/m-*/Candidates/$uid/parts.json)
// MODES_CHECK: "part_cache":{"detail_reads":{{[0-9]+}},"edges":{"hits":{{[1-9][0-9]*}},"misses":{{[0-9]+}}},"hits":{{[0-9]+}},"kernels":{"hits":{{[1-9][0-9]*}},

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    return %0 : tensor<1x1xf32>
  }
}
