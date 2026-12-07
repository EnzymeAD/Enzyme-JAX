// The search's early stop (early-stop) and its two rules:
// - the stall: once the rollouts since the last significant best reach
//   max(min stall, factor x the rollouts spent at it) and enough restarts have
//   begun since;
// - idle moves: once the moves since the last rollout reach
//   early-stop-idle-moves and enough restarts have begun since that rollout.
// early-stop=on ends the search at the first rule to hold, check records where
// it would have ended and runs on, and off runs the whole budget. The fixture
// is two independent matmuls with few plans, which the search meets long
// before its move cap (1000 here), so it spends most moves on plans met
// before and both rules hold well before the budget. The runs whose min stall
// matters give early-stop-min-stall=-1, a min stall of 2 x patience, so that
// the stall can hold within the fixture's few plans. Which plans become best,
// and when, depends on the random walk, so the checks relate the stop to the
// trace and to the other modes, never to pinned counts.
// Chunking is off throughout, since judging chunk finalists once the search
// ends can add a best of its own after any stop. Every run under on or check
// gives early-stop-min-seconds=0, no floor on the stall, so that the rules act
// alone and the runs don't depend on load; search_lns_early_stop_floor.mlir
// tests the floor.

// The search pass alone runs on the fixture as the pipeline leaves it.
// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e12, device_mem_bandwidth = 1.0e12}"' --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize %s -o %t.prepared.mlir

// off logs no stop and runs until the budget or the move cap ends it.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop=off log-progress=true" %t.prepared.mlir -o %t.off.mlir 2> %t.off.stderr
// RUN: grep -v ' lns end: ' %t.off.stderr > %t.off.trimmed
// RUN: FileCheck %s --check-prefix=OFF < %t.off.stderr
// OFF-NOT: lns early stop
// RUN: test $(sed -n 's/.* lns: \([0-9]*\) rollouts, \([0-9]*\) moves,.*/\1 \2/p' %t.off.stderr | awk '$1 >= 400 || $2 >= 1000 { print "ended" }') = ended

// on, the default, with both rules: the search stops at one of them, before
// off ends.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.default.stderr
// RUN: FileCheck %s --check-prefix=DEFAULT < %t.default.stderr
// DEFAULT: lns early stop: on, stopped by {{stall|idle-moves}} after
// RUN: test $(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves,.*/\1/p' %t.default.stderr) -lt $(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves,.*/\1/p' %t.off.stderr)

// The stall alone, idle moves held back: the search stops before off ends,
// where the rule held, and the answer is the best found by then.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-idle-moves=1000000 log-progress=true" %t.prepared.mlir -o %t.on.mlir 2> %t.on.stderr
// RUN: FileCheck %s --check-prefix=ON < %t.on.stderr
// ON: lns early stop: on, stopped by stall after {{[0-9]+}} moves, {{[0-9]+}} rollouts, {{[0-9]+}} restarts, best uid {{[0-9]+}}{{$}}
// RUN: test $(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves,.*/\1/p' %t.on.stderr) -lt $(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves,.*/\1/p' %t.off.stderr)
// RUN: test "$(sed -n 's/.* lns: \([0-9]*\) rollouts, \([0-9]*\) moves,.*/\2 \1/p' %t.on.stderr)" = "$(sed -n 's/.* lns early stop: on, stopped by stall after \([0-9]*\) moves, \([0-9]*\) rollouts,.*/\1 \2/p' %t.on.stderr)"
// RUN: test "$(sed -n 's/.* lns early stop: .*, best uid \([0-9]*\)$/\1/p' %t.on.stderr)" = "$(sed -n 's/.* lns best [0-9]*: [a-z]*, uid \([0-9]*\),.*/\1/p' %t.on.stderr | tail -n 1)"

// At the stop, the rollouts since the last significant best reach both the
// min stall (2 x patience here) and the rollouts spent at that best,
// and at least two restarts (the default) have begun since it.
// RUN: grep ' lns best .*, significant, ' %t.on.stderr | tail -n 1 | sed 's/.* after [0-9]* moves, \([0-9]*\) rollouts, [0-9]* plans, \([0-9]*\) restarts$/\1 \2/' > %t.on.significant
// RUN: sed -n 's/.* lns early stop: on, stopped by stall after [0-9]* moves, \([0-9]*\) rollouts, \([0-9]*\) restarts,.*/\1 \2/p' %t.on.stderr > %t.on.stop
// RUN: test "$(paste -d ' ' %t.on.significant %t.on.stop | awk '{ stall = $3 - $1 } stall >= 4 && stall >= $1 && $4 - $2 >= 2 { print "held" }')" = held

// check runs the whole budget, choosing what off chooses, and logs the stop
// on would have made, then what the rest of the budget found.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop=check early-stop-idle-moves=1000000 log-progress=true" %t.prepared.mlir -o %t.check.mlir 2> %t.check.stderr
// RUN: FileCheck %s --check-prefix=CHECK_MODE < %t.check.stderr
// CHECK_MODE: lns early stop: check, would stop by stall after {{[0-9]+}} moves, {{[0-9]+}} rollouts, {{[0-9]+}} restarts, best uid {{[0-9]+}}; then {{[0-9]+}} bests, gain {{[-+.e0-9]+}}{{$}}
// RUN: diff %t.check.mlir %t.off.mlir
// RUN: grep -v ' lns early stop: \| lns floor: \| lns end: ' %t.check.stderr > %t.check.trimmed
// RUN: diff %t.check.trimmed %t.off.trimmed
// RUN: test "$(sed -n 's/.* lns early stop: check, would stop \(by stall after .*, best uid [0-9]*\);.*/\1/p' %t.check.stderr)" = "$(sed -n 's/.* lns early stop: on, stopped \(by stall after .*\)$/\1/p' %t.on.stderr)"

// Each part of the stall can hold the stop back: the restarts, the min stall
// and the factor. The restarts hold idle moves back as well. A search no rule
// stops is the same as under off.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-restarts=1000000 log-progress=true" %t.prepared.mlir -o %t.restarts.mlir 2> %t.restarts.stderr
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=1000000 early-stop-idle-moves=1000000 log-progress=true" %t.prepared.mlir -o %t.stall.mlir 2> %t.stall.stderr
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-factor=1000000 early-stop-idle-moves=1000000 log-progress=true" %t.prepared.mlir -o %t.factor.mlir 2> %t.factor.stderr
// RUN: FileCheck %s --check-prefix=NOT_REACHED < %t.restarts.stderr
// RUN: FileCheck %s --check-prefix=NOT_REACHED < %t.stall.stderr
// RUN: FileCheck %s --check-prefix=NOT_REACHED < %t.factor.stderr
// NOT_REACHED: lns early stop: on, not reached{{$}}
// RUN: diff %t.restarts.mlir %t.off.mlir
// RUN: grep -v ' lns early stop: \| lns floor: \| lns end: ' %t.stall.stderr > %t.stall.trimmed
// RUN: diff %t.stall.trimmed %t.off.trimmed

// Idle moves alone, the stall held back by its min stall: the search stops by
// idle moves, before off ends, where the summary ends.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=1000000 log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.idle.stderr
// RUN: FileCheck %s --check-prefix=IDLE < %t.idle.stderr
// IDLE: lns early stop: on, stopped by idle-moves after {{[0-9]+}} moves, {{[0-9]+}} rollouts, {{[0-9]+}} restarts, best uid {{[0-9]+}}{{$}}
// RUN: test $(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves,.*/\1/p' %t.idle.stderr) -lt $(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves,.*/\1/p' %t.off.stderr)
// RUN: test "$(sed -n 's/.* lns: \([0-9]*\) rollouts, \([0-9]*\) moves,.*/\2 \1/p' %t.idle.stderr)" = "$(sed -n 's/.* lns early stop: on, stopped by idle-moves after \([0-9]*\) moves, \([0-9]*\) rollouts,.*/\1 \2/p' %t.idle.stderr)"

// At the stop, the moves since the last rollout reach idle_moves (2 x patience
// by default), and at least two restarts have begun since that rollout. A
// move adds one to the moves since and at most one to the restarts since, so
// at the first point both hold, one of them is exactly at its threshold.
// RUN: enzymexlamlir-opt --set-distributed-logging="root=%t.dir module-name=idlemod" --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=1000000" %t.prepared.mlir -o /dev/null
// RUN: cat %t.dir/idlemod-*/Main/info.json | FileCheck %s --check-prefix=IDLE_JSON
// IDLE_JSON: "early_stop":{"epsilon":{{[-+.e0-9]+}},"factor":1,"floor_release":{{[{][^}]*}}},"idle_moves":4,"min_rollouts":null,"min_seconds":0,"min_stall":1000000,"mode":"on","overflow_hold":false,"restarts":2,"stop":{{[{].*}}"rule":"idle-moves"}
// RUN: test "$(sed -n 's/.*"last_rollout":{"moves":\([0-9]*\),"restarts":\([0-9]*\)},"moves":\([0-9]*\),"restarts":\([0-9]*\),.*/\1 \2 \3 \4/p' %t.dir/idlemod-*/Main/info.json | awk '$3 - $1 >= 4 && $4 - $2 >= 2 && ($3 - $1 == 4 || $4 - $2 == 2) { print "held" }')" = held

// With either term at zero, the stop falls exactly where the other reaches its
// threshold: no restarts needed, the moves since equal idle_moves; no moves
// needed, the restarts since equal two.
// RUN: enzymexlamlir-opt --set-distributed-logging="root=%t.dir module-name=idlemovesmod" --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=1000000 early-stop-restarts=0" %t.prepared.mlir -o /dev/null
// RUN: test "$(sed -n 's/.*"last_rollout":{"moves":\([0-9]*\),"restarts":[0-9]*},"moves":\([0-9]*\),.*"rule":"idle-moves".*/\1 \2/p' %t.dir/idlemovesmod-*/Main/info.json | awk '$2 - $1 == 4 { print "exact" }')" = exact
// RUN: enzymexlamlir-opt --set-distributed-logging="root=%t.dir module-name=idlerestartsmod" --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=1000000 early-stop-idle-moves=0" %t.prepared.mlir -o /dev/null
// RUN: test "$(sed -n 's/.*"last_rollout":{"moves":[0-9]*,"restarts":\([0-9]*\)},"moves":[0-9]*,"restarts":\([0-9]*\),.*"rule":"idle-moves".*/\1 \2/p' %t.dir/idlerestartsmod-*/Main/info.json | awk '$2 - $1 == 2 { print "exact" }')" = exact

// Each part of idle moves can hold the stop back: the idle moves themselves,
// and the restarts with idle moves at zero. The search then ends as under off.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=1000000 early-stop-idle-moves=1000000 early-stop=check log-progress=true" %t.prepared.mlir -o %t.idle.check.mlir 2> %t.idle.check.stderr
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=1000000 early-stop-idle-moves=0 early-stop-restarts=1000000 log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.idle.restarts.stderr
// RUN: FileCheck %s --check-prefix=IDLE_NOT_REACHED < %t.idle.check.stderr
// RUN: FileCheck %s --check-prefix=NOT_REACHED < %t.idle.restarts.stderr
// IDLE_NOT_REACHED: lns early stop: check, not reached{{$}}
// RUN: diff %t.idle.check.mlir %t.off.mlir
// RUN: grep -v ' lns early stop: \| lns floor: \| lns end: ' %t.idle.check.stderr > %t.idle.check.trimmed
// RUN: diff %t.idle.check.trimmed %t.off.trimmed

// check of idle moves chooses what off chooses, and would stop where on stops.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=1000000 early-stop=check log-progress=true" %t.prepared.mlir -o %t.idle.check2.mlir 2> %t.idle.check2.stderr
// RUN: diff %t.idle.check2.mlir %t.off.mlir
// RUN: grep -v ' lns early stop: \| lns floor: \| lns end: ' %t.idle.check2.stderr > %t.idle.check2.trimmed
// RUN: diff %t.idle.check2.trimmed %t.off.trimmed
// RUN: test "$(sed -n 's/.* lns early stop: check, would stop \(by idle-moves after .*, best uid [0-9]*\);.*/\1/p' %t.idle.check2.stderr)" = "$(sed -n 's/.* lns early stop: on, stopped \(by idle-moves after .*\)$/\1/p' %t.idle.stderr)"

// With every part of the stall at zero, it holds before the first move: on
// answers the start plan, and under check every later best comes after the
// stop, with the relative fall from the start plan's time.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-epsilon=0 early-stop-restarts=0 early-stop-min-stall=0 early-stop-factor=0 log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.zero.stderr
// RUN: FileCheck %s --check-prefix=ZERO < %t.zero.stderr
// ZERO: lns best 1: start, uid [[START:[0-9]+]], time
// ZERO-NOT: lns best 2:
// ZERO: lns early stop: on, stopped by stall after 0 moves, {{[0-9]+}} rollouts, 0 restarts, best uid [[START]]{{$}}
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop=check early-stop-epsilon=0 early-stop-restarts=0 early-stop-min-stall=0 early-stop-factor=0 log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.zero.check.stderr
// RUN: test "$(sed -n 's/.* lns early stop: check, .*; then \([0-9]*\) bests, .*/\1/p' %t.zero.check.stderr)" -eq $(($(grep -c ' lns best ' %t.zero.check.stderr) - 1))
// RUN: sed -n 's/.* lns best [0-9]*: [a-z]*, uid [0-9]*, time \([^ ]*\) ns,.*/\1/p' %t.zero.check.stderr | sed -n '1p;$p' | paste -sd ' ' > %t.zero.times
// RUN: sed -n 's/.* lns early stop: check, .*, gain \([^ ]*\)$/\1/p' %t.zero.check.stderr > %t.zero.gain
// RUN: test "$(paste -d ' ' %t.zero.times %t.zero.gain | awk '{ d = ($1 - $2) / $1 - $3 } $3 > 0 && d < 1e-5 && d > -1e-5 { print "matches" }')" = matches

// Significance: with epsilon 0 every best of the search is significant; with
// epsilon near 1 only the start plan is, since no feasible plan's time falls
// that far and, without a capacity, no best changes overflow.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=40 patience=0 search-seed=1 early-stop=off early-stop-epsilon=0 log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.all.stderr
// RUN: test $(grep -c ' lns best ' %t.all.stderr) -gt 1
// RUN: test $(grep -c ' lns best .*, significant, ' %t.all.stderr) -eq $(grep -c ' lns best ' %t.all.stderr)
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=40 patience=0 search-seed=1 early-stop=off early-stop-epsilon=0.999999 log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.none.stderr
// RUN: test $(grep -c ' lns best ' %t.none.stderr) -gt 1
// RUN: test "$(grep ' lns best .*, significant, ' %t.none.stderr | sed 's/.* lns best \([0-9]*\): \([a-z]*\),.*/\1 \2/')" = "1 start"

// Main/info.json gives the rules' parameters and the stop, and the last
// episode ends at the early stop.
// RUN: enzymexlamlir-opt --set-distributed-logging="root=%t.dir module-name=stopmod" --distributed-search-strategies="chunks=off early-stop-min-seconds=0 search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-idle-moves=1000000" %t.prepared.mlir -o /dev/null
// RUN: cat %t.dir/stopmod-*/Main/info.json | FileCheck %s --check-prefix=JSON
// JSON: "early_stop":{"epsilon":{{0\.005[0-9]*}},"factor":1,"floor_release":{{[{][^}]*}}},"idle_moves":1000000,"min_rollouts":null,"min_seconds":0,"min_stall":4,"mode":"on","overflow_hold":false,"restarts":2,"stop":{"best_time":{{[-+.e0-9]+}},"best_uid":{{[0-9]+}},"bests_after":0,"cpu_seconds":{{[-+.e0-9]+}},"elapsed_seconds":{{[-+.e0-9]+}},"gain_after":0,"last_rollout":{"moves":{{[0-9]+}},"restarts":{{[0-9]+}}},"moves":{{[0-9]+}},"restarts":{{[0-9]+}},"rollouts":{{[0-9]+}},"rule":"stall"}}
// JSON-SAME: "ended_by":"early-stop"
// RUN: test $(grep -o '"ended_by":"budget"' %t.dir/stopmod-*/Main/info.json | wc -l) -eq 0
// RUN: enzymexlamlir-opt --set-distributed-logging="root=%t.dir module-name=offmod" --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop=off early-stop-min-stall=7 early-stop-idle-moves=9" %t.prepared.mlir -o /dev/null
// RUN: cat %t.dir/offmod-*/Main/info.json | FileCheck %s --check-prefix=OFF_JSON
// OFF_JSON: "early_stop":{"epsilon":{{0\.005[0-9]*}},"factor":1,"floor_release":null,"idle_moves":9,"min_rollouts":null,"min_seconds":30,"min_stall":7,"mode":"off","overflow_hold":false,"restarts":2,"stop":null}
// OFF_JSON-SAME: "ended_by":"budget"

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<256x512xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
      %arg1: tensor<512x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %arg2: tensor<256x512xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %arg3: tensor<512x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>})
      -> (tensor<256x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<256x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<256x512xf32>, tensor<512x256xf32>) -> tensor<256x256xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<256x512xf32>, tensor<512x256xf32>) -> tensor<256x256xf32>
    return %0, %1 : tensor<256x256xf32>, tensor<256x256xf32>
  }
}
