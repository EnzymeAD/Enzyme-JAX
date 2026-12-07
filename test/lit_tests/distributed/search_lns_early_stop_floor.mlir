// The early stop's floor (early-stop-min-seconds, or early-stop-min-rollouts
// in its place): the stall rule can't end the search before the floor is
// released, while idle moves, search-rollouts and search-moves still can.
// log-progress gives where the floor was released and what ended the search.
// The fixture is search_lns_early_stop.mlir's two independent matmuls, whose
// few plans the search meets long before its move cap. Which plans become
// best, and when, depends on the random walk, so the checks relate the floor,
// the stop and the end to each other, never to pinned counts. A floor in
// seconds is released where the machine's load puts it, so only its replay
// under early-stop-min-rollouts is checked.
// Chunking is off throughout, as in search_lns_early_stop.mlir.

// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e12, device_mem_bandwidth = 1.0e12}"' --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize %s -o %t.prepared.mlir

// No floor: it is released at the first move, so the stall stops the search
// as it does without one (search_lns_early_stop.mlir), and the end line
// repeats the stop's moves and rollouts.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-idle-moves=1000000 early-stop-min-seconds=0 log-progress=true" %t.prepared.mlir -o %t.none.mlir 2> %t.none.stderr
// RUN: FileCheck %s --check-prefix=NONE < %t.none.stderr
// NONE: lns early stop: on, stopped by stall after [[MOVES:[0-9]+]] moves, [[ROLLOUTS:[0-9]+]] rollouts,
// NONE-NEXT: lns floor: 0 s, released after 0 moves, {{[0-9]+}} rollouts{{$}}
// NONE-NEXT: lns end: early-stop after [[MOVES]] moves, [[ROLLOUTS]] rollouts, {{[0-9.]+}} s CPU{{$}}

// A floor of 0 rollouts is the same as none.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-idle-moves=1000000 early-stop-min-rollouts=0 log-progress=true" %t.prepared.mlir -o %t.zero.mlir 2> %t.zero.stderr
// RUN: diff %t.zero.mlir %t.none.mlir
// RUN: grep -v ' lns floor: \| lns end: ' %t.none.stderr > %t.none.trimmed
// RUN: grep -v ' lns floor: \| lns end: ' %t.zero.stderr > %t.zero.trimmed
// RUN: diff %t.zero.trimmed %t.none.trimmed

// A floor of one rollout past that stop holds the stall: the search doesn't
// stop before the floor's rollouts. Either the floor is released at or past
// them and any stall stop comes at or after the release, or it never is and
// the move cap or the budget ends the search.
// RUN: sed -n 's/.* lns early stop: on, stopped by stall after [0-9]* moves, \([0-9]*\) rollouts,.*/\1/p' %t.none.stderr | awk '{ print $1 + 1 }' > %t.floor
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-idle-moves=1000000 early-stop-min-rollouts=$(cat %t.floor) log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.held.stderr
// RUN: FileCheck %s --check-prefix=HELD < %t.held.stderr
// HELD: lns early stop: on, {{not reached|stopped by stall after [0-9]+ moves, [0-9]+ rollouts, .*}}{{$}}
// HELD-NEXT: lns floor: {{[0-9]+}} rollouts, {{not released|released after [0-9]+ moves, [0-9]+ rollouts}}{{$}}
// HELD-NEXT: lns end: {{early-stop|moves|rollouts}} after {{[0-9]+}} moves, {{[0-9]+}} rollouts, {{[0-9.]+}} s CPU{{$}}
// RUN: test $(sed -n 's/.* lns floor: [0-9]* rollouts, released after [0-9]* moves, \([0-9]*\) rollouts$/\1/p' %t.held.stderr | grep . || echo 1000000) -ge $(cat %t.floor)
// RUN: test $(sed -n 's/.* lns early stop: on, stopped by stall after [0-9]* moves, \([0-9]*\) rollouts,.*/\1/p' %t.held.stderr | grep . || echo 1000000) -ge $(cat %t.floor)

// A floor in seconds, replayed: the rollouts at its release, given as
// early-stop-min-rollouts, or the budget when it was never released, give the
// same search and answer.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-idle-moves=1000000 early-stop-min-seconds=0.05 log-progress=true" %t.prepared.mlir -o %t.seconds.mlir 2> %t.seconds.stderr
// RUN: FileCheck %s --check-prefix=SECONDS < %t.seconds.stderr
// SECONDS: lns floor: 0.05 s, {{not released|released after [0-9]+ moves, [0-9]+ rollouts}}{{$}}
// RUN: sed -n 's/.* lns floor: .*, released after [0-9]* moves, \([0-9]*\) rollouts$/\1/p' %t.seconds.stderr > %t.release
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-idle-moves=1000000 early-stop-min-rollouts=$(cat %t.release | grep . || echo 400) log-progress=true" %t.prepared.mlir -o %t.replay.mlir 2> %t.replay.stderr
// RUN: diff %t.replay.mlir %t.seconds.mlir
// RUN: grep -v ' lns floor: \| lns end: ' %t.seconds.stderr > %t.seconds.trimmed
// RUN: grep -v ' lns floor: \| lns end: ' %t.replay.stderr > %t.replay.trimmed
// RUN: diff %t.replay.trimmed %t.seconds.trimmed
// RUN: test "$(sed -n 's/.* lns floor: .*\(released after .*\)$/\1/p' %t.replay.stderr)" = "$(sed -n 's/.* lns floor: .*\(released after .*\)$/\1/p' %t.seconds.stderr)"
// RUN: test "$(sed -n 's/.* lns end: \(.*\), [0-9.]* s CPU$/\1/p' %t.replay.stderr)" = "$(sed -n 's/.* lns end: \(.*\), [0-9.]* s CPU$/\1/p' %t.seconds.stderr)"

// Idle moves, the backstop for an exhausted plan space, aren't held by the
// floor: with a floor the search never reaches, it still stops by idle moves.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-min-rollouts=1000000 log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.idle.stderr
// RUN: FileCheck %s --check-prefix=IDLE < %t.idle.stderr
// IDLE: lns early stop: on, stopped by idle-moves after [[MOVES:[0-9]+]] moves, [[ROLLOUTS:[0-9]+]] rollouts,
// IDLE-NEXT: lns floor: 1000000 rollouts, not released{{$}}
// IDLE-NEXT: lns end: early-stop after [[MOVES]] moves, [[ROLLOUTS]] rollouts, {{[0-9.]+}} s CPU{{$}}

// Nor are the move cap and the budget: with idle moves held back as well, one
// of them ends the search.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-idle-moves=1000000 early-stop-min-rollouts=1000000 log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.cap.stderr
// RUN: FileCheck %s --check-prefix=CAP < %t.cap.stderr
// CAP: lns early stop: on, not reached{{$}}
// CAP-NEXT: lns floor: 1000000 rollouts, not released{{$}}
// CAP-NEXT: lns end: {{moves|rollouts}} after {{[0-9]+}} moves, {{[0-9]+}} rollouts, {{[0-9.]+}} s CPU{{$}}

// The default floor is 30 s. Under early-stop=off the floor has no line.
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.default.stderr
// RUN: FileCheck %s --check-prefix=DEFAULT < %t.default.stderr
// DEFAULT: lns floor: 30 s, {{not released|released after [0-9]+ moves, [0-9]+ rollouts}}{{$}}
// RUN: enzymexlamlir-opt --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop=off log-progress=true" %t.prepared.mlir -o /dev/null 2> %t.off.stderr
// RUN: FileCheck %s --check-prefix=OFF < %t.off.stderr
// OFF-NOT: lns floor:
// OFF: lns end: {{moves|rollouts}} after

// Main/info.json gives the floor, its release with the effort then, and the
// end with its reason and effort, whose counts are the search's.
// RUN: enzymexlamlir-opt --set-distributed-logging="root=%t.dir module-name=floormod" --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop-min-stall=-1 early-stop-idle-moves=1000000 early-stop-min-rollouts=0" %t.prepared.mlir -o /dev/null
// RUN: cat %t.dir/floormod-*/Main/info.json | FileCheck %s --check-prefix=JSON
// JSON: "early_stop":{"epsilon":{{[-+.e0-9]+}},"factor":1,"floor_release":{"cpu_seconds":{{[-+.e0-9]+}},"elapsed_seconds":{{[-+.e0-9]+}},"moves":0,"plans":{{[0-9]+}},"restarts":0,"rollouts":{{[0-9]+}}},"idle_moves":1000000,"min_rollouts":0,"min_seconds":30,"min_stall":4,"mode":"on","overflow_hold":false,"restarts":2,"stop":{{[{].*}}"rule":"stall"}},"end":{"cpu_seconds":{{[-+.e0-9]+}},"elapsed_seconds":{{[-+.e0-9]+}},"moves":[[MOVES:[0-9]+]],"plans":[[PLANS:[0-9]+]],"reason":"early-stop","restarts":{{[0-9]+}},"rollouts":[[ROLLOUTS:[0-9]+]]}
// JSON-SAME: "moves":[[MOVES]],"new_bests"
// JSON-SAME: "plans":[[PLANS]],
// JSON-SAME: "rollouts":[[ROLLOUTS]],
// RUN: enzymexlamlir-opt --set-distributed-logging="root=%t.dir module-name=offmod" --distributed-search-strategies="chunks=off search-rollouts=400 search-moves=1000 patience=2 early-stop=off" %t.prepared.mlir -o /dev/null
// RUN: cat %t.dir/offmod-*/Main/info.json | FileCheck %s --check-prefix=OFF_JSON
// OFF_JSON: "floor_release":null,
// OFF_JSON-SAME: "min_rollouts":null,"min_seconds":30,
// OFF_JSON-SAME: "end":{{[{].*}}"reason":"{{moves|rollouts}}"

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
