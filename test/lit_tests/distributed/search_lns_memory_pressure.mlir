// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 memory-check=true log-progress=true memory-capacity=1000 memory-entry=off" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OVER
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=40 search-moves=300 memory-check=true log-progress=true memory-capacity=400 memory-entry=off memory-screen=off early-stop-min-seconds=0 early-stop-min-stall=1 early-stop-factor=0 early-stop-restarts=0 early-stop-overflow-hold=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=HOLD
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=40 search-moves=300 memory-check=true log-progress=true memory-capacity=400 memory-entry=off memory-screen=off early-stop-min-seconds=0 early-stop-min-stall=1 early-stop-factor=0 early-stop-restarts=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=HOLD_OFF
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 memory-check=true log-progress=true memory-capacity=1" %s -o /dev/null 2> %t.backoff.log
// RUN: FileCheck %s --check-prefix=BACKOFF --input-file=%t.backoff.log
// RUN: sed -nE 's/.*pressure repairs ([0-9]+),.*moves over ([0-9]+),.*/\1 \2/p' %t.backoff.log | awk '{ ok = ($1 > 0 && $1 < $2) } END { exit !ok }'
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 memory-check=true log-progress=true memory-capacity=2048 memory-margin=0.9 pressure-band-share=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BAND
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 memory-check=true log-progress=true memory-capacity=1000 memory-entry=off memory-repair=off" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OFF
// RUN: rm -rf %t.below.logs && mkdir -p %t.below.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.below.logs module-name=below" --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=100000 search-moves=3000 search-seed=0 log-progress=true memory-capacity=4096" %s -o %t.below.mlir 2> %t.below.log
// RUN: awk 1 %t.below.logs/below-*/Candidates/*/info.json | sed -E 's/.*"binding":(\[[^]]*\]).*"parent_uid":([^,]*),"plan":(\[.*\]),"plan_id".*"rollout_time":([^,}]*).*"uid":([0-9]+).*/\5 \2 \3 \1 \4/' | sort > %t.below.candidates
// RUN: rm -rf %t.below-off.logs && mkdir -p %t.below-off.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.below-off.logs module-name=below" --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=100000 search-moves=3000 search-seed=0 log-progress=true memory-capacity=4096 memory-repair=off" %s -o %t.below-off.mlir 2> %t.below-off.log
// RUN: awk 1 %t.below-off.logs/below-*/Candidates/*/info.json | sed -E 's/.*"binding":(\[[^]]*\]).*"parent_uid":([^,]*),"plan":(\[.*\]),"plan_id".*"rollout_time":([^,}]*).*"uid":([0-9]+).*/\5 \2 \3 \1 \4/' | sort > %t.below-off.candidates
// RUN: sed 's/distributed.logging_root = "[^"]*"//' %t.below.mlir > %t.below.module
// RUN: sed 's/distributed.logging_root = "[^"]*"//' %t.below-off.mlir > %t.below-off.module
// RUN: diff %t.below.module %t.below-off.module
// RUN: diff %t.below.candidates %t.below-off.candidates
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.below.log > %t.below.moves
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.below-off.log > %t.below-off.moves
// RUN: diff %t.below.moves %t.below-off.moves
// RUN: FileCheck %s --check-prefix=BELOW --input-file=%t.below.log
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=100000 search-moves=3000 search-seed=0 log-progress=true memory-capacity=1000 memory-entry=off memory-margin=0.2 memory-screen=dominance early-stop=off" %s -o %t.over-dominance.mlir 2> %t.over-dominance.log
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=100000 search-moves=3000 search-seed=0 log-progress=true memory-capacity=1000 memory-entry=off memory-margin=0.2 memory-screen=off early-stop=off" %s -o %t.over-off.mlir 2> %t.over-off.log
// RUN: diff %t.over-dominance.mlir %t.over-off.mlir
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.over-dominance.log > %t.over-dominance.moves
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.over-off.log > %t.over-off.moves
// RUN: diff %t.over-dominance.moves %t.over-off.moves
// RUN: FileCheck %s --check-prefix=EXACT --input-file=%t.over-dominance.log
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=100000 search-moves=3000 search-seed=0 log-progress=true memory-capacity=1 memory-screen=dominance early-stop=off" %s -o %t.backoff-dominance.mlir 2> %t.backoff-dominance.log
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=100000 search-moves=3000 search-seed=0 log-progress=true memory-capacity=1 memory-screen=off early-stop=off" %s -o %t.backoff-off.mlir 2> %t.backoff-off.log
// RUN: diff %t.backoff-dominance.mlir %t.backoff-off.mlir
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.backoff-dominance.log > %t.backoff-dominance.moves
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.backoff-off.log > %t.backoff-off.moves
// RUN: diff %t.backoff-dominance.moves %t.backoff-off.moves
// RUN: FileCheck %s --check-prefix=EXACT --input-file=%t.backoff-dominance.log
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=100000 search-moves=3000 search-seed=0 log-progress=true memory-capacity=2048 memory-margin=0.9 pressure-band-share=1 memory-screen=dominance early-stop=off" %s -o %t.band-dominance.mlir 2> %t.band-dominance.log
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=100000 search-moves=3000 search-seed=0 log-progress=true memory-capacity=2048 memory-margin=0.9 pressure-band-share=1 memory-screen=off early-stop=off" %s -o %t.band-off.mlir 2> %t.band-off.log
// RUN: diff %t.band-dominance.mlir %t.band-off.mlir
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.band-dominance.log > %t.band-dominance.moves
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.band-off.log > %t.band-off.moves
// RUN: diff %t.band-dominance.moves %t.band-off.moves
// RUN: FileCheck %s --check-prefix=EXACT --input-file=%t.band-dominance.log
// RUN: rm -rf %t.walk.logs && mkdir -p %t.walk.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.walk.logs module-name=walk" --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 memory-capacity=1 memory-entry=off lns-destroys=blamed pressure-walk-destroys=true" %s -o /dev/null
// RUN: test "$(grep -oE '"(color-group|random)":\{"unavailable":[0-9]+,"used":[0-9]+' %t.walk.logs/walk-*/Main/info.json | sed 's/.*://' | awk '{ s += $1 } END { print s }')" -eq "$(sed -nE 's/.*"pressure_repairs":([1-9][0-9]*).*/\1/p' %t.walk.logs/walk-*/Main/info.json)"

// The pressure repair (memory-repair=pressure, the default) on
// print_lns_memory.mlir's chain, its negation and exponential made two-input
// ops so that they hold buffers (fused views hold none, FusionViews.h). Its
// plans hold 768 to 2048 bytes at their fullest point; nothing sharded holds
// 2048. Each check prefix is one case. No
// winner is pinned.

// pressure_over: without entry plans the search starts from nothing sharded,
// over a capacity of 1000 bytes, so its moves draw the pressure repair, whose
// relief brings children under the capacity (plans on this chain hold down to
// 768 bytes).
// OVER: lns memory: capacity 1000, {{.*}} pressure repairs {{[1-9][0-9]*}}, pressure relief steps {{[1-9][0-9]*}}, {{.*}} pressure fit {{[1-9][0-9]*}},

// pressure_backoff: no plan fits 1 byte, so pressure children overflow no
// less than their parents, and the back-off lowers the share of moves over
// the capacity that draw the repair: the awk RUN line checks that some moves
// over draw it and fewer than all.
// BACKOFF: warning: distributed-search-strategies: the plan search's answer overflows the device memory capacity by {{[1-9][0-9]*}} bytes
// BACKOFF: lns memory: capacity 1, {{.*}} pressure repairs {{[1-9][0-9]*}},

// pressure_walk_destroys: with pressure-walk-destroys=true every pressure
// repair destroys as the entry walk does, a whole group or a random sample,
// though lns-destroys enables only blamed: the color-group and random
// destroys used add up to the pressure repairs.

// pressure_overflow_hold: no plan fits 400 bytes (the least peak is 511, as
// search_lns_memory_entry.mlir's entry_unfit shows), and the search starts from
// nothing sharded, 2048 bytes, so its first pressure child lowers the
// episode's overflow. The early stop's stall rule is set to hold after any
// rollout without a significant best (a least stall of 1, no factor, no
// restarts, no floor), and every child is rolled out (memory-screen=off), so a rule
// holds within the patience moves after a fall, and the hold
// (early-stop-overflow-hold=true) overrides it while the best overflows.
// HOLD: lns memory: capacity 400, {{.*}} overflow falls {{[1-9][0-9]*}}, early stop held {{[1-9][0-9]*}}

// pressure_overflow_hold_off: the hold is off by default, so the stop is
// taken as the rules say, although the overflow falls as in
// pressure_overflow_hold.
// HOLD_OFF: lns memory: capacity 400, {{.*}} overflow falls {{[1-9][0-9]*}}, early stop held 0
// HOLD_OFF: lns early stop: on, stopped by

// pressure_band: every plan fits 2048 bytes, and every plan's peak is above
// the target of 204 bytes (memory-margin=0.9), so every move is in the band
// and, at pressure-band-share=1, draws the pressure repair.
// BAND: lns memory: capacity 2048, {{.*}} pressure repairs {{[1-9][0-9]*}}, {{.*}} moves over 0, moves in band {{[1-9][0-9]*}}

// pressure_off: memory-repair=off draws no pressure repair, even over the
// capacity.
// OFF: lns memory: capacity 1000, {{.*}} pressure repairs 0, pressure relief steps 0, pressure evictions 0, pressure fit 0, pressure improved 0, pressure parent again 0, moves over {{[1-9][0-9]*}},

// pressure_below: at 4096 bytes every plan, nothing sharded included, is
// under the target, so the repair is never drawn, and the search draws no
// random number the off search doesn't: the same module, the same plans
// evaluated in the same order from the same parents, and the same restarts,
// new bests and accepts as with memory-repair=off.
// BELOW: pressure repairs 0, pressure relief steps 0, pressure evictions 0, pressure fit 0, pressure improved 0, pressure parent again 0, moves over 0, moves in band 0, overflow falls 0, early stop held 0

// pressure_exact: searches over the capacity (at 1000 bytes without entry
// plans, whose random restarts often overflow, with memory-margin=0.2 so that
// the target binds), backed off and in the band, with memory-screen=dominance,
// make the moves those with memory-screen=off make, at a rollout budget
// neither reaches: the same module and the same restarts, new bests and
// accepts. The two spend rollouts at different rates, so this fails if the
// repair reads them. The early stop is off: it reads the rollouts, and would
// end the two searches at different moves.
// EXACT: pressure repairs {{[1-9][0-9]*}}

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %a: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %w: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
      -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %x = stablehlo.add %a, %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    %x2 = stablehlo.custom_call @enzymexla_reshard_point(%x) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %y = stablehlo.multiply %x2, %x2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    %z = stablehlo.add %y, %w {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}
