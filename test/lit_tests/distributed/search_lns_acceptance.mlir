// A move's child replaces the current plan when it is not worse: a tie is
// accepted, and an infeasible child never replaces a feasible current plan.
// Each case is an additive scan as a derivation unit on a 2-device mesh,
// priced from its fixed plan, which refuses some shardings of the scanned axis
// (search_lns_sparse_refused.mlir): those plans are infeasible. With patience
// above the move count there are no restarts, so the current plan only ever
// changes by acceptance, and the search starts from nothing sharded. The
// search names every repair: from the cheapest plan the gain-estimating
// repairs add nothing, so only the random repair reaches the other plans.
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="lns-repairs=random,greedy,regret unit-plans=fixed search-moves=100 patience=1000 log-progress=true" %s -o /dev/null 2> %t.accept
// RUN: FileCheck %s --check-prefix=ACCEPT < %t.accept
// RUN: grep ' lns: ' %t.accept | sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves, .*, \([0-9]*\) new bests, \([0-9]*\) accepted, \([0-9]*\) infeasible,.*/\1 \2 \3 \4/p' > %t.counts
// RUN: test "$(sed -n 1p %t.counts | awk '{ print ($3 > $2) && ($3 < $1) && ($4 > 0) }')" = 1
// RUN: test "$(sed -n 2p %t.counts | awk '{ print ($3 < $1) && ($4 == 1) }')" = 1

// A scan of 4 rows has three plans: nothing sharded, which is the cheapest,
// and either digit of the scanned axis on the mesh digit, one infeasible and
// the other costlier. Each child is one of the three, so 100 moves meet all
// three with probability above 1 - 3 (2/3)^100:
// - a tie has been accepted, so accepted exceeds the new bests (of which
//   there are none, the start plan being the cheapest);
// - the infeasible plan has been met, and children have been turned down, so
//   accepted is below the moves.
// ACCEPT: distributed-search-strategies: lns: 3 rollouts, 100 moves, 98 met-plan hits, 0 restarts,
func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i])->([i]) {i=4}> params {monoid = "add"} : (tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// A scan of 6 rows has two plans: nothing sharded, and its digit of 2 on the
// mesh digit, which is infeasible (its digit of 3 doesn't fit the mesh).
// Every child is the start plan again, a tie, or the infeasible plan, so the
// infeasible plan is the only child that can be turned down, and once
// accepted it would never be left (every child of it is accepted). 100 moves
// meet it with probability above 1 - 2^-100, so accepted below the moves
// shows that an infeasible child was turned down.
// ACCEPT: distributed-search-strategies: lns: 2 rollouts, 100 moves, 99 met-plan hits, 0 restarts,
func.func @main(%a: tensor<6xf32>) -> tensor<6xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i])->([i]) {i=6}> params {monoid = "add"} : (tensor<6xf32>) -> tensor<6xf32>
  return %0 : tensor<6xf32>
}
