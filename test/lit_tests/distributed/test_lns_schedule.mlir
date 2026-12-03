// RUN: enzymexlamlir-opt %s --split-input-file --mlir-print-op-on-diagnostic=false --distributed-test-lns-schedule=schedule=true 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --mlir-print-op-on-diagnostic=false --distributed-test-lns-schedule="schedule=true window=2" 2>&1 >/dev/null | FileCheck %s --check-prefix=WINDOW
// RUN: enzymexlamlir-opt %s --split-input-file --mlir-print-op-on-diagnostic=false --distributed-test-lns-schedule="schedule=true feedback-passes=0" 2>&1 >/dev/null | FileCheck %s --check-prefix=DEADLINE
// RUN: enzymexlamlir-opt %s --split-input-file --mlir-print-op-on-diagnostic=false --distributed-test-lns-schedule="schedule=true feedback-passes=1" 2>&1 >/dev/null | FileCheck %s --check-prefix=CAP

// Synthetic event lists timed by the critical-path model and the rollout, and
// scheduled (LnsSchedule.h). Unless a case says otherwise: links of 1 B/ns,
// memory unbounded and events drawing none of it, so the model and the
// rollout time alike.

// An issue point finishing after the supplier releases the event: q ends at 30000, p at 10000.
// CHECK-LABEL: events @issue_point_releases_at_later_of_two
// CHECK: model 46000 rollout 46000{{$}}
// CHECK: model critical [p q e r] rollout critical [p q e r]{{$}}
// CHECK: e: model 30000 41000 rollout 30000 41000{{$}}
// CHECK: r: model 41000 46000 rollout 41000 46000{{$}}
module @issue_point_releases_at_later_of_two attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000; op q seconds 20000; event e uses x:10000 latency 1000 after p issue q; op r seconds 5000 after e"} {
}

// -----

// An issue point finishing before the supplier changes nothing (p releases e at 30000).
// CHECK-LABEL: events @issue_point_before_supplier_changes_nothing
// CHECK: model 46000 rollout 46000{{$}}
// CHECK: model critical [q p e r] rollout critical [q p e r]{{$}}
// CHECK: e: model 30000 41000 rollout 30000 41000{{$}}
module @issue_point_before_supplier_changes_nothing attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op q seconds 10000; op p seconds 20000; event e uses x:10000 latency 1000 after p issue q; op r seconds 5000 after e"} {
}

// -----

// A program input's event with an issue point is released when the issue point finishes at 10000.
// CHECK-LABEL: events @issue_point_on_program_input
// CHECK: e: model 10000 21000 rollout 10000 21000{{$}}
module @issue_point_on_program_input attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op q seconds 10000; event e uses x:10000 latency 1000 issue q; op r seconds 5000 after e"} {
}

// -----

// R1: a ready kernel runs in a blocked kernel's wait.
// CHECK-LABEL: events @fills_a_stall
// CHECK: model 91000 rollout 91000{{$}}
// CHECK: pass 0 model 71000 held 0 allowances [] bites []{{$}}
// CHECK-NOT: pass 1
// CHECK: chosen pass 0 order [p f r]{{$}}
// CHECK: moves 2 largest 1 pairs broken 0 of 0{{$}}
// CHECK: scheduled model 71000 rollout 71000{{$}}
module @fills_a_stall attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:50000 latency 1000 after p; op r seconds 10000 after e; op f seconds 20000"} {
}

// -----

// R2: a filler that would hold more than list order's peak (350 against 200) is passed over.
// CHECK-LABEL: events @budget_blocks_a_filler
// CHECK: chosen pass 0 order [p r f]{{$}}
// CHECK: held peak list 200 scheduled 200{{$}}
module @budget_blocks_a_filler attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000 out 100; event e uses x:50000 latency 1000 after p out 50; op r seconds 10000 after e; op f seconds 20000 out 200"} {
}

// -----

// R2: a capacity above list order's peak is the budget, so the same filler runs.
// CHECK-LABEL: events @capacity_allows_a_filler
// CHECK: chosen pass 0 order [p f r]{{$}}
// CHECK: held peak list 200 scheduled 350{{$}}
module @capacity_allows_a_filler attributes {distributed.test_events = "launch 1000; memory 1e15 capacity 400; link x 1 in-flight 2; op p seconds 10000 out 100; event e uses x:50000 latency 1000 after p out 50; op r seconds 10000 after e; op f seconds 20000 out 200"} {
}

// -----

// R2: above half the budget, the filler freeing a's 300 bytes goes before an earlier one freeing none.
// CHECK-LABEL: events @pressure_ranks_by_bytes
// CHECK: chosen pass 0 order [a p f2 f1 r]{{$}}
module @pressure_ranks_by_bytes attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op a seconds 1000 out 300; op p seconds 10000; event e uses x:50000 latency 1000 after p; op r seconds 10000 after e; op f1 seconds 5000; op f2 seconds 5000 after a"} {
}

// -----

// R1 keeps list order where nothing waits.
// CHECK-LABEL: events @no_move_when_nothing_stalls
// CHECK: order [p f r]{{$}}
// CHECK: moves 0 largest 0 pairs broken 0 of 0{{$}}
module @no_move_when_nothing_stalls attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:1000 latency 1000 after p; op f seconds 20000; op r seconds 10000 after e"} {
}

// -----

// R1 fills a wait with a consumer of the kernel just run (c reads p) before an earlier filler.
// CHECK-LABEL: events @consumer_first
// CHECK: order [p c f r]{{$}}
module @consumer_first attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:50000 latency 1000 after p; op r seconds 10000 after e; op f seconds 5000; op c seconds 5000 after p"} {
}

// -----

// R1 takes a filler only from within the window: f is 3 positions past r.
// CHECK-LABEL: events @window_bounds_the_move
// CHECK: order [p f r a b]{{$}}
// WINDOW-LABEL: events @window_bounds_the_move
// WINDOW: order [p r a b f]{{$}}
module @window_bounds_the_move attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:50000 latency 1000 after p; op r seconds 10000 after e; op a seconds 1000 after r; op b seconds 1000 after r; op f seconds 20000"} {
}

// -----

// R3 holds a long chain with slack (g) for a short urgent one (u) on its link, and the hold doesn't bite.
// CHECK-LABEL: events @holds_for_a_gap
// CHECK: model 166000 rollout 166000{{$}}
// CHECK: pass 0 model 127000 held 1 allowances [] bites []{{$}}
// CHECK-NOT: pass 1
// CHECK: remark: hold g after q: 1000{{$}}
// CHECK: scheduled model 127000 rollout 127000{{$}}
module @holds_for_a_gap attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event g uses x:40000 latency 0 after p; op q seconds 1000; event u uses x:5000 latency 0 after q; op r seconds 10000 after u; op s seconds 100000 after r; op t seconds 1000 after g"} {
}

// -----

// R3 holds no chain with less slack than `holdMargin` of its own time (g has 19000 against 40000).
// CHECK-LABEL: events @no_hold_without_slack
// CHECK: pass 0 model {{.*}} held 0 allowances [] bites []{{$}}
// CHECK-NOT: remark: hold
module @no_hold_without_slack attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event g uses x:40000 latency 0 after p; op q seconds 1000; event u uses x:5000 latency 0 after q; op r seconds 10000 after u; op s seconds 48000 after r; op t seconds 1000 after g"} {
}

// -----

// A held chain issued at its deadline bites another chain's reader; feedback halves, then removes, its hold.
// DEADLINE-LABEL: events @deadline_hold_bites_another_chain
// DEADLINE: pass 0 model 134000 held 1 allowances [] bites [g: 28000]{{$}}
// DEADLINE-NOT: pass 1
// DEADLINE: pass 0 hold g after a: 24000{{$}}
// DEADLINE: remark: hold g after a: 24000{{$}}
// CHECK-LABEL: events @deadline_hold_bites_another_chain
// CHECK: pass 0 model 134000 held 1 allowances [] bites [g: 28000]{{$}}
// CHECK: pass 1 model 134000 held 1 allowances [g: 12000] bites [g: 28000]{{$}}
// CHECK: pass 2 model 110000 held 0 allowances [g: 0] bites []{{$}}
// CHECK-NOT: pass 3
// CHECK: chosen pass 2 order
// CHECK-NOT: remark: hold
// CHECK: scheduled model 110000 rollout 110000{{$}}
// CAP-LABEL: events @deadline_hold_bites_another_chain
// CAP: pass 0 model 134000 held 1 allowances [] bites [g: 28000]{{$}}
// CAP: pass 1 model 110000 held 0 allowances [g: 0] bites []{{$}}
module @deadline_hold_bites_another_chain attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event g uses x:40000 latency 0 after p; op a seconds 24000; op q seconds 1000; event u uses x:5000 latency 0 after q; op r seconds 10000 after u; op s seconds 45000 after r; op t seconds 1000 after g"} {
}

// -----

// A held chain that makes its own reader wait bites, yet the faster held pass stays the schedule.
// CHECK-LABEL: events @bite_on_own_reader
// CHECK: pass 0 model 151000 held 1 allowances [] bites [g: 1000]{{$}}
// CHECK: pass 1 model 151000 held 1 allowances [g: 500] bites [g: 1000]{{$}}
// CHECK: pass 2 model 157000 held 0 allowances [g: 0] bites []{{$}}
// CHECK: chosen pass 1 order
// CHECK: remark: hold g after q: 1000{{$}}
// CHECK: scheduled model 151000 rollout 151000{{$}}
module @bite_on_own_reader attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event g uses x:40000,y:40000 latency 0 after p; event w uses y:100000 latency 0 after p; op q seconds 1000; event u uses x:5000 latency 0 after q; op r seconds 1000 after u; op c seconds 100000 after r; op t seconds 1000 after g; op z seconds 1000 after w"} {
}

// -----

// Of passes tied by the model, the later, holding less, is the schedule: z's transfer sets the time of all three.
// CHECK-LABEL: events @tie_keeps_later_pass
// CHECK: model 158000 rollout 158000{{$}}
// CHECK: pass 0 model 157500 held 1 allowances [] bites [g: 1000]{{$}}
// CHECK: pass 2 model 157500 held 0 allowances [g: 0] bites []{{$}}
// CHECK: chosen pass 2 order
// CHECK-NOT: remark: hold
module @tie_keeps_later_pass attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; link k 1 in-flight 2; event z uses k:157500 latency 0; op p seconds 10000; event g uses x:40000,y:40000 latency 0 after p; event w uses y:100000 latency 0 after p; op q seconds 1000; event u uses x:5000 latency 0 after q; op r seconds 1000 after u; op c seconds 100000 after r; op t seconds 1000 after g; op z2 seconds 1000 after w"} {
}

// -----

// A kernel event fills a wait only once its whole step can follow what it reads: k1 consumes p but k2 of its step reads kp, so kp goes first.
// CHECK-LABEL: events @filler_waits_for_its_whole_step
// CHECK: chosen pass 0 order [p kp k1 k2 r]{{$}}
module @filler_waits_for_its_whole_step attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event c uses x:50000 latency 1000 after p; op r seconds 10000 after c; op kp seconds 5000; op k1 seconds 5000 after p step 9; op k2 seconds 5000 after kp,k1 step 9"} {
}

// -----

// A step reading a held chain doesn't start before the chain's issue: q's step also holds q2, a reader of g, so g goes at once rather than after r.
// CHECK-LABEL: events @reading_step_waits_for_held_chain
// CHECK: pass 0 model {{.*}} held 0 allowances [] bites []{{$}}
// CHECK-NOT: hold g
// CHECK: chosen pass 0 order [p q q2 t r s]{{$}}
module @reading_step_waits_for_held_chain attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event g uses x:40000 latency 0 after p; op q seconds 1000 step 7; event u uses x:5000 latency 0 after q; op r seconds 10000 after u; op s seconds 100000 after r; op q2 seconds 1000 after g step 7; op t seconds 1000 after g"} {
}

// -----

// A step's own communication doesn't keep it from filling: kc is of k1's step, so k1 runs in r's wait, and k2 follows before anything else fills.
// CHECK-LABEL: events @unit_with_own_communication_fills
// CHECK: chosen pass 0 order [p k1 k2 f r]{{$}}
module @unit_with_own_communication_fills attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event c0 uses x:50000 latency 1000 after p; op r seconds 10000 after c0; op k1 seconds 5000 after p step 9; event kc uses y:1000 latency 0 after k1 step 9; op k2 seconds 5000 after kc step 9; op f seconds 20000"} {
}

// -----

// A step's own communication supplied from outside counts as that supplier: kc of k1's step reads o, so o goes first.
// CHECK-LABEL: events @unit_communication_from_outside_waits
// CHECK: chosen pass 0 order [p o k1 k2 r]{{$}}
module @unit_communication_from_outside_waits attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event c0 uses x:50000 latency 1000 after p; op r seconds 10000 after c0; op o seconds 5000; op k1 seconds 5000 after p step 9; event kc uses y:1000 latency 0 after o step 9; op k2 seconds 5000 after kc,k1 step 9"} {
}

// -----

// A chain read by a step already started is not held: q2 is of q's step, which ran first.
// CHECK-LABEL: events @step_reading_a_chain_is_not_held_once_started
// CHECK: pass 0 model {{.*}} held 0 allowances [] bites []{{$}}
// CHECK-NOT: hold g
module @step_reading_a_chain_is_not_held_once_started attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op q seconds 1000 step 7; op p seconds 10000; event g uses x:40000 latency 0 after p; op w seconds 1000; event u uses x:5000 latency 0 after w; op r seconds 10000 after u; op s seconds 100000 after r; op q2 seconds 1000 after g step 7"} {
}

// -----

// The control: with q on its own step, g is held for u.
// CHECK-LABEL: events @held_chain_control
// CHECK: pass 0 hold g after w: 1000{{$}}
module @held_chain_control attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; op q seconds 1000; op p seconds 10000; event g uses x:40000 latency 0 after p; op w seconds 1000; event u uses x:5000 latency 0 after w; op r seconds 10000 after u; op s seconds 100000 after r; op q2 seconds 1000 after g"} {
}

// -----

// R3 holds l (slack 0.64 of its time), released early by the filler f, so the short chain s on x doesn't queue behind it.
// CHECK-LABEL: events @filler_does_not_release_blocker
// CHECK: model 126600 rollout 126600{{$}}
// CHECK: chosen pass {{[0-9]+}} order [p f a
// CHECK: remark: hold l after a: {{.*}}
// CHECK: scheduled model 121600 rollout {{.*}}
module @filler_does_not_release_blocker attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; link z 1 in-flight 2; op p seconds 10000; event e uses y:30000 latency 0 after p; op a seconds 10000 after e; op f seconds 10000; event l uses x:40000 latency 0 after f; event s uses x:5000 latency 0 after a; op b seconds 10000 after s; op c seconds 55600 after b; op t seconds 1000 after l"} {
}

// -----

// The same with l on another link: the filler still runs and nothing is held.
// CHECK-LABEL: events @filler_on_other_link_fills
// CHECK: pass 0 model 121600 held 0 allowances [] bites []{{$}}
// CHECK: chosen pass 0 order [p f a b c t]{{$}}
// CHECK-NOT: remark: hold
module @filler_on_other_link_fills attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; link z 1 in-flight 2; op p seconds 10000; event e uses y:30000 latency 0 after p; op a seconds 10000 after e; op f seconds 10000; event l uses z:40000 latency 0 after f; event s uses x:5000 latency 0 after a; op b seconds 10000 after s; op c seconds 55600 after b; op t seconds 1000 after l"} {
}

// -----

// R3 holds a filler-released chain whose slack exceeds its own time (50000 against 40000).
// CHECK-LABEL: events @holdable_blocker_held
// CHECK: remark: hold l after a: {{.*}}
module @holdable_blocker_held attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; link z 1 in-flight 2; op p seconds 10000; event e uses y:30000 latency 0 after p; op a seconds 10000 after e; op f seconds 10000; event l uses x:40000 latency 0 after f; event s uses x:5000 latency 0 after a; op b seconds 10000 after s; op c seconds 80000 after b; op t seconds 1000 after l"} {
}

// -----

// R3 holds a chain whose slack lies between `holdMargin` of its time and its time (30000 against 40000).
// CHECK-LABEL: events @blocker_held_below_own_time
// CHECK: remark: hold l after a: {{.*}}
module @blocker_held_below_own_time attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; link z 1 in-flight 2; op p seconds 10000; event e uses y:30000 latency 0 after p; op a seconds 10000 after e; op f seconds 10000; event l uses x:40000 latency 0 after f; event s uses x:5000 latency 0 after a; op b seconds 10000 after s; op c seconds 60000 after b; op t seconds 1000 after l"} {
}

// -----

// Below `holdMargin` of its time (16000 against 40000), the same chain is released with its supplier.
// CHECK-LABEL: events @no_hold_filler_below_margin
// CHECK: pass 0 model {{.*}} held 0 allowances [] bites []{{$}}
// CHECK-NOT: remark: hold
module @no_hold_filler_below_margin attributes {distributed.test_events = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; link z 1 in-flight 2; op p seconds 10000; event e uses y:30000 latency 0 after p; op a seconds 10000 after e; op f seconds 10000; event l uses x:40000 latency 0 after f; event s uses x:5000 latency 0 after a; op b seconds 10000 after s; op c seconds 46000 after b; op t seconds 1000 after l"} {
}
