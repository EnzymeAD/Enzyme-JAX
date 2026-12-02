// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-lns-schedule 2>&1 >/dev/null | FileCheck %s

// Synthetic event lists timed by the critical-path model and the rollout.
// Unless a case says otherwise: links of 1 B/ns, memory unbounded and events
// drawing none of it, so the model and the rollout time alike.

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
