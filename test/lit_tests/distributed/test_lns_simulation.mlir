// RUN: enzymexlamlir-opt %s --split-input-file --verify-each --distributed-test-lns-simulation 2>&1 >/dev/null | FileCheck %s

// Times synthetic timelines with the plan search's fluid simulation. Capacities
// are bytes per ns; each case's comment gives the hand-worked answer.

// share_link_equally: a and b split the link 50/50 until b's 10 bytes finish
// at 0.2; a has moved 10 of 40 and takes the whole link for the other 30.
// CHECK-LABEL: remark: time 0.5{{$}}
// CHECK: remark: a: start 0 finish 0.5{{$}}
// CHECK: remark: b: start 0 finish 0.2{{$}}
module attributes {distributed.test_timeline = "channel link 100; event a uses link:40; event b uses link:10"} {
}

// -----

// spare_capacity_goes_to_others: a fills its own 10 B/ns channel, so b gets the
// other 90 of the nic: b's 8 bytes take 8/90, a's take 8/10.
// CHECK-LABEL: remark: time 0.8{{$}}
// CHECK: remark: a: start 0 finish 0.8{{$}}
// CHECK: remark: b: start 0 finish 0.0888889{{$}}
module attributes {distributed.test_timeline = "channel own 10; channel nic 100; event a uses own:8,nic:8; event b uses nic:8"} {
}

// -----

// operator_at_its_cap_leaves_memory: o's cap needs 16 B/ns of memory; e takes
// the other 48, which is 24 B/ns of link, so e takes 1/3 and o is not slowed.
// CHECK-LABEL: remark: time 2{{$}}
// CHECK: remark: o: start 0 finish 2 delay 0{{$}}
// CHECK: remark: e: start 0 finish 0.333333{{$}}
module attributes {distributed.test_timeline = "channel memory 64; channel link 1000; op o seconds 2 uses memory:32; event e uses link:8,memory:16"} {
}

// -----

// event_slows_memory_bound_operator: o and e rise together until memory is
// full at 1/3 and 2/3 of their activity per ns: e finishes at 1.5, with o half
// done, and o then runs alone for its last 0.5.
// CHECK-LABEL: remark: time 2{{$}}
// CHECK: remark: o: start 0 finish 2 delay 1{{$}}
// CHECK: remark: e: start 0 finish 1.5{{$}}
module attributes {distributed.test_timeline = "channel memory 100; channel link 1000; op o seconds 1 uses memory:100; event e uses link:50,memory:100"} {
}

// -----

// no_overlap: e starts when a finishes and b waits for it: 1 + 1 + 1.
// CHECK-LABEL: remark: time 3{{$}}
// CHECK: remark: e: start 1 finish 2{{$}}
// CHECK: remark: b: start 2 finish 3 delay 1{{$}}
module attributes {distributed.test_timeline = "channel link 100; op a seconds 1; event e uses link:100 after a; op b seconds 1 after e"} {
}

// -----

// full_overlap: e runs during c, so b starts as soon as c finishes.
// CHECK-LABEL: remark: time 4{{$}}
// CHECK: remark: e: start 1 finish 2{{$}}
// CHECK: remark: c: start 1 finish 3 delay 0{{$}}
// CHECK: remark: b: start 3 finish 4 delay 0{{$}}
module attributes {distributed.test_timeline = "channel link 100; op a seconds 1; event e uses link:100 after a; op c seconds 2; op b seconds 1 after e"} {
}

// -----

// latency_before_bytes: e waits out 0.5 before its 1 ns of bytes.
// CHECK-LABEL: remark: time 3.5{{$}}
// CHECK: remark: e: start 1 finish 2.5{{$}}
// CHECK: remark: b: start 2.5 finish 3.5 delay 1.5{{$}}
module attributes {distributed.test_timeline = "channel link 50; op a seconds 1; event e latency 0.5 uses link:50 after a; op b seconds 1 after e"} {
}

// -----

// chain_waits_for_previous_step: e2 has a free channel from 0 but starts only
// when its supplier e1 finishes; o, the first operator, is delayed by all 2.
// CHECK-LABEL: remark: time 2{{$}}
// CHECK: remark: e1: start 0 finish 1{{$}}
// CHECK: remark: e2: start 1 finish 2{{$}}
// CHECK: remark: o: start 2 finish 2 delay 2{{$}}
module attributes {distributed.test_timeline = "channel x 100; channel y 100; event e1 uses x:100; event e2 uses y:100 after e1; op o seconds 0 after e2"} {
}

// -----

// two_events_contend_on_one_link: ea runs alone from 1 to 2 (half done), then
// shares the link with eb at 25 B/ns until 4; eb then has the link to itself
// for its last 50 bytes. c waits from b's finish at 2 until 5.
// CHECK-LABEL: remark: time 5{{$}}
// CHECK: remark: ea: start 1 finish 4{{$}}
// CHECK: remark: eb: start 2 finish 5{{$}}
// CHECK: remark: c: start 5 finish 5 delay 3{{$}}
module attributes {distributed.test_timeline = "channel link 50; op a seconds 1; event ea uses link:100 after a; op b seconds 1; event eb uses link:100 after b; op c seconds 0 after ea,eb"} {
}

// -----

// The in-flight rule on links. A stream of 8 chunks: each chunk is a
// collective of latency L then a transfer of a/8, read (incoming) or supplied
// (outgoing) by its own operator of P/8. Its steady period is
// max(a/8, (L + a/8)/N) for N collectives in flight.

// incoming_chunks_n1: L = 1, a/8 = 2, P/8 = 1. One in flight: e_k is admitted
// at 3k when e_(k-1) finishes, so the 8 chunks pay 8 latencies: e7 finishes
// at 8L + a = 24 and p7 at 25.
// CHECK-LABEL: remark: time 25{{$}}
// CHECK: remark: e1: start 3 finish 6{{$}}
// CHECK: remark: e7: start 21 finish 24{{$}}
// CHECK: remark: p7: start 24 finish 25 delay 2{{$}}
module attributes {distributed.test_timeline = "link l 100 in-flight 1; event e0 latency 1 uses l:200; event e1 latency 1 uses l:200; event e2 latency 1 uses l:200; event e3 latency 1 uses l:200; event e4 latency 1 uses l:200; event e5 latency 1 uses l:200; event e6 latency 1 uses l:200; event e7 latency 1 uses l:200; op p0 seconds 1 after e0; op p1 seconds 1 after e1; op p2 seconds 1 after e2; op p3 seconds 1 after e3; op p4 seconds 1 after e4; op p5 seconds 1 after e5; op p6 seconds 1 after e6; op p7 seconds 1 after e7"} {
}

// -----

// incoming_chunks_n2: as incoming_chunks_n1 with two in flight. e1's latency
// runs under e0's transfer, and each later chunk is admitted as the one two
// ahead finishes, its latency over before the link is free: the link moves
// bytes from 1 to 17 without a gap, so the time is L + a + P/8 = 18. e0 and
// e1 are served one after the other, not side by side.
// CHECK-LABEL: remark: time 18{{$}}
// CHECK: remark: e0: start 0 finish 3{{$}}
// CHECK: remark: e1: start 0 finish 5{{$}}
// CHECK: remark: e2: start 3 finish 7{{$}}
// CHECK: remark: e7: start 13 finish 17{{$}}
// CHECK: remark: p7: start 17 finish 18 delay 1{{$}}
module attributes {distributed.test_timeline = "link l 100 in-flight 2; event e0 latency 1 uses l:200; event e1 latency 1 uses l:200; event e2 latency 1 uses l:200; event e3 latency 1 uses l:200; event e4 latency 1 uses l:200; event e5 latency 1 uses l:200; event e6 latency 1 uses l:200; event e7 latency 1 uses l:200; op p0 seconds 1 after e0; op p1 seconds 1 after e1; op p2 seconds 1 after e2; op p3 seconds 1 after e3; op p4 seconds 1 after e4; op p5 seconds 1 after e5; op p6 seconds 1 after e6; op p7 seconds 1 after e7"} {
}

// -----

// incoming_chunks_short_transfers_n1: L = 3, a/8 = 1, P/8 = 1: a chunk's
// transfer is below its latency. One in flight pays every latency, 4 ns per
// chunk, so the time is 33, slower than the whole transfer and compute
// (3 + 8 + 8 = 19).
// CHECK-LABEL: remark: time 33{{$}}
// CHECK: remark: e7: start 28 finish 32{{$}}
module attributes {distributed.test_timeline = "link l 100 in-flight 1; event e0 latency 3 uses l:100; event e1 latency 3 uses l:100; event e2 latency 3 uses l:100; event e3 latency 3 uses l:100; event e4 latency 3 uses l:100; event e5 latency 3 uses l:100; event e6 latency 3 uses l:100; event e7 latency 3 uses l:100; op p0 seconds 1 after e0; op p1 seconds 1 after e1; op p2 seconds 1 after e2; op p3 seconds 1 after e3; op p4 seconds 1 after e4; op p5 seconds 1 after e5; op p6 seconds 1 after e6; op p7 seconds 1 after e7"} {
}

// -----

// incoming_chunks_short_transfers_n2: two in flight give a period of
// (L + a/8)/2 = 2: each chunk is admitted as the one two ahead of it
// finishes (e2 at 4, e3 at 5, e4 at 8, e5 at 9), a pair every 4 ns, so e7
// finishes at 17 and the time is 18.
// CHECK-LABEL: remark: time 18{{$}}
// CHECK: remark: e2: start 4 finish 8{{$}}
// CHECK: remark: e3: start 5 finish 9{{$}}
// CHECK: remark: e7: start 13 finish 17{{$}}
module attributes {distributed.test_timeline = "link l 100 in-flight 2; event e0 latency 3 uses l:100; event e1 latency 3 uses l:100; event e2 latency 3 uses l:100; event e3 latency 3 uses l:100; event e4 latency 3 uses l:100; event e5 latency 3 uses l:100; event e6 latency 3 uses l:100; event e7 latency 3 uses l:100; op p0 seconds 1 after e0; op p1 seconds 1 after e1; op p2 seconds 1 after e2; op p3 seconds 1 after e3; op p4 seconds 1 after e4; op p5 seconds 1 after e5; op p6 seconds 1 after e6; op p7 seconds 1 after e7"} {
}

// -----

// incoming_chunks_short_transfers_n4: N = 1 + L*8/a = 4 hides every latency
// but the first: e4 is admitted at 4, when e0 finishes, and its latency ends
// at 7, as e3's transfer does. The link is busy from 3 to 11, so the time is
// L + a + P/8 = 12.
// CHECK-LABEL: remark: time 12{{$}}
// CHECK: remark: e3: start 0 finish 7{{$}}
// CHECK: remark: e4: start 4 finish 8{{$}}
// CHECK: remark: e7: start 7 finish 11{{$}}
module attributes {distributed.test_timeline = "link l 100 in-flight 4; event e0 latency 3 uses l:100; event e1 latency 3 uses l:100; event e2 latency 3 uses l:100; event e3 latency 3 uses l:100; event e4 latency 3 uses l:100; event e5 latency 3 uses l:100; event e6 latency 3 uses l:100; event e7 latency 3 uses l:100; op p0 seconds 1 after e0; op p1 seconds 1 after e1; op p2 seconds 1 after e2; op p3 seconds 1 after e3; op p4 seconds 1 after e4; op p5 seconds 1 after e5; op p6 seconds 1 after e6; op p7 seconds 1 after e7"} {
}

// -----

// outgoing_chunks_n1: p_k supplies e_k (L = 1, a/8 = 2, P/8 = 1) and z reads
// them all. One in flight: e0 runs 1..4, and each later chunk, released
// while the one before is in flight, is admitted when it finishes, at
// 4, 7, ...: e7 finishes at P/8 + 8L + a = 25.
// CHECK-LABEL: remark: time 25{{$}}
// CHECK: remark: e1: start 4 finish 7{{$}}
// CHECK: remark: e7: start 22 finish 25{{$}}
module attributes {distributed.test_timeline = "link l 100 in-flight 1; op p0 seconds 1; event e0 latency 1 uses l:200 after p0; op p1 seconds 1; event e1 latency 1 uses l:200 after p1; op p2 seconds 1; event e2 latency 1 uses l:200 after p2; op p3 seconds 1; event e3 latency 1 uses l:200 after p3; op p4 seconds 1; event e4 latency 1 uses l:200 after p4; op p5 seconds 1; event e5 latency 1 uses l:200 after p5; op p6 seconds 1; event e6 latency 1 uses l:200 after p6; op p7 seconds 1; event e7 latency 1 uses l:200 after p7; op z seconds 0 after e0,e1,e2,e3,e4,e5,e6,e7"} {
}

// -----

// outgoing_chunks_n2: two in flight. e_k (k >= 2) is released at k + 1, is
// admitted at 2k when e_(k-2) finishes, and its latency is over before the
// link is free: the link moves bytes from 2 to 18 without a gap, so the time
// is P/8 + L + a = 18.
// CHECK-LABEL: remark: time 18{{$}}
// CHECK: remark: e1: start 2 finish 6{{$}}
// CHECK: remark: e2: start 4 finish 8{{$}}
// CHECK: remark: e7: start 14 finish 18{{$}}
module attributes {distributed.test_timeline = "link l 100 in-flight 2; op p0 seconds 1; event e0 latency 1 uses l:200 after p0; op p1 seconds 1; event e1 latency 1 uses l:200 after p1; op p2 seconds 1; event e2 latency 1 uses l:200 after p2; op p3 seconds 1; event e3 latency 1 uses l:200 after p3; op p4 seconds 1; event e4 latency 1 uses l:200 after p4; op p5 seconds 1; event e5 latency 1 uses l:200 after p5; op p6 seconds 1; event e6 latency 1 uses l:200 after p6; op p7 seconds 1; event e7 latency 1 uses l:200 after p7; op z seconds 0 after e0,e1,e2,e3,e4,e5,e6,e7"} {
}

// -----

// admission_by_release: e0 holds the only place until 10. eb, listed after
// ea, is released at 1 (after b) and ea at 3 (after a), so eb is admitted
// first.
// CHECK-LABEL: remark: time 12{{$}}
// CHECK: remark: e0: start 0 finish 10{{$}}
// CHECK: remark: ea: start 11 finish 12{{$}}
// CHECK: remark: eb: start 10 finish 11{{$}}
module attributes {distributed.test_timeline = "link l 100 in-flight 1; event e0 uses l:1000; op b seconds 1; op a seconds 2; event ea uses l:100 after a; event eb uses l:100 after b"} {
}

// -----

// two_axes_overlap: one in flight per link. ex2 waits for ex1 on x, but ey,
// released with them and listed after ex2, has y to itself from 0.
// CHECK-LABEL: remark: time 3{{$}}
// CHECK: remark: ex1: start 0 finish 2{{$}}
// CHECK: remark: ex2: start 2 finish 3{{$}}
// CHECK: remark: ey: start 0 finish 1{{$}}
module attributes {distributed.test_timeline = "link x 100 in-flight 1; link y 100 in-flight 1; event ex1 uses x:200; event ex2 uses x:100; event ey uses y:100"} {
}

// -----

// two_step_chunks: two chunks of a two-step collective, step 1 on x and step
// 2 on y, one in flight per link (L = 1, 2 ns of bytes per step). Step 2 of
// chunk a runs 3..6 on y while step 1 of chunk b runs 3..6 on x, so the time
// is 9, not 12.
// CHECK-LABEL: remark: time 9{{$}}
// CHECK: remark: s1a: start 0 finish 3{{$}}
// CHECK: remark: s1b: start 3 finish 6{{$}}
// CHECK: remark: s2a: start 3 finish 6{{$}}
// CHECK: remark: s2b: start 6 finish 9{{$}}
module attributes {distributed.test_timeline = "link x 100 in-flight 1; link y 100 in-flight 1; event s1a latency 1 uses x:200; event s1b latency 1 uses x:200; event s2a latency 1 uses y:200 after s1a; event s2b latency 1 uses y:200 after s1b"} {
}

// -----

// unbounded: with no limit all four latencies (5 each) overlap, and the link
// serves the transfers (1 each) in admission order: 5..6, ..., 8..9.
// CHECK-LABEL: remark: time 9{{$}}
// CHECK: remark: e0: start 0 finish 6{{$}}
// CHECK: remark: e1: start 0 finish 7{{$}}
// CHECK: remark: e3: start 0 finish 9{{$}}
module attributes {distributed.test_timeline = "link l 100; event e0 latency 5 uses l:100; event e1 latency 5 uses l:100; event e2 latency 5 uses l:100; event e3 latency 5 uses l:100; op o seconds 0 after e0,e1,e2,e3"} {
}

// -----

// issue_point_releases_at_later_of_two: e's supplier p finishes at 10 but its
// issue point q at 30, so e moves 30..40 rather than 10..20, and r waits 10 on
// it. The critical path runs from e back to q, which released it.
// CHECK-LABEL: remark: time 45{{$}}
// CHECK: remark: e: start 30 finish 40{{$}}
// CHECK: remark: r: start 40 finish 45 delay 10{{$}}
// CHECK: remark: critical [p q e r]{{$}}
module attributes {distributed.test_timeline = "link l 10 in-flight 2; op p seconds 10; op q seconds 20; event e uses l:100 after p issue q; op r seconds 5 after e"} {
}

// -----

// issue_point_before_supplier_changes_nothing: q finishes at 10, before e's
// supplier p at 30, so e is released at 30 as without an issue point, and the
// critical path runs from e back to p.
// CHECK-LABEL: remark: time 45{{$}}
// CHECK: remark: e: start 30 finish 40{{$}}
// CHECK: remark: r: start 40 finish 45 delay 10{{$}}
// CHECK: remark: critical [q p e r]{{$}}
module attributes {distributed.test_timeline = "link l 10 in-flight 2; op q seconds 10; op p seconds 20; event e uses l:100 after p issue q; op r seconds 5 after e"} {
}

// -----

// The event each event last waited behind for a link (the `behind` lines).

// queued_at_full_link_reports_holder: one in flight; e is released while h
// holds the link, so it queues at the full link behind h until 10.
// CHECK-LABEL: remark: time 11{{$}}
// CHECK: remark: e: start 10 finish 11{{$}}
// CHECK: remark: e: behind h{{$}}
// CHECK: remark: critical
module attributes {distributed.test_timeline = "link l 100 in-flight 1; event h uses l:1000; event e uses l:100; op o seconds 0 after e"} {
}

// -----

// queued_behind_earlier_queued: f queues at x, full with h; e has a place on
// y but queues behind f, which needs y too. Both are admitted at 10, and e's
// latency outlasts f's transfer, so e never waits for its turn on y. e
// reports f, the edge it waited on, not h, the event in flight.
// CHECK-LABEL: remark: time 13{{$}}
// CHECK: remark: e: start 10 finish 13{{$}}
// CHECK: remark: f: behind h{{$}}
// CHECK: remark: e: behind f{{$}}
// CHECK: remark: critical
module attributes {distributed.test_timeline = "link x 100 in-flight 1; link y 100 in-flight 2; event h uses x:1000; event f uses x:100,y:100; event e latency 2 uses y:100; op o seconds 0 after e"} {
}

// -----

// unserved_reports_link_holder: two in flight, both admitted at 0; e's
// latency ends at 1, but the link serves h, admitted first, until 10.
// CHECK-LABEL: remark: time 11{{$}}
// CHECK: remark: e: start 0 finish 11{{$}}
// CHECK: remark: e: behind h{{$}}
// CHECK: remark: critical
module attributes {distributed.test_timeline = "link l 100 in-flight 2; event h uses l:1000; event e latency 1 uses l:100; op o seconds 0 after e"} {
}

// -----

// two_holders_reports_last: e needs x and y, one in flight each. It queues
// at x behind h1 until 1, then at y behind h2 until 10, and reports h2.
// CHECK-LABEL: remark: time 11{{$}}
// CHECK: remark: e: start 10 finish 11{{$}}
// CHECK: remark: e: behind h2{{$}}
// CHECK: remark: critical
module attributes {distributed.test_timeline = "link x 100 in-flight 1; link y 100 in-flight 1; event h1 uses x:100; event h2 uses y:1000; event e uses x:100,y:100; op o seconds 0 after e"} {
}

// -----

// negative_no_wait_no_holder: a and b move at once on links of their own, so
// neither waits for a link and neither reports a holder.
// CHECK-LABEL: remark: time 10{{$}}
// CHECK-NOT: behind
// CHECK: remark: critical
module attributes {distributed.test_timeline = "link x 100 in-flight 1; link y 100 in-flight 1; event a uses x:1000; event b uses y:100; op o seconds 0 after a,b"} {
}
