// RUN: enzymexlamlir-opt %s --split-input-file --verify-each --distributed-test-lns-simulation 2>&1 >/dev/null | FileCheck %s --check-prefixes=WAIT_SPLIT,TWO_INPUTS,CONTENTION,MEMORY,MEMORY_SHARED,CRITICAL,CRITICAL_SHORT,ACCOUNTING,QUEUED,UNSERVED,MEMORY_TURN,QUEUED_TWO_LINKS

// Gives each slice of an operator's lost time to the event responsible, sums
// the slices into each event's exposed time and marks the critical path, on
// synthetic timelines. Each case is named by its check prefix; its comment
// gives the hand-worked answer. Capacities are bytes per ns.
// Each case's check prefix must be listed on the RUN line.

// wait_split: e1 runs 1.5..3 after a latency from 1, and e2 runs 3..4 behind
// it. h waits 1..4: while e2 is pending its wait goes to e1 (2), then to e2
// (1), so delay 3 = 2 + 1. The path is h, e2, e1 and e1's supplier a.
// WAIT_SPLIT-LABEL: remark: time 5{{$}}
// WAIT_SPLIT: remark: h: start 4 finish 5 delay 3{{$}}
// WAIT_SPLIT: remark: e1: exposed 2{{$}}
// WAIT_SPLIT: remark: e2: exposed 1{{$}}
// WAIT_SPLIT: remark: h: slices [e1: 2 e2: 1]{{$}}
// WAIT_SPLIT: remark: critical [a e1 e2 h]{{$}}
module attributes {distributed.test_timeline = "channel link 100; op a seconds 1; event e1 latency 0.5 uses link:150 after a; event e2 uses link:100 after e1; op h seconds 1 after e2"} {
}

// -----

// two_inputs: e1 (0..1) and e2 (0..3) are on links of their own. h waits
// 0..3: 0..1 split equally (0.5 each), 1..3 to e2 alone (2), so e2 has 2.5.
// h last waited on e2 alone, so e1 is off the path.
// TWO_INPUTS-LABEL: remark: time 4{{$}}
// TWO_INPUTS: remark: h: start 3 finish 4 delay 3{{$}}
// TWO_INPUTS: remark: e1: exposed 0.5{{$}}
// TWO_INPUTS: remark: e2: exposed 2.5{{$}}
// TWO_INPUTS: remark: h: slices [e1: 0.5 e2: 2.5]{{$}}
// TWO_INPUTS: remark: critical [e2 h]{{$}}
module attributes {distributed.test_timeline = "channel l1 100; channel l2 100; event e1 uses l1:100; event e2 uses l2:300; op h seconds 1 after e1,e2"} {
}

// -----

// contention: e1 and e2 split the link until e1's 100 bytes finish at 2; e2
// then takes the link alone until 4. h reads only e1, so its wait 0..2 goes
// to e1, though e2 slowed it; e2 is exposed to nothing. The time ends with e2
// at 4, after the last operator: that tail is not attributed.
// CONTENTION-LABEL: remark: time 4{{$}}
// CONTENTION: remark: h: start 2 finish 3 delay 2{{$}}
// CONTENTION: remark: e1: exposed 2{{$}}
// CONTENTION-NOT: e2: exposed
// CONTENTION: remark: h: slices [e1: 2]{{$}}
// CONTENTION: remark: critical [e1 h]{{$}}
module attributes {distributed.test_timeline = "channel link 100; event e1 uses link:100; event e2 uses link:300; op h seconds 1 after e1"} {
}

// -----

// memory: o and e share memory at rates 1/3 and 2/3 (of their activity per ns)
// until e finishes at 1.5, with o half done; o then runs alone for its last
// 0.5. o loses 1.5 x (1 - 1/3) = 1, all given to e, the only event on memory.
// MEMORY-LABEL: remark: time 2{{$}}
// MEMORY: remark: o: start 0 finish 2 delay 1{{$}}
// MEMORY: remark: e: start 0 finish 1.5{{$}}
// MEMORY: remark: e: exposed 1{{$}}
// MEMORY: remark: o: slices [e: 1]{{$}}
// MEMORY: remark: critical [o]{{$}}
module attributes {distributed.test_timeline = "channel memory 100; channel link 1000; op o seconds 1 uses memory:100; event e uses link:50,memory:100"} {
}

// -----

// memory_shared: o, e1 and e2 rise until memory is full at o 0.25, e1 0.5 and
// e2 0.5 of their activity per ns, using 25, 50 and 25 B/ns of memory. Both
// events finish at 2, with o half done; o runs alone for its last 0.5. o
// loses 2 x (1 - 0.25) = 1.5, split 50 : 25 between e1 and e2.
// MEMORY_SHARED-LABEL: remark: time 2.5{{$}}
// MEMORY_SHARED: remark: o: start 0 finish 2.5 delay 1.5{{$}}
// MEMORY_SHARED: remark: e1: exposed 1{{$}}
// MEMORY_SHARED: remark: e2: exposed 0.5{{$}}
// MEMORY_SHARED: remark: o: slices [e1: 1 e2: 0.5]{{$}}
module attributes {distributed.test_timeline = "channel memory 100; channel link1 1000; channel link2 1000; op o seconds 1 uses memory:100; event e1 uses link1:50,memory:100; event e2 uses link2:50,memory:50"} {
}

// -----

// critical: e runs 1..4 after a while z runs 1..2; h waits 2..4 on e, then
// runs 4..5, and `end` follows. The path is end, h, e and e's supplier a: z
// ran while h waited, so it is off the path.
// CRITICAL-LABEL: remark: time 5{{$}}
// CRITICAL: remark: h: start 4 finish 5 delay 2{{$}}
// CRITICAL: remark: critical [a e h end]{{$}}
module attributes {distributed.test_timeline = "channel link 100; op a seconds 1; event e uses link:300 after a; op z seconds 1; op h seconds 1 after e; op end seconds 0"} {
}

// -----

// critical_short: as CRITICAL with e short (1..1.5), so h never waits and
// the path goes back through the operators alone: end, h, z, a.
// CRITICAL_SHORT-LABEL: remark: time 3{{$}}
// CRITICAL_SHORT: remark: h: start 2 finish 3 delay 0{{$}}
// CRITICAL_SHORT-NOT: exposed
// CRITICAL_SHORT: remark: critical [a z h end]{{$}}
module attributes {distributed.test_timeline = "channel link 100; op a seconds 1; event e uses link:50 after a; op z seconds 1; op h seconds 1 after e; op end seconds 0"} {
}

// -----

// accounting: memory, contention and waiting in one timeline. a and m share
// memory at 0.5 each until both finish at 2: a's delay is 1, given to m. On
// the link e1 (0.5) and e2 (0.25) share until e1 finishes at 2; e2 then runs
// alone at 0.5 until 3. h waits 2..3 on e2: delay 1. end runs at 4. Per
// operator the delay equals its slices, and the time is the sum of alone
// times plus delays: (1 + 1 + 0) + (1 + 1 + 0) = 4.
// ACCOUNTING-LABEL: remark: time 4{{$}}
// ACCOUNTING: remark: a: start 0 finish 2 delay 1{{$}}
// ACCOUNTING: remark: m: start 0 finish 2{{$}}
// ACCOUNTING: remark: e1: start 0 finish 2{{$}}
// ACCOUNTING: remark: e2: start 0 finish 3{{$}}
// ACCOUNTING: remark: h: start 3 finish 4 delay 1{{$}}
// ACCOUNTING: remark: end: start 4 finish 4 delay 0{{$}}
// ACCOUNTING: remark: m: exposed 1{{$}}
// ACCOUNTING-NOT: e1: exposed
// ACCOUNTING: remark: e2: exposed 1{{$}}
// ACCOUNTING: remark: a: slices [m: 1]{{$}}
// ACCOUNTING: remark: h: slices [e2: 1]{{$}}
// ACCOUNTING: remark: critical [e2 h end]{{$}}
module attributes {distributed.test_timeline = "channel memory 100; channel link 100; op a seconds 1 uses memory:100; event m uses memory:100; event e1 uses link:100; event e2 uses link:200; op h seconds 1 after e2; op end seconds 0"} {
}

// -----

// queued: one in flight on l, so e2 waits for e1's place until 2, then moves
// 2..3. h waits 0..3: 0..2 to e1, the event holding the link e2 is queued
// for, then 2..3 to e2. The path goes from e2 to e1, which it waited behind.
// QUEUED-LABEL: remark: time 4{{$}}
// QUEUED: remark: e2: start 2 finish 3{{$}}
// QUEUED: remark: h: start 3 finish 4 delay 3{{$}}
// QUEUED: remark: h: slices [e1: 2 e2: 1]{{$}}
// QUEUED: remark: critical [e1 e2 h]{{$}}
module attributes {distributed.test_timeline = "link l 100 in-flight 1; event e1 uses l:200; event e2 uses l:100; op h seconds 1 after e2"} {
}

// -----

// unserved: e2 is admitted at once, but past its latency at 1 it waits for
// e1, admitted before it, to finish moving at 2. h waits 0..3: 0..1 to e2 in
// its latency, 1..2 to e1, which holds the link, and 2..3 to e2.
// UNSERVED-LABEL: remark: time 4{{$}}
// UNSERVED: remark: e2: start 0 finish 3{{$}}
// UNSERVED: remark: h: slices [e1: 1 e2: 2]{{$}}
// UNSERVED: remark: critical [e1 e2 h]{{$}}
module attributes {distributed.test_timeline = "link l 100; event e1 uses l:200; event e2 latency 1 uses l:100; op h seconds 1 after e2"} {
}

// -----

// memory_turn: e1 and e2 share one link, and each needs 2 ns of memory alone
// against 1 ns of link. e1, admitted first, fills memory at half the link, so
// e2, whose turn on the link has not come, gets nothing until e1 finishes at
// 2, then runs alone until 4. h's wait 0..2 goes to e1, the event ahead on
// the link, not to e2, and the path goes from e2 to e1.
// MEMORY_TURN-LABEL: remark: time 5{{$}}
// MEMORY_TURN: remark: e1: start 0 finish 2{{$}}
// MEMORY_TURN: remark: e2: start 0 finish 4{{$}}
// MEMORY_TURN: remark: h: slices [e1: 2 e2: 2]{{$}}
// MEMORY_TURN: remark: critical [e1 e2 h]{{$}}
module attributes {distributed.test_timeline = "channel m 100; link l 100; event e1 uses l:100,m:200; event e2 uses l:100,m:200; op h seconds 1 after e2"} {
}

// -----

// queued_two_links: C is queued behind A on x and behind B on w. A waits for
// P on y (until 1), B for Q on z (until 2), so C is held until 2, when B is
// admitted. h's wait goes 0..2 to Q, through B, the later queued of the two
// C waits behind, then 2..3 to B, which C waits behind on w, then 3..4 to C.
// QUEUED_TWO_LINKS-LABEL: remark: time 5{{$}}
// QUEUED_TWO_LINKS: remark: h: slices [Q: 2 B: 1 C: 1]{{$}}
module attributes {distributed.test_timeline = "link x 100 in-flight 3; link w 100 in-flight 3; link y 100 in-flight 1; link z 100 in-flight 1; event P uses y:100; event Q uses z:200; event A uses x:100,y:100; event B uses w:100,z:100; event C uses x:100,w:100; op h seconds 1 after C"} {
}

// -----

// queued_two_links_swapped: the same with C's links listed the other way
// round gives the same slices.
// QUEUED_TWO_LINKS-LABEL: remark: time 5{{$}}
// QUEUED_TWO_LINKS: remark: h: slices [Q: 2 B: 1 C: 1]{{$}}
module attributes {distributed.test_timeline = "link x 100 in-flight 3; link w 100 in-flight 3; link y 100 in-flight 1; link z 100 in-flight 1; event P uses y:100; event Q uses z:200; event A uses x:100,y:100; event B uses w:100,z:100; event C uses w:100,x:100; op h seconds 1 after C"} {
}
