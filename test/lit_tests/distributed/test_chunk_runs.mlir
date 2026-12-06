// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=split-join=free 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=expand=true 2>&1 >/dev/null | FileCheck %s --check-prefix=EXPAND
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=screen=true 2>&1 >/dev/null | FileCheck %s --check-prefix=SCREEN
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=credits=true 2>&1 >/dev/null | FileCheck %s --check-prefix=CREDIT
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=hold-edges=2 2>&1 >/dev/null | FileCheck %s --check-prefix=CAPPED
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=split-join=pass 2>&1 >/dev/null | FileCheck %s --check-prefix=PASS
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=window-events=2 2>&1 >/dev/null | FileCheck %s --check-prefix=WINDOW

// Chunk runs planned at the stalls of synthetic event lists (ChunkRuns.h).
// Unless a case says otherwise: links of 1 B/ns with 2 collectives in flight,
// so a collective of 80000 bytes and latency 1000 has a transfer a = 80000 and
// L = 1000; the stall threshold is 1000; kernel chunks cost c1 / k; splits and
// joins copy nothing, as events without `out` bytes have no tile to copy and
// the first RUN line prices them free. Each case's comment gives the
// hand-worked score `g` of the run taken, and the cases pin the run's items
// and count.

// A small supplier hides little: the producer side's budget is a = 80000 at
// every k, so the walk takes p (5000), then q (90000 in all), and stops before
// r. At k = 8 the chunks pass q and p chunk by chunk, each period 11875 longer
// than a chunk's transfer of 10000, so the last chunk leaves at 105000 and o
// starts at 116000 against 186000: g = 70000 = (1 - 1/8) a.
// CHECK-LABEL: chunk runs @producer_side_small_supplier
// CHECK: stall o on e: E 81000 dependencies 81000{{$}}
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [q p e] g 70000{{$}}
// CHECK: at o: run 0 kept
// CHECK: run 0 a@1x8: [q:8 p:8 e:8]{{$}}
module @producer_side_small_supplier attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op r seconds 10000 carries a@1x8; op q seconds 90000 after r carries a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// The same list with q's base case refusing a@1x8's chunk at 8: q doesn't
// carry the digit for a run, so the producer walk takes p and stops before
// q, where it would otherwise mark the candidate unpriced. p alone hides
// (1 - 1/k) of its 5000: g = 4375 at k = 8, and k = 4 (3750) is within L of
// it.
// CHECK-LABEL: chunk runs @refused_at_count_drops_carry
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [p e] g 4375{{$}}
// CHECK: run 0 a@1x8: [p:4 e:4]{{$}}
module @refused_at_count_drops_carry attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op r seconds 10000 carries a@1x8; op q seconds 90000 after r carries a@1x8 refused a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// The first reader has enough work: o (100000) covers the consumer budget of
// a = 80000, so the walk stops before n though n carries the digit. At k = 8,
// o's chunks of 12500 follow the chunks arriving every 10000 from 21000:
// o ends at 121000 against 191000, g = 70000.
// CHECK-LABEL: chunk runs @consumer_side_enough_work
// CHECK: candidate at o: consumer a@1x8 k 8 budget 80000 items [e o] g 70000{{$}}
// CHECK: at o: run 0 kept
// CHECK: run 0 a@1x8: [e:8 o:8]{{$}}
// EXPAND-LABEL: chunk runs @consumer_side_enough_work
// EXPAND: expanded time 221000{{$}}
// EXPAND: expanded [p split(p)#0 e#0 split(p)#1 e#1 split(p)#2 e#2 split(p)#3 e#3 split(p)#4 e#4 split(p)#5 e#5 split(p)#6 e#6 split(p)#7 e#7 o#0 o#1 o#2 o#3 o#4 o#5 o#6 o#7 join(o) n]{{$}}
module @consumer_side_enough_work attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; op n seconds 100000 after o carries a@1x8"} {
}

// -----

// m hides half of e, so the stall is E = 41000, not a = 80000. Budgets are
// sized by the stall: 46857 at k = 8 and 54667 at k = 4 take o and n (60000),
// and only k = 2 (budget a) takes n2 as well. k = 8 and k = 4 both recover the
// whole stall (g = 41000), k = 2 recovers 40000; fewest items, then the
// smaller count, take k = 4 on o and n.
// CHECK-LABEL: chunk runs @partly_hidden
// CHECK: stall o on e: E 41000 dependencies 41000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 4 budget 54666.7 items [e o n] g 41000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 46857.1 items [e o n] g 41000{{$}}
// CHECK: at o: run 0 kept
// CHECK: run 0 a@1x8: [e:4 o:4 n:4]{{$}}
module @partly_hidden attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op m seconds 40000; op o seconds 30000 after e carries a@1x8; op n seconds 30000 after o carries a@1x8; op n2 seconds 30000 after n carries a@1x8"} {
}

// -----

// Five producer items of 6000 before e, with m hiding all but E = 21000 of
// it. At k = 8 the budget E k/(k-1) = 24000 stops the walk at u2, whose work
// crosses it; k = 4 (28000) reaches u1. Both recover the whole stall: the link
// ends e at 90000 when m does. Fewest items take k = 8 without u1.
// CHECK-LABEL: chunk runs @budget_stops_at_work
// CHECK: stall o on e: E 21000 dependencies 21000{{$}}
// CHECK: candidate at o: producer a@1x8 k 4 budget 28000 items [u1 u2 u3 u4 u5 e] g 21000{{$}}
// CHECK: candidate at o: producer a@1x8 k 8 budget 24000 items [u2 u3 u4 u5 e] g 21000{{$}}
// CHECK: at o: run 0 kept
// CHECK: run 0 a@1x8: [u2:8 u3:8 u4:8 u5:8 e:8]{{$}}
module @budget_stops_at_work attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op u1 seconds 6000 carries a@1x8; op u2 seconds 6000 after u1 carries a@1x8; op u3 seconds 6000 after u2 carries a@1x8; op u4 seconds 6000 after u3 carries a@1x8; op u5 seconds 6000 after u4 carries a@1x8; event e uses x:80000 latency 1000 after u5 carries a@1x8; op m seconds 60000; op o seconds 10000 after e"} {
}

// -----

// Producer work of three times a: one side hides at most (1 - 1/k) a, so the
// budget is a and p (80000) alone reaches it. At k = 8, g = 70000.
// CHECK-LABEL: chunk runs @one_sided_cap
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [p e] g 70000{{$}}
// CHECK: at o: run 0 kept
// CHECK: run 0 a@1x8: [p:8 e:8]{{$}}
module @one_sided_cap attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op q1 seconds 80000 carries a@1x8; op q2 seconds 80000 after q1 carries a@1x8; op p seconds 80000 after q2 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 10000 after e"} {
}

// -----

// Work on both sides hides the whole collective, latency included. At k = 8,
// p's chunks release e's from 2500, which arrive every 10000 from 13500; o's
// chunks of 12500 run from 20000 to 120000 against 201000: g = 81000 = L + a,
// above the one-sided cap of 70000 that the consumer side alone reaches.
// CHECK-LABEL: chunk runs @two_sided_hides_whole
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [p e] g 17500{{$}}
// CHECK: candidate at o: two-sided a@1x8 k 8 budget 92571.4 items [p e o] g 81000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 80000 items [e o] g 70000{{$}}
// CHECK: at o: run 0 kept
// CHECK: run 0 a@1x8: [p:8 e:8 o:8]{{$}}
module @two_sided_hides_whole attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; op z seconds 10000 after o"} {
}

// -----

// One large producer item (p, 60000) and small consumer items (10000 each).
// The two-sided walk takes the next item on the side with less work: after p
// and o, n1, n2 and n3, reaching 100000 past the budget of 92571 at k = 8,
// never q. It hides the whole collective, g = 81000, as does k = 4 with one
// item more.
// CHECK-LABEL: chunk runs @two_sided_grows_by_work
// CHECK: candidate at o: two-sided a@1x8 k 8 budget 92571.4 items [p e o n1 n2 n3] g 81000{{$}}
// CHECK: at o: run 0 kept
// CHECK: run 0 a@1x8: [p:8 e:8 o:8 n1:8 n2:8 n3:8]{{$}}
module @two_sided_grows_by_work attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op q seconds 60000 carries a@1x8; op p seconds 60000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 10000 after e carries a@1x8; op n1 seconds 10000 after o carries a@1x8; op n2 seconds 10000 after n1 carries a@1x8; op n3 seconds 10000 after n2 carries a@1x8; op n4 seconds 10000 after n3 carries a@1x8"} {
}

// -----

// A stage between two stalled collectives of one class: o's consumer run on
// e1 and z's producer run on e2 (each g = 70000 at k = 8) share o and merge
// into one run through both collectives.
// CHECK-LABEL: chunk runs @through_one_class
// CHECK: at o: run 0 kept
// CHECK: candidate at z: producer a@1x8 k 8 budget 80000 items [o e2] g 70000{{$}}
// CHECK: at z: merged into run 0
// CHECK: run 0 a@1x8: [e1:8 o:8 e2:8]{{$}}
module @through_one_class attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event e1 uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e1 carries a@1x8; event e2 uses y:80000 latency 1000 after o carries a@1x8; op z seconds 100000 after e2"} {
}

// -----

// The same stage between collectives of two classes: z's stall (91000) is
// served before o's (81000) and takes o along b (g = 78750 at k = 8). o's
// stall then finds its only item claimed by another class: no run.
// CHECK-LABEL: chunk runs @two_classes_larger_stall_first
// CHECK: candidate at z: producer b@1x8 k 8 budget 90000 items [o e2] g 78750{{$}}
// CHECK: at z: run 0 kept
// CHECK-NOT: remark: candidate at o
// CHECK: at o: no run
// CHECK: run 0 b@1x8: [o:8 e2:8]{{$}}
// CHECK-NOT: remark: run 1
module @two_classes_larger_stall_first attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event e1 uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e1 carries a@1x8,b@1x8; event e2 uses y:90000 latency 1000 after o carries b@1x8; op z seconds 100000 after e2"} {
}

// -----

// p's tile also feeds y, which doesn't carry the digit. y (finishing 40000
// before e) caps the gain at 40000, and chunking p makes y read a join of p.
// Free, the join delays nothing and the run takes the cap. Charged
// (split-join=pass), it takes 2 * 25e6 / 1000 = 50000: y finishes 50000
// later and sets o's start 10000 after the time without a run. g = -10000 at
// every k: no run.
// CHECK-LABEL: chunk runs @fan_out_reader_reads_join
// CHECK: stall o on e: E 101000 dependencies 40000 co-stall y{{$}}
// CHECK: candidate at o: producer a@1x8 k 8 budget 45714.3 items [p e] g 40000{{$}}
// CHECK: at o: run 0 kept
// PASS-LABEL: chunk runs @fan_out_reader_reads_join
// PASS: candidate at o: producer a@1x8 k 8 budget 45714.3 items [p e] g -10000{{$}}
// PASS: at o: no run
// PASS-NOT: remark: run 0
// PASS: remark: queries
module @fan_out_reader_reads_join attributes {distributed.test_chunk_runs = "launch 1000; memory 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 300000 out 25000000 carries a@1x8; event e uses x:100000 latency 1000 after p carries a@1x8; event y uses w:60000 latency 1000 after p; op o seconds 10000 after e,y"} {
}

// -----

// The same fan-out with y carrying the digit: y joins the run, so p needs no
// join, and both streams leave with p's chunks. At k = 8, e's last chunk
// arrives at 313500: g = 401000 - 313500 = 87500.
// CHECK-LABEL: chunk runs @fan_out_both_carry
// CHECK: candidate at o: producer a@1x8 k 8 budget 45714.3 items [p e y] g 87500{{$}}
// CHECK: at o: run 0 kept
// CHECK: run 0 a@1x8: [p:8 e:8 y:8]{{$}}
module @fan_out_both_carry attributes {distributed.test_chunk_runs = "launch 1000; memory 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 300000 out 25000000 carries a@1x8; event e uses x:100000 latency 1000 after p carries a@1x8; event y uses w:60000 latency 1000 after p carries a@1x8; op o seconds 10000 after e,y"} {
}

// -----

// A second input that finished before the operator before o: no co-stall, and
// the consumer side is scored as for one input (g = 70000 at k = 8).
// CHECK-LABEL: chunk runs @co_stall_early
// CHECK: stall o on e: E 81000 dependencies 81000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 80000 items [e o] g 70000{{$}}
// CHECK: run 0 a@1x8: [e:8 o:8]{{$}}
module @co_stall_early attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op s seconds 5000; event early uses w:2000 latency 1000 after s; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e,early carries a@1x8"} {
}

// -----

// A second late input that doesn't carry the digit: o's first chunk waits for
// it whole (81000), so a run recovers at most the gap to e (10000), at every
// k. The smallest count is taken.
// CHECK-LABEL: chunk runs @co_stall_caps_gain
// CHECK: stall o on e: E 71000 dependencies 10000 co-stall late{{$}}
// CHECK: candidate at o: consumer a@1x8 k 2 budget 20000 items [e o] g 10000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 11428.6 items [e o] g 10000{{$}}
// CHECK: run 0 a@1x8: [e:2 o:2]{{$}}
module @co_stall_caps_gain attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op s seconds 10000; event late uses w:60000 latency 1000 after s; op o seconds 100000 after e,late carries a@1x8"} {
}

// -----

// The same with the gap to e at 500, below the threshold: no stall to serve.
// CHECK-LABEL: chunk runs @co_stall_caps_gain_below_latency
// CHECK-NOT: remark: stall
// CHECK: queries 0
module @co_stall_caps_gain_below_latency attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op s seconds 10000; event late uses w:69500 latency 1000 after s; op o seconds 100000 after e,late carries a@1x8"} {
}

// -----

// A second late input that carries the digit joins the run (fan-in), read
// chunk by chunk by o: its chunks arrive every 7500 from 28500, so o's chunks
// run from 28500 to 128500 against 191000, g = 62500, beyond the gap of 10000
// the plain consumer side recovers.
// CHECK-LABEL: chunk runs @fan_in_both_carry
// CHECK: candidate at o: consumer a@1x8 k 8 budget 11428.6 items [e o] g 10000{{$}}
// CHECK: candidate at o: consumer fan-in a@1x8 k 8 budget 80000 items [e late o] g 62500{{$}}
// CHECK: run 0 a@1x8: [e:8 late:8 o:8]{{$}}
module @fan_in_both_carry attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op s seconds 10000; event late uses w:60000 latency 1000 after s carries a@1x8; op o seconds 100000 after e,late carries a@1x8"} {
}

// -----

// c_K = 22500 at K = 8 (an input every chunk reads whole): c(4) = 33571.4 and
// c(2) = 55714.3. At k = 8 o's chunks take 180000 in all and g = -10000;
// k = 2 (g = 28571.4) beats k = 4 (25714.3).
// CHECK-LABEL: chunk runs @weights_read_whole
// CHECK: candidate at o: consumer a@1x8 k 2 budget 80000 items [e o] g 28571.4{{$}}
// CHECK: candidate at o: consumer a@1x8 k 4 budget 80000 items [e o] g 25714.3{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 80000 items [e o] g -10000{{$}}
// CHECK: run 0 a@1x8: [e:2 o:2]{{$}}
module @weights_read_whole attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e chunk 22500 carries a@1x8; op n seconds 1000 after o"} {
}

// -----

// p is memory-bound (its 8e6 bytes fill 100 B/ns for its whole 80000) beside a
// link as fast as memory. Each of p's chunks after the first shares memory
// with the previous chunk's transfer and takes twice as long: the last chunk
// leaves at 150000 and arrives at 161000, when e did whole. g = 0 at every
// k, where the closed form without the floor gives 70000 at k = 8, and a
// gain of 0 takes no run.
// CHECK-LABEL: chunk runs @memory_floor_refuses
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [p e] g 0{{$}}
// CHECK: at o: no run
module @memory_floor_refuses attributes {distributed.test_chunk_runs = "launch 1000; memory 100 factor 1; link x 100 in-flight 2; op p seconds 80000 bytes 8000000 carries a@1x8; event e uses x:8000000 latency 1000 after p carries a@1x8; op o seconds 10000 after e"} {
}

// -----

// z reads p whole, so chunking p joins it: 1000 bytes more where 9500 of
// 10000 are held. The run (g = 70000) is refused.
// CHECK-LABEL: chunk runs @memory_held_refuses
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [p e] g 70000 refused by memory{{$}}
// CHECK: at o: no run
module @memory_held_refuses attributes {distributed.test_chunk_runs = "launch 1000; memory 1000 capacity 10000; link x 1 in-flight 2; op p seconds 80000 out 1000 held 9500 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 10000 after e; op z seconds 1000 after p"} {
}

// -----

// Two stalls of one class share o: o's consumer run at k = 8 (g = 70000), then
// z's producer run, which recovers z's whole stall of 51000 at k = 4 and 8 and
// so takes 4. They merge into one run, o keeping 8 chunks and e2 at 4.
// CHECK-LABEL: chunk runs @overlapping_runs_cap
// CHECK: at o: run 0 kept
// CHECK: candidate at z: producer a@1x8 k 4 budget 68000 items [o e2] g 51000{{$}}
// CHECK: at z: merged into run 0
// CHECK: run 0 a@1x8: [e1:8 o:8 e2:4]{{$}}
// EXPAND-LABEL: chunk runs @overlapping_runs_cap
// EXPAND: expanded [p split(p)#0 e1#0 split(p)#1 e1#1 split(p)#2 e1#2 split(p)#3 e1#3 split(p)#4 e1#4 split(p)#5 e1#5 split(p)#6 e1#6 split(p)#7 e1#7 o#0 o#1 e2#0 o#2 o#3 e2#1 o#4 o#5 e2#2 o#6 o#7 e2#3 m join(e2) z]{{$}}
module @overlapping_runs_cap attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event e1 uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e1 carries a@1x8; event e2 uses y:80000 latency 1000 after o carries a@1x8; op m seconds 30000; op z seconds 10000 after e2"} {
}

// -----

// The same with z's stall along another class b: its walk from q stops before
// o, which o's run of a holds, so o stays in one run.
// CHECK-LABEL: chunk runs @overlapping_runs_other_class
// CHECK: at o: run 0 kept
// CHECK: candidate at z: producer b@1x8 k 8 budget 58285.7 items [q e2] g 17500{{$}}
// CHECK: at z: run 1 kept
// CHECK: run 0 a@1x8: [e1:8 o:8]{{$}}
// CHECK: run 1 b@1x8: [q:8 e2:8]{{$}}
module @overlapping_runs_other_class attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event e1 uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e1 carries a@1x8,b@1x8; op q seconds 20000 after o carries b@1x8; event e2 uses y:80000 latency 1000 after q carries b@1x8; op m seconds 30000; op z seconds 10000 after e2"} {
}

// -----

// e finishes while m runs: no operator waits.
// CHECK-LABEL: chunk runs @no_stall
// CHECK-NOT: remark: stall
// CHECK-NOT: remark: run 0
// CHECK: queries 0
module @no_stall attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 carries a@1x8; event e uses x:8000 latency 1000 after p carries a@1x8; op m seconds 50000; op o seconds 10000 after e carries a@1x8"} {
}

// -----

// o waits 500, below the threshold of 1000.
// CHECK-LABEL: chunk runs @stall_below_latency
// CHECK-NOT: remark: stall
// CHECK-NOT: remark: run 0
// CHECK: queries 0
module @stall_below_latency attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 carries a@1x8; event e uses x:49500 latency 1000 after p carries a@1x8; op m seconds 50000; op o seconds 10000 after e carries a@1x8"} {
}

// -----

// A stall of 3000 beside chunks that each cost 20000 at k = 8 (about 8600 more
// than c1 / k): every count adds more than it hides.
// CHECK-LABEL: chunk runs @launch_exceeds_gain
// CHECK: stall o on e: E 3000 dependencies 3000{{$}}
// CHECK: at o: no run
// CHECK: queries 1{{$}}
module @launch_exceeds_gain attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op m seconds 78000; op o seconds 100000 after e chunk 20000 carries a@1x8"} {
}

// -----

// A run needs only a positive gain. o waits 1100 on e, of which 1000 is e's
// latency: no run can hide the latency, so g stays under L at every count,
// but p's chunks hide (1 - 1/k) of e's 100 of transfer, and the run is taken.
// Among the candidates within L of the best, the smallest count wins.
// CHECK-LABEL: chunk runs @run_below_latency
// CHECK: stall o on e: E 1100 dependencies 1100{{$}}
// CHECK: candidate at o: producer a@1x8 k 8 budget 100 items [p e] g 87.5{{$}}
// CHECK: run 0 a@1x8: [p:2 e:2]{{$}}
module @run_below_latency attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 carries a@1x8; event e uses x:100 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// k reads c, a collective o releases that doesn't carry the digit. Expanded,
// c would follow o's group, after k's chunks, so the consumer walk stops
// before k, though o (10000) leaves the budget unmet. g = 8750 at k = 8.
// CHECK-LABEL: chunk runs @consumer_walk_stops_at_released_collective
// CHECK: candidate at o: consumer a@1x8 k 8 budget 80000 items [e o] g 8750{{$}}
// CHECK: run 0 a@1x8: [e:8 o:8]{{$}}
module @consumer_walk_stops_at_released_collective attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 10000 after e carries a@1x8; event c uses w:5000 latency 1000 after o; op k seconds 100000 after o,c carries a@1x8"} {
}

// -----

// A producer walk takes q before s, which releases the collective c that q
// reads, so it stops before s though q and p (15000) leave the budget unmet.
// No candidate has s without c, and the expansion lays out c before q's
// chunks. g = (1 - 1/8) 15000 = 13125. The credit walk stops there too:
// (1 - 1/8) 15000 - 1000 = 12125.
// CHECK-LABEL: chunk runs @producer_walk_stops_at_released_collective
// CHECK-NOT: items [s
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [q p e] g 13125{{$}}
// CHECK-NOT: items [s
// CHECK: run 0 a@1x8: [q:8 p:8 e:8]{{$}}
// EXPAND-LABEL: chunk runs @producer_walk_stops_at_released_collective
// EXPAND: expanded [s c split(s)#0 q#0 p#0 e#0
// CREDIT-LABEL: chunk runs @producer_walk_stops_at_released_collective
// CREDIT: credit o on e: a@1x8 k 8 prefix [q p] 15000 suffix [] 0 exposure 81000 latency 1000 credit 12125{{$}}
module @producer_walk_stops_at_released_collective attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op s seconds 10000 carries a@1x8; event c uses w:5000 latency 1000 after s; op q seconds 10000 after s,c carries a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// The walk meets a held chain: h, supplied by z outside the run, is issued
// after s and read by q. Expanded with s in q's group, h would follow the
// group, after q's chunks, so the walk stops before s.
// CHECK-LABEL: chunk runs @producer_walk_stops_at_held_chain_issued_at_item
// CHECK-NOT: items [s
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [q p e] g 13125{{$}}
// CHECK-NOT: items [s
// CHECK: run 0 a@1x8: [q:8 p:8 e:8]{{$}}
// EXPAND-LABEL: chunk runs @producer_walk_stops_at_held_chain_issued_at_item
// EXPAND: expanded [z s h split(s)#0 q#0 p#0 e#0
module @producer_walk_stops_at_held_chain_issued_at_item attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op z seconds 1000; op s seconds 10000 carries a@1x8; event h uses w:5000 latency 1000 after z issue s; op q seconds 10000 after s,h carries a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// c, which s releases and q reads, carries the digit, so it could join the
// run at o. The producer walk still stops before s: s and c form another
// stage, which serves the stall of q on c (6000) instead. That stall's run
// [s c q] then merges into the run at o through q.
// CHECK-LABEL: chunk runs @producer_walk_stops_at_joinable_collective
// CHECK-NOT: at o: producer {{.*}} items [s
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [q p e] g 13125{{$}}
// CHECK-NOT: at o: producer {{.*}} items [s
// CHECK: at o: run 0 kept
// CHECK: candidate at q: two-sided a@1x8 k 2 budget 12000 items [s c q] g 6000{{$}}
// CHECK: at q: merged into run 0
// CHECK: run 0 a@1x8: [s:2 c:2 q:8 p:8 e:8]{{$}}
module @producer_walk_stops_at_joinable_collective attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op s seconds 10000 carries a@1x8; event c uses w:5000 latency 1000 after s carries a@1x8; op q seconds 10000 after s,c carries a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// A collective between two items that one releases and only kernels past
// the group read leaves the walk going: it takes s, and c, which carries
// the digit, joins the run as a fan-out reader. g = (1 - 1/8) 25000 = 21875.
// CHECK-LABEL: chunk runs @fan_out_chain_inside_group_joins
// CHECK: candidate at o: producer a@1x8 k 8 budget 28571.4 items [s c q p e] g 21875{{$}}
// CHECK: run 0 a@1x8: [s:8 c:8 q:8 p:8 e:8]{{$}}
// Expanded, each chunk of c follows the chunk of s it reads, and o and f read
// c's join.
// EXPAND-LABEL: chunk runs @fan_out_chain_inside_group_joins
// EXPAND: expanded [s#0 c#0 q#0 p#0 e#0 s#1 c#1 {{.*}} s#7 c#7 q#7 p#7 e#7 join(e) join(c) o f]{{$}}
module @fan_out_chain_inside_group_joins attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op s seconds 10000 carries a@1x8; event c uses w:70000 latency 1000 after s carries a@1x8; op q seconds 10000 after s carries a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e,c; op f seconds 1000 after c,o"} {
}

// -----

// The run at r takes q and o; the two-sided candidate at o (g = (1 - 1/8)
// 20000 = 17500) shares o with it. Merged, s, q and o form one group, which
// would lay out c, released by s, after q's chunks, so the merge is skipped
// and o keeps no run.
// CHECK-LABEL: chunk runs @merge_skipped_at_deferred_chain
// CHECK: at r: run 0 kept
// CHECK: candidate at o: two-sided a@1x8 k 8 budget 74285.7 items [s e1 o] g 17500{{$}}
// CHECK: at o: no run
// CHECK: run 0 a@1x8: [q:8 o:8 e3:8]{{$}}
// EXPAND-LABEL: chunk runs @merge_skipped_at_deferred_chain
// EXPAND: expanded [s c e1 q#0
module @merge_skipped_at_deferred_chain attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; link y 1 in-flight 2; op s seconds 10000 carries a@1x8; event c uses w:5000 latency 1000 after s; event e1 uses x:80000 latency 1000 after s carries a@1x8; op q seconds 10000 after c carries a@1x8; op o seconds 10000 after e1,q carries a@1x8; event e3 uses y:80000 latency 1000 after o carries a@1x8; op r seconds 100000 after e3"} {
}

// -----

// o reads e twice: one input, so no co-stall and no fan-in of e with itself.
// CHECK-LABEL: chunk runs @duplicate_input_read_once
// CHECK: stall o on e: E 81000 dependencies 81000{{$}}
// CHECK-NOT: fan-in
// CHECK: run 0 a@1x8: [e:8 o:8]{{$}}
module @duplicate_input_read_once attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e,e carries a@1x8; op n seconds 100000 after o"} {
}

// -----

// A unit's relayout writes a new tensor, so it reads the digit as a@1 and
// writes it as b@1, and the term after it reads b@1: the two-sided run goes
// through all three, each item with its own names. The times are those of
// @two_sided_hides_whole: g = 81000 at k = 8.
// CHECK-LABEL: chunk runs @unit_relayout_renames
// CHECK: candidate at o: two-sided a@1>b@1x8 k 8 budget 92571.4 items [p e o] g 81000{{$}}
// CHECK: run 0 a@1>b@1x8: [p:8(a@1x8) e:8 o:8(b@1x8)]{{$}}
module @unit_relayout_renames attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1>b@1x8; op o seconds 100000 after e carries b@1x8; op z seconds 10000 after o"} {
}

// -----

// o carries a digit of e's extent under another name, b@1, so the walk stops
// at e: only the producer side forms, with the times of
// @two_sided_hides_whole's (g = 17500), where matching by extent alone would
// take the two-sided run of g = 81000.
// CHECK-LABEL: chunk runs @no_run_names_differ
// CHECK-NOT: candidate at o: {{two-sided|consumer}}
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [p e] g 17500{{$}}
// CHECK-NOT: candidate at o: {{two-sided|consumer}}
// CHECK: run 0 a@1x8: [p:8 e:8]{{$}}
module @no_run_names_differ attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries b@1x8; op z seconds 10000 after o"} {
}

// -----

// A transpose between two transforms: p and e share a@1, e and o share b@1,
// as a 2-D DFT's row term, its relayout and its column term do. Each digit
// gives a one-sided candidate and neither a two-sided one; the consumer side
// along b (g = 70000) beats the producer side along a (g = 17500).
// CHECK-LABEL: chunk runs @transform_axis_alternates
// CHECK-NOT: two-sided
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [p e] g 17500{{$}}
// CHECK-NOT: two-sided
// CHECK: candidate at o: consumer b@1x8 k 8 budget 80000 items [e o] g 70000{{$}}
// CHECK-NOT: two-sided
// CHECK: run 0 b@1x8: [e:8 o:8]{{$}}
module @transform_axis_alternates attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8,b@1x8; op o seconds 100000 after e carries b@1x8; op z seconds 10000 after o"} {
}

// -----

// A unit's first term t1 reads its input's digit a@1 and writes it as u1@1;
// its last term t2 reads u2@1 and writes it to the output, which the bindings
// also name a@1. Nothing carries u1 to u2, so the consumer walk stops at t1,
// whose budget of 80000 t2 would otherwise fill. At k = 8, t1's chunks of 6250
// follow e's chunks arriving every 10000 from 21000: t1 ends at 97250 against
// 141000, g = 43750 (k = 4 gives 37500, k = 2 25000).
// CHECK-LABEL: chunk runs @boundary_name_twice
// CHECK: candidate at t1: consumer a@1x8 k 8 budget 80000 items [e t1] g 43750{{$}}
// CHECK: run 0 a@1x8: [e:8 t1:8(a@1>u1@1x8)]{{$}}
module @boundary_name_twice attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op t1 seconds 50000 after e carries a@1>u1@1x8; op t2 seconds 50000 after t1 carries u2@1>a@1x8; op z seconds 10000 after t2"} {
}

// -----

// o carries a@1 and b@1. Its run of a (g = 70000 at k = 8) takes it first;
// z's stall on e2 is along d@1, which q writes from o's b@1, so z's walk from
// q stops before o, which its run uses by another digit. The times are those
// of @overlapping_runs_other_class.
// CHECK-LABEL: chunk runs @merge_needs_same_digit
// CHECK: at o: run 0 kept
// CHECK: candidate at z: producer d@1x8 k 8 budget 58285.7 items [q e2] g 17500{{$}}
// CHECK: at z: run 1 kept
// CHECK: run 0 a@1x8: [e1:8 o:8]{{$}}
// CHECK: run 1 d@1x8: [q:8(b@1>d@1x8) e2:8]{{$}}
module @merge_needs_same_digit attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event e1 uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e1 carries a@1x8,b@1x8; op q seconds 20000 after o carries b@1>d@1x8; event e2 uses y:80000 latency 1000 after q carries d@1x8; op m seconds 30000; op z seconds 10000 after e2"} {
}

// -----

// The screen skips a stall whose collective is off the critical path: o
// waits on e, but z waits on h until long after, so the path runs through h
// and a run at o's stall would only move work z absorbs.
// SCREEN-LABEL: chunk runs @screen_not_critical
// SCREEN: stall o on e:
// SCREEN: screen o: off critical{{$}}
// SCREEN-NOT: candidate at o
// SCREEN-NOT: run 0
// SCREEN: queries 0{{$}}
module @screen_not_critical attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op s seconds 1000; event h uses w:400000 latency 1000 after s; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; op z seconds 10000 after o,h"} {
}

// -----

// Stalls are served largest first until those left sum below 0.5% of the
// time. T is 1.215e6, so the share is 6075: o's stall (81000) is
// served, and once it is, q's and r's (2000 each, 4000 together) are left.
// SCREEN-LABEL: chunk runs @screen_coverage
// SCREEN-DAG: screen o: served{{$}}
// SCREEN-DAG: screen q: below coverage{{$}}
// SCREEN-DAG: screen r: below coverage{{$}}
// SCREEN: at o: run 0 kept
// SCREEN-NOT: at q:
// SCREEN-NOT: at r:
module @screen_coverage attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; event f uses x:1000 latency 1000 after o carries a@1x8; op q seconds 10000 after f carries a@1x8; event g uses x:1000 latency 1000 after q carries a@1x8; op r seconds 10000 after g carries a@1x8; op z seconds 1000000 after r"} {
}

// -----

// There is no cap on how many stalls are served: six stalls of 2000 each
// against a share of 410 are all served, the last one too.
// SCREEN-LABEL: chunk runs @screen_no_count_cap
// SCREEN: screen o1: served{{$}}
// SCREEN: screen o2: served{{$}}
// SCREEN: screen o3: served{{$}}
// SCREEN: screen o4: served{{$}}
// SCREEN: screen o5: served{{$}}
// SCREEN: screen o6: served{{$}}
// SCREEN-DAG: at o1:
// SCREEN-DAG: at o6:
module @screen_no_count_cap attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 carries a@1x8; event e1 uses x:1000 latency 1000 after p carries a@1x8; op o1 seconds 10000 after e1 carries a@1x8; event e2 uses x:1000 latency 1000 after o1 carries a@1x8; op o2 seconds 10000 after e2 carries a@1x8; event e3 uses x:1000 latency 1000 after o2 carries a@1x8; op o3 seconds 10000 after e3 carries a@1x8; event e4 uses x:1000 latency 1000 after o3 carries a@1x8; op o4 seconds 10000 after e4 carries a@1x8; event e5 uses x:1000 latency 1000 after o4 carries a@1x8; op o5 seconds 10000 after e5 carries a@1x8; event e6 uses x:1000 latency 1000 after o5 carries a@1x8; op o6 seconds 10000 after e6 carries a@1x8"} {
}

// -----

// A stall is served only when its E' exceeds what the cheapest run there
// could cost. o waits 2500 on e, above the stall threshold of 1000, but every
// run there costs more: in 2 chunks p adds 2 c(2) - c1 = 4285.7 (c1 10000,
// c_8 5000) and o adds 20000 (c1 100000, c_8 30000), so the least, a
// producer-side run with no split or join, costs 4285.7.
// SCREEN-LABEL: chunk runs @screen_insignificant_stall
// SCREEN: stall o on e: E 2500 dependencies 2500{{$}}
// SCREEN: screen o: insignificant{{$}}
// SCREEN-NOT: candidate at o
// SCREEN-NOT: run 0
// SCREEN: queries
module @screen_insignificant_stall attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 chunk 5000 carries a@1x8; event e uses x:1500 latency 1000 after p carries a@1x8; op o seconds 100000 chunk 30000 after e carries a@1x8"} {
}

// -----

// As @screen_insignificant_stall with o waiting 5000 on e: E' exceeds the
// least run's cost, 4285.7, so the stall is served, though the launch
// latency is not part of that cost and no candidate gains.
// SCREEN-LABEL: chunk runs @screen_served_above_least_overhead
// SCREEN: stall o on e: E 5000 dependencies 5000{{$}}
// SCREEN: screen o: served{{$}}
module @screen_served_above_least_overhead attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 chunk 5000 carries a@1x8; event e uses x:4000 latency 1000 after p carries a@1x8; op o seconds 100000 chunk 30000 after e carries a@1x8"} {
}

// -----

// A stall recovers at most its chain's own time; time the chain spends
// queued behind another collective is not recoverable. With one collective
// in flight on x, e waits behind h (issued at 1000, done at 202000) and
// finishes at 204500, so o waits E = 193500 from p's finish at 11000; e's own
// time is L + a = 2500, its wait on dependencies, and the other 191000 its
// wait on resources behind h. z reads h about 102500 after h finishes, at
// least the schedule's hold margin of h's own time (half of 201000), so h had
// the slack a schedule holds a chain for: left to schedule.
// With @screen_insignificant_stall's prices the cheapest run costs 5285.7,
// above 2500, and 2500 is above the coverage share of 1572.5 (T = 314500).
// CHECK-LABEL: chunk runs @stall_capped_by_own_chain
// CHECK: stall o on e: E 193500 dependencies 2500 resources 191000 behind h (left to schedule){{$}}
// SCREEN-LABEL: chunk runs @stall_capped_by_own_chain
// SCREEN: stall o on e: E 193500 dependencies 2500 resources 191000 behind h (left to schedule){{$}}
// SCREEN: screen o: insignificant{{$}}
// SCREEN-NOT: candidate at o
// SCREEN-NOT: run 0
// SCREEN: queries
module @stall_capped_by_own_chain attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; op s seconds 1000; event h uses x:200000 latency 1000 after s; op p seconds 10000 chunk 5000 carries a@1x8; event e uses x:1500 latency 1000 after p carries a@1x8; op o seconds 100000 chunk 30000 after e carries a@1x8; op z seconds 10000 after o,h"} {
}

// -----

// The cap is the own time of every step of the chain: e1 and e2 both queue
// behind h, e1 finishing at 204500 and e2 at 208000, so E = 197000 and the
// cap is 2500 (e1) + 3500 (e2) = 6000, and the wait on resources behind h
// the remaining 191000. As in @stall_capped_by_own_chain, h had slack.
// CHECK-LABEL: chunk runs @stall_capped_by_own_chain_two_steps
// CHECK: stall o on e2: E 197000 dependencies 6000 resources 191000 behind h (left to schedule){{$}}
module @stall_capped_by_own_chain_two_steps attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; op s seconds 1000; event h uses x:200000 latency 1000 after s; op p seconds 10000 carries a@1x8; event e1 uses x:1500 latency 1000 after p carries a@1x8; event e2 uses x:2500 latency 1000 after e1 carries a@1x8; op o seconds 100000 after e2 carries a@1x8; op z seconds 10000 after o,h"} {
}

// -----

// A stall is the wait the simulation measures, which can be less than the
// collective's time: e moves for 81000, but q, which doesn't read it, runs for
// 80500 meanwhile, so o starts 500 after q, below the threshold, and no stall
// is found.
// CHECK-LABEL: chunk runs @hidden_collective_not_stall
// CHECK: time 191000{{$}}
// CHECK-NOT: stall o
// CHECK: queries 0{{$}}
module @hidden_collective_not_stall attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op q seconds 80500 carries a@1x8; op o seconds 100000 after e,q carries a@1x8"} {
}

// -----

// A schedule's held chain (an issue point on its head) had slack, so its stall is not served.
// CHECK-LABEL: chunk runs @held_chain_not_a_stall
// CHECK: time 192000{{$}}
// CHECK-NOT: stall o
// CHECK: queries 0{{$}}
module @held_chain_not_a_stall attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 carries a@1x8; op q seconds 1000; event e uses x:80000 latency 1000 after p issue q carries a@1x8; op o seconds 100000 after e carries a@1x8"} {
}

// -----

// Expansion keeps a held chain's issue point: h is released when z finishes at 155000, not at r's finish, so f waits for it until 305000.
// EXPAND-LABEL: chunk runs @expansion_keeps_issue_point
// EXPAND: expanded time 306000{{$}}
// EXPAND: expanded [r q p split(p)#0 e#0 split(p)#1 e#1 z h o#0 o#1 join(o) f]{{$}}
module @expansion_keeps_issue_point attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op r seconds 10000 carries a@1x8; op q seconds 90000 after r carries a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op z seconds 50000; event h uses y:150000 latency 0 after r issue z; op o seconds 100000 after e carries a@1x8; op f seconds 1000 after h,o"} {
}

// -----

// A held chain issued after a chunked kernel goes after its last chunk: h is released when o#7 finishes at 113250, so f waits for it until 263250.
// EXPAND-LABEL: chunk runs @issue_point_on_a_chunked_kernel
// EXPAND: expanded time 264250{{$}}
// EXPAND: expanded [s p#0 e#0 p#1 e#1 p#2 e#2 p#3 e#3 p#4 e#4 p#5 e#5 p#6 e#6 p#7 e#7 o#0 o#1 o#2 o#3 o#4 o#5 o#6 o#7 join(o) h n f]{{$}}
module @issue_point_on_a_chunked_kernel attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op s seconds 1000; op p seconds 10000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; event h uses y:150000 latency 0 after s issue o; op n seconds 100000 after o carries a@1x8; op f seconds 1000 after h,n"} {
}

// -----

// A held chain between two kernels of one chunked group, issued after the first, follows the group: h goes after q#7, which finishes at 134750.
// EXPAND-LABEL: chunk runs @held_chain_inside_a_group
// EXPAND: expanded time 285750{{$}}
// EXPAND: expanded [s q#0 p#0 e#0 q#1 p#1 e#1 q#2 p#2 e#2 q#3 p#3 e#3 q#4 p#4 e#4 q#5 p#5 e#5 q#6 p#6 e#6 q#7 p#7 e#7 h join(e) o f]{{$}}
module @held_chain_inside_a_group attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op s seconds 1000; op q seconds 90000 carries a@1x8; event h uses y:150000 latency 0 after s issue q; op p seconds 50000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 1000 after e carries a@1x8; op f seconds 1000 after h,o"} {
}

// -----

// Stall credits (lns::stallCredits): what a run at a stalled chain could hide,
// max(0, min(E', (1 - 1/K) (P_prefix + P_suffix)) - L), with each side walked
// to E' K/(K-1). Here L = 1000 and a chain alone takes 81000.

// A prefix alone: o carries no digit, so only the producer side counts. The
// walk takes p, q and r (55000 in all, under the cap of 92571) and ends at
// the list's start: 7/8 * 55000 - 1000 = 47125.
// CREDIT-LABEL: chunk runs @credit_prefix_only
// CREDIT: credit o on e: a@1x8 k 8 prefix [r q p] 55000 suffix [] 0 exposure 81000 latency 1000 credit 47125{{$}}
// CREDIT: credit counters unlinked 0 work 0 shared 0 credit 0{{$}}
module @credit_prefix_only attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op r seconds 10000 carries a@1x8; op q seconds 40000 after r carries a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// Both sides: p (20000) and o (100000, crossing the cap alone, so z is never
// reached) hide 7/8 * 120000 = 105000, capped at the exposure of 81000:
// 81000 - 1000 = 80000.
// CREDIT-LABEL: chunk runs @credit_two_sided_capped_by_exposure
// CREDIT: credit o on e: a@1x8 k 8 prefix [p] 20000 suffix [o] 100000 exposure 81000 latency 1000 credit 80000{{$}}
module @credit_two_sided_capped_by_exposure attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; op z seconds 10000 after o carries a@1x8"} {
}

// -----

// Too little work: p hides 7/8 * 1000 = 875, under L, so the chain has no
// credit.
// CREDIT-LABEL: chunk runs @no_credit_below_latency
// CREDIT-NOT: credit o on
// CREDIT: credit counters unlinked 0 work 0 shared 0 credit 0{{$}}
module @no_credit_below_latency attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 1000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// The sides share their items: z reads the prefix's p, not o, yet continues
// p's digit, so the suffix takes it after o. The suffix (10000) has less work
// than the prefix (20000), so it grows first: 7/8 * 90000 - 1000 = 77750.
// CREDIT-LABEL: chunk runs @credit_shares_items_across_sides
// CREDIT: credit o on e: a@1x8 k 8 prefix [p] 20000 suffix [o z] 70000 exposure 81000 latency 1000 credit 77750{{$}}
// CREDIT: credit counters unlinked 0 work 0 shared 0 credit 0{{$}}
module @credit_shares_items_across_sides attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 10000 after e carries a@1x8; op z seconds 60000 after p carries a@1x8"} {
}

// -----

// A refusal at the largest count doesn't stop a credit's walk, as reading it
// takes a chunk price query: q is taken though its base case refuses a@1x8
// at 8 (planning's run stops at p). 7/8 * 95000 caps at 81000: 80000.
// CREDIT-LABEL: chunk runs @credit_ignores_refusal_at_count
// CREDIT: credit o on e: a@1x8 k 8 prefix [q p] 95000 suffix [] 0 exposure 81000 latency 1000 credit 80000{{$}}
module @credit_ignores_refusal_at_count attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op r seconds 10000 carries a@1x8; op q seconds 90000 after r carries a@1x8 refused a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// p reads r, whose digit b@1x8 has another name than p's a@1x8, so no digit
// of r continues p's and the prefix ends at p: 7/8 * 10000 - 1000 = 7750. r
// is linked to p, so the walk's stop is not unlinked.
// CREDIT-LABEL: chunk runs @credit_stops_at_unnamed_digit
// CREDIT: credit o on e: a@1x8 k 8 prefix [p] 10000 suffix [] 0 exposure 81000 latency 1000 credit 7750{{$}}
// CREDIT: credit counters unlinked 0 work 0 shared 0 credit 0{{$}}
module @credit_stops_at_unnamed_digit attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op r seconds 40000 carries b@1x8; op p seconds 10000 after r carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// A schedule's held chain has no stall, so no credit.
// CREDIT-LABEL: chunk runs @no_credit_held_chain
// CREDIT-NOT: credit o on
// CREDIT: credit counters unlinked 0 work 0 shared 0 credit 0{{$}}
module @no_credit_held_chain attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 carries a@1x8; op q seconds 1000; event e uses x:80000 latency 1000 after p issue q carries a@1x8; op o seconds 100000 after e carries a@1x8"} {
}

// -----

// A held co-stall: late is issued after s2 and finishes at 82000, after t0 =
// 21000, so e's exposure is the 9000 after it, and late, though it carries the
// digit, is credited nothing. e's suffix o hides 87500: 9000 - 1000 = 8000.
// CREDIT-LABEL: chunk runs @credit_held_co_stall_bounds
// CREDIT: credit o on e: a@1x8 k 8 prefix [] 0 suffix [o] 100000 exposure 9000 latency 1000 credit 8000{{$}}
// CREDIT-NOT: credit o on late
module @credit_held_co_stall_bounds attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op s seconds 10000; op s2 seconds 1000; event late uses w:60000 latency 1000 after s issue s2 carries a@1x8; op o seconds 100000 after e,late carries a@1x8"} {
}

// -----

// K is the largest count the digit allows: a@1x4 allows 4, so p's 20000
// hides 3/4 of it, 15000 - 1000 = 14000 (16500 at 8).
// CREDIT-LABEL: chunk runs @credit_takes_largest_count
// CREDIT: credit o on e: a@1x4 k 4 prefix [p] 20000 suffix [] 0 exposure 81000 latency 1000 credit 14000{{$}}
module @credit_takes_largest_count attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x4; event e uses x:80000 latency 1000 after p carries a@1x4; op o seconds 100000 after e"} {
}

// -----

// A scheduled list: f was placed before the supplier p and g between p and o.
// g runs beside e already (t0 = 65000, E' = 76000) and is on neither side;
// f has no link to p, so the prefix ends at p, never reaching q, and the
// stop is unlinked (f carries a digit of extent 8; its 20000 is lost). The
// suffix takes o and n: 7/8 * 70000 - 1000 = 60250.
// CREDIT-LABEL: chunk runs @credit_stops_at_schedule_filler
// CREDIT: credit o on e: a@1x8 k 8 prefix [p] 10000 suffix [o n] 60000 exposure 76000 latency 1000 credit 60250{{$}}
// CREDIT: credit counters unlinked 1 work 20000 shared 0 credit 0{{$}}
module @credit_stops_at_schedule_filler attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op q seconds 30000 carries a@1x8; op f seconds 20000 carries c@1x8; op p seconds 10000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op g seconds 5000 carries a@1x8; op o seconds 20000 after e carries a@1x8; op n seconds 40000 after o carries a@1x8"} {
}

// -----

// p supplies e1 and e2, whose readers both stall: both prefixes take p and q
// (50000, hiding 43750). o1's credit is 42750; o2's exposure is 39000 (t0 =
// 132000, e2 finishing at 171000), so 38000. The pair shares p and q, and the
// smaller credit, 38000, is what they may count twice.
// CREDIT-LABEL: chunk runs @credit_shared_supplier_counted
// CREDIT: credit o1 on e1: a@1x8 k 8 prefix [q p] 50000 suffix [] 0 exposure 81000 latency 1000 credit 42750{{$}}
// CREDIT: credit o2 on e2: a@1x8 k 8 prefix [q p] 50000 suffix [] 0 exposure 39000 latency 1000 credit 38000{{$}}
// CREDIT: credit counters unlinked 0 work 0 shared 1 credit 38000{{$}}
module @credit_shared_supplier_counted attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op q seconds 10000 carries a@1x8; op p seconds 40000 after q carries a@1x8; event e1 uses x:80000 latency 1000 after p carries a@1x8; event e2 uses y:120000 latency 1000 after p carries a@1x8; op o1 seconds 1000 after e1; op o2 seconds 1000 after e2"} {
}

// -----

// Fan-in: late can join a run at o, so each chain is credited at its own
// exposure. t0 = 20000; e is exposed for the 10000 after late, late for
// min(61000, 81000 - 20000) = 61000. Both suffixes take o (hiding 87500):
// e 9000, late 60000, the pair sharing o.
// CREDIT-LABEL: chunk runs @credit_fan_in_both_chains
// CREDIT: credit o on e: a@1x8 k 8 prefix [] 0 suffix [o] 100000 exposure 10000 latency 1000 credit 9000{{$}}
// CREDIT: credit o on late: a@1x8 k 8 prefix [] 0 suffix [o] 100000 exposure 61000 latency 1000 credit 60000{{$}}
// CREDIT: credit counters unlinked 0 work 0 shared 1 credit 9000{{$}}
module @credit_fan_in_both_chains attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op s seconds 10000; event late uses w:60000 latency 1000 after s carries a@1x8; op o seconds 100000 after e,late carries a@1x8"} {
}

// -----

// The expanded list reports what each event waited behind (collapseTimes).
// h, issued first, holds x; e's chunks queue behind h and then behind each
// other (two in flight), so e's last chunk waited only on a sibling. The
// chain of sibling holds leads back to h, which e reports.
// EXPAND-LABEL: chunk runs @expanded_behind_outside_holder
// EXPAND: expanded [p h s split(s)#0 e#0 split(s)#1 e#1 split(s)#2 e#2 split(s)#3 e#3 r#0 r#1 r#2 r#3 z]{{$}}
// EXPAND: expanded behind e h{{$}}
module @expanded_behind_outside_holder attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x4; event h uses x:100000 latency 1000 after p carries a@1x4; op s seconds 5000 carries a@1x4; event e uses x:10000 latency 1000 after s carries a@1x4; op r seconds 30000 after e carries a@1x4; op z seconds 10 after h"} {
}

// -----

// A holder that is a chunk names its event. e's four chunks of 20000 bytes
// are issued from about 10000, two in flight at 0.5 B/ns each, so the last
// two are still queued when f is issued after q (about 30000); f queues
// behind the last of them and reports e.
// EXPAND-LABEL: chunk runs @expanded_behind_chunk_of_other_event
// EXPAND: expanded [p split(p)#0 e#0 split(p)#1 e#1 split(p)#2 e#2 split(p)#3 e#3 q f o#0 o#1 o#2 o#3 join(o) n]{{$}}
// EXPAND: expanded behind f e{{$}}
module @expanded_behind_chunk_of_other_event attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op q seconds 20000; event f uses x:10000 latency 1000 after q; op o seconds 100000 after e carries a@1x8; op n seconds 100000 after o carries a@1x8"} {
}

// -----

// Chunks that queue only behind sibling chunks leave their event with no
// holder: e alone uses x.
// EXPAND-LABEL: chunk runs @negative_expanded_chunks_behind_siblings_only
// EXPAND: expanded [p split(p)#0 e#0 {{.*}} e#7 o#0
// EXPAND-NOT: expanded behind
module @negative_expanded_chunks_behind_siblings_only attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; op n seconds 100000 after o carries a@1x8"} {
}

// -----

// A stall's wait splits at its link holder. Links of 1 B/ns, 2 in flight:
// h moves 21000..121000 and e, released at s's finish (25000), queues behind
// it and finishes at 131000, so r waits E = 106000. e's own time (L + a =
// 11000) is its wait on dependencies; the other 95000 is its wait on
// resources behind h. z reads h at r's finish (161000), 40000 after h
// finishes, less than the schedule's hold margin of h's own time (half of
// 101000): unread.
// h is in flight on x through the window, so the candidates' chunks queue
// behind it as e did. At k = 4 the consumer's chunks of e move from 121000,
// one each 2500, and r's chunks of 7500 run from 123500 to 153500: g = 7500,
// (1 - 1/4) of e's own transfer, not the 102500 of e alone on x. The
// producer side moves e's chunks no earlier than h lets them: g of at most 0.
// CHECK-LABEL: chunk runs @queued_behind_holder
// EXPAND-LABEL: chunk runs @queued_behind_holder
// CHECK: stall r on e: E 106000 dependencies 11000 resources 95000 behind h (unread){{$}}
// CHECK: candidate at r: producer a@1x4 k 4 budget 10000 items [s e] g {{0|-.*}}{{$}}
// CHECK: candidate at r: consumer a@1x4 k 4 budget 10000 items [e r] g 7500{{$}}
// CHECK: run 0 a@1x4: [e:4 r:4]{{$}}
// EXPAND: expanded time 153510{{$}}
module @queued_behind_holder attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x4; event h uses x:100000 latency 1000 after p carries a@1x4; op s seconds 5000 carries a@1x4; event e uses x:10000 latency 1000 after s carries a@1x4; op r seconds 30000 after e carries a@1x4; op z seconds 10 after h"} {
}

// -----

// r reads the holder too, as a co-stall whose digit continues into r's. The
// wait on dependencies is e's finish after h's (10000); the wait on
// resources leaves h's finish out of the bound, as e waited behind h:
// 106000 - 11000 = 95000.
// CHECK-LABEL: chunk runs @read_holder
// CHECK: stall r on e: E 106000 dependencies 10000 resources 95000 behind h (read, joins) co-stall h{{$}}
module @read_holder attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x4; event h uses x:100000 latency 1000 after p carries a@1x4; op s seconds 5000 carries a@1x4; event e uses x:10000 latency 1000 after s carries a@1x4; op r seconds 30000 after e,h carries a@1x4"} {
}

// -----

// As @read_holder, with h carrying a digit r doesn't continue: read apart.
// CHECK-LABEL: chunk runs @read_holder_other_digit
// CHECK: stall r on e: E 106000 dependencies 10000 resources 95000 behind h (read, apart) co-stall h{{$}}
module @read_holder_other_digit attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries b@1x4; event h uses x:100000 latency 1000 after p carries b@1x4; op s seconds 5000 carries a@1x4; event e uses x:10000 latency 1000 after s carries a@1x4; op r seconds 30000 after e,h carries a@1x4"} {
}

// -----

// As @queued_behind_holder, with h supplied by nothing: released at time 0,
// it moves 1000..101000, e finishes at 111000 and r waits 86000, of which
// 75000 on resources.
// CHECK-LABEL: chunk runs @holder_at_time_zero
// CHECK: stall r on e: E 86000 dependencies 11000 resources 75000 behind h (at time zero){{$}}
module @holder_at_time_zero attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x4; event h uses x:100000 latency 1000 carries a@1x4; op s seconds 5000 carries a@1x4; event e uses x:10000 latency 1000 after s carries a@1x4; op r seconds 30000 after e carries a@1x4; op z seconds 10 after h"} {
}

// -----

// As @queued_behind_holder, with h issued after q, as a schedule holds a
// chain: q runs before p, so every time is 1000 later and E is unchanged.
// CHECK-LABEL: chunk runs @holder_held_by_schedule
// CHECK: stall r on e: E 106000 dependencies 11000 resources 95000 behind h (held by schedule){{$}}
module @holder_held_by_schedule attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op q seconds 1000; op p seconds 20000 carries a@1x4; event h uses x:100000 latency 1000 after p issue q carries a@1x4; op s seconds 5000 carries a@1x4; event e uses x:10000 latency 1000 after s carries a@1x4; op r seconds 30000 after e carries a@1x4; op z seconds 10 after h"} {
}

// -----

// As @queued_behind_holder, with w running before z: z reads h at 461000,
// 340000 after h finishes, more than the schedule's hold margin of h's own
// time: h had slack.
// CHECK-LABEL: chunk runs @holder_with_slack
// CHECK: stall r on e: E 106000 dependencies 11000 resources 95000 behind h (left to schedule){{$}}
module @holder_with_slack attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x4; event h uses x:100000 latency 1000 after p carries a@1x4; op s seconds 5000 carries a@1x4; event e uses x:10000 latency 1000 after s carries a@1x4; op r seconds 30000 after e carries a@1x4; op w seconds 300000; op z seconds 10 after h"} {
}

// -----

// As @queued_behind_holder, with no reader of h: its slack is unbounded.
// CHECK-LABEL: chunk runs @holder_never_read
// CHECK: stall r on e: E 106000 dependencies 11000 resources 95000 behind h (left to schedule){{$}}
module @holder_never_read attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x4; event h uses x:100000 latency 1000 after p carries a@1x4; op s seconds 5000 carries a@1x4; event e uses x:10000 latency 1000 after s carries a@1x4; op r seconds 30000 after e carries a@1x4"} {
}

// -----

// The holder is found along hold edges. One in flight per link: h holds x
// over 1000..102000; f1 queues behind it (102000..113000), then f2 holds y
// over 113000..214000; e, released at 122000, queues behind f2 and finishes
// at 225000. e waited behind f2, whose chain waited behind h, whose chain
// didn't wait: two hold edges. r waits 225000 - 122010 = 102990, 91990 of
// it on resources. z reads h 20000 after it finishes: unread. Under
// hold-edges=2 the walk ends at h with no edge left, so it isn't capped.
// CHECK-LABEL: chunk runs @holder_two_deep
// CHECK: stall r on e: E 102990 dependencies 11000 resources 91990 behind h (unread) hold edges 2{{$}}
// CAPPED-LABEL: chunk runs @holder_two_deep
// CAPPED: stall r on e: E 102990 dependencies 11000 resources 91990 behind h (unread) hold edges 2{{$}}
module @holder_two_deep attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; link y 1 in-flight 1; op p seconds 1000; event h uses x:100000 latency 1000 after p; op q seconds 1000; event f1 uses x:10000 latency 1000 after q; event f2 uses y:100000 latency 1000 after f1; op s seconds 120000; event e uses y:10000 latency 1000 after s carries a@1x4; op z seconds 10 after h; op r seconds 30000 after e carries a@1x4; op n seconds 10 after f2"} {
}

// -----

// As @holder_two_deep, with r also reading f2, the chain the walk passes
// through on its way to h. e waited behind f2, so f2's finish (214000) is
// part of r's wait on resources, not a bound on it: W stays 102990 and the
// wait on resources 91990, as with r reading e alone.
// CHECK-LABEL: chunk runs @holder_two_deep_reads_middle
// CHECK: stall r on e: E 102990 dependencies 11000 resources 91990 behind h (unread) hold edges 2 co-stall f2{{$}}
module @holder_two_deep_reads_middle attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; link y 1 in-flight 1; op p seconds 1000; event h uses x:100000 latency 1000 after p; op q seconds 1000; event f1 uses x:10000 latency 1000 after q; event f2 uses y:100000 latency 1000 after f1; op s seconds 120000; event e uses y:10000 latency 1000 after s carries a@1x4; op z seconds 10 after h; op r seconds 30000 after e,f2 carries a@1x4; op n seconds 10 after f2"} {
}

// -----

// Three hold edges: e queues on w behind g2, g1 on y behind f2, f1 on x
// behind h. r waits from s2's finish (229000) to e's (337000). Under
// hold-edges=2 the walk stops at f2, whose chain still waited: capped. The
// holders' reader z comes after r, so each had slack.
// CHECK-LABEL: chunk runs @hold_walk_capped
// CHECK: stall r on e: E 108000 dependencies 11000 resources 97000 behind h (left to schedule) hold edges 3{{$}}
// CAPPED-LABEL: chunk runs @hold_walk_capped
// CAPPED: stall r on e: E 108000 dependencies 11000 resources 97000 behind f2 (left to schedule) hold edges 2 capped{{$}}
module @hold_walk_capped attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; link y 1 in-flight 1; link w 1 in-flight 1; op p seconds 1000; event h uses x:100000 latency 1000 after p; op q seconds 1000; event f1 uses x:10000 latency 1000 after q; event f2 uses y:100000 latency 1000 after f1; op s1 seconds 117000; event g1 uses y:10000 latency 1000 after s1; event g2 uses w:100000 latency 1000 after g1; op s2 seconds 110000; event e uses w:10000 latency 1000 after s2 carries a@1x4; op r seconds 30000 after e carries a@1x4; op z seconds 10 after h,f2,g2"} {
}

// -----

// W is bounded by the stalled kernel's other inputs: as @queued_behind_holder,
// with r also reading y, which moves on link w until 71000. e finishes at
// 131000, so W = 131000 - 71000 = 60000 and the wait on resources is 60000 -
// 11000 = 49000, where a bound of t0 alone would give 95000.
// CHECK-LABEL: chunk runs @other_input_bounds
// CHECK: stall r on e: E 106000 dependencies 11000 resources 49000 behind h (unread) co-stall y{{$}}
module @other_input_bounds attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 20000 carries a@1x4; event h uses x:100000 latency 1000 after p carries a@1x4; event y uses w:50000 latency 1000 after p; op s seconds 5000 carries a@1x4; event e uses x:10000 latency 1000 after s carries a@1x4; op r seconds 30000 after e,y carries a@1x4; op z seconds 10 after h"} {
}

// -----

// The walk starts from the latest step of the stalled chain that waited. One
// in flight per link: e1 queues on x behind h1 (done at 52000) and finishes
// at 63000; e2 queues on y behind h2 (done at 103000) and finishes at 114000.
// r waits from s's finish (4000): E = 110000, of which the chain's own time
// is 22000. The holder is h2, behind which e2 waited; e1 waited behind h1.
// CHECK-LABEL: chunk runs @latest_step
// CHECK: stall r on e2: E 110000 dependencies 22000 resources 88000 behind h2 (unread){{$}}
module @latest_step attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; link y 1 in-flight 1; op p seconds 1000; event h1 uses x:50000 latency 1000 after p; op q seconds 1000; event h2 uses y:100000 latency 1000 after q; op s seconds 2000 carries a@1x4; event e1 uses x:10000 latency 1000 after s carries a@1x4; event e2 uses y:10000 latency 1000 after e1 carries a@1x4; op r seconds 30000 after e2 carries a@1x4; op z seconds 10 after h1,h2"} {
}

// -----

// A collective in flight on another link holds nothing of e's: the stall
// has no wait on resources.
// CHECK-LABEL: chunk runs @negative_no_queue_no_part
// CHECK: stall r on e: E 11000 dependencies 11000{{$}}
module @negative_no_queue_no_part attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; link w 1 in-flight 1; op p seconds 20000; event h uses w:100000 latency 1000 after p; op s seconds 5000 carries a@1x4; event e uses x:10000 latency 1000 after s carries a@1x4; op r seconds 30000 after e carries a@1x4; op z seconds 10 after h"} {
}

// -----

// The walk never names the stalled chain as its own holder. One in flight on
// x: e1 holds it until 52000, h queues behind e1 until 103000, and e2 behind
// h until 114000. From h the hold edge leads back to e1, the head of the
// stalled chain, so the walk stops at h. z reads h 41000 after it finishes,
// more than the schedule's hold margin of h's own time (half of 51000).
// CHECK-LABEL: chunk runs @negative_holder_in_own_chain
// CHECK: stall r on e2: E 111000 dependencies 62000 resources 49000 behind h (left to schedule){{$}}
module @negative_holder_in_own_chain attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; op p seconds 1000 carries a@1x4; event e1 uses x:50000 latency 1000 after p carries a@1x4; op q seconds 2000; event h uses x:50000 latency 1000 after q; event e2 uses x:10000 latency 1000 after e1 carries a@1x4; op r seconds 30000 after e2 carries a@1x4; op z seconds 10 after h"} {
}

// -----

// A digit's counts are the prefix products of its primes, smallest first,
// within max-chunks: 3 offers 3, 15 offers 3 (3 x 5 is past 8), and 11
// offers none, so o3's stall has no candidate. Each consumer run hides
// (1 - 1/3) a = 53333.3.
// CHECK-LABEL: chunk runs @counts_odd_digit
// CHECK-NOT: candidate at o1: {{.*}} k 2
// CHECK: candidate at o1: consumer a@1x3 k 3 budget 80000 items [e1 o1] g 53333.3{{$}}
// CHECK: candidate at o2: consumer b@1x15 k 3 budget 80000 items [e2 o2] g 53333.3{{$}}
// CHECK-NOT: candidate at o2: {{.*}} k 5
// CHECK: at o2: run 1 kept
// CHECK-NOT: candidate at o3
// CHECK: at o3: no run
// CHECK: run 0 a@1x3: [e1:3 o1:3]{{$}}
// CHECK: run 1 b@1x15: [e2:3 o2:3]{{$}}
module @counts_odd_digit attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; link w 1 in-flight 2; op p1 seconds 10000; event e1 uses x:80000 latency 1000 after p1 carries a@1x3; op o1 seconds 100000 after e1 carries a@1x3; op p2 seconds 10000 after o1; event e2 uses y:80000 latency 1000 after p2 carries b@1x15; op o2 seconds 100000 after e2 carries b@1x15; op p3 seconds 10000 after o2; event e3 uses w:80000 latency 1000 after p3 carries c@1x11; op o3 seconds 100000 after e3 carries c@1x11"} {
}

// -----

// 6 (2 x 3) offers 2 and 6; 12 (2 x 2 x 3) offers 2 and 4, never 3 or 6. The
// consumer runs hide (1 - 1/k) a: 40000 at 2, 60000 at 4, 66666.7 at 6.
// CHECK-LABEL: chunk runs @counts_mixed_digit
// CHECK: candidate at o1: consumer a@1x6 k 2 budget 80000 items [e1 o1] g 40000{{$}}
// CHECK-NOT: candidate at o1: {{.*}} k {{3|4}}
// CHECK: candidate at o1: consumer a@1x6 k 6 budget 80000 items [e1 o1] g 66666.7{{$}}
// CHECK: candidate at o2: consumer b@1x12 k 2 budget 80000 items [e2 o2] g 40000{{$}}
// CHECK-NOT: candidate at o2: {{.*}} k 3
// CHECK: candidate at o2: consumer b@1x12 k 4 budget 80000 items [e2 o2] g 60000{{$}}
// CHECK-NOT: candidate at o2: {{.*}} k {{6|8}}
// CHECK: at o2: run 1 kept
// CHECK: run 0 a@1x6: [e1:6 o1:6]{{$}}
// CHECK: run 1 b@1x12: [e2:4 o2:4]{{$}}
module @counts_mixed_digit attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p1 seconds 10000; event e1 uses x:80000 latency 1000 after p1 carries a@1x6; op o1 seconds 100000 after e1 carries a@1x6; op p2 seconds 10000 after o1; event e2 uses y:80000 latency 1000 after p2 carries b@1x12; op o2 seconds 100000 after e2 carries b@1x12"} {
}

// -----

// Two stalls of a@1x6 share o. m hides part of e1, so o's stall is 31000,
// which k = 2 recovers whole: the run takes the smaller count. z's stall of
// 26000 behind m2 needs k = 6 (2 hides at most a / 2 = 20000), and merges in
// at 6: the run's chunk digits become 2 x 3, with e1 at the prefix 2. In the
// expansion o's chunks 0 to 2 read e1's chunk 0 (done at 51000) and run from
// m's end at 60000 to 110000, while e1's chunk 1 lands at 91000 for chunks 3
// to 5 (to 160000). e2's last chunk is done at 167666.7, and z runs after m2,
// from 175000 to 185000.
// CHECK-LABEL: chunk runs @merge_longer_prefix_mixed
// CHECK: at o: run 0 kept
// CHECK: candidate at z: producer a@1x6 k 6 budget 31200 items [o e2] g 26000{{$}}
// CHECK: at z: merged into run 0
// CHECK: run 0 a@1x6: [e1:2 o:6 e2:6]{{$}}
// EXPAND-LABEL: chunk runs @merge_longer_prefix_mixed
// EXPAND: expanded time 185000{{$}}
// EXPAND: expanded [p split(p)#0 e1#0 split(p)#1 e1#1 m o#0 e2#0 o#1 e2#1 o#2 e2#2 o#3 e2#3 o#4 e2#4 o#5 e2#5 m2 join(e2) z]{{$}}
module @merge_longer_prefix_mixed attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event e1 uses x:80000 latency 1000 after p carries a@1x6; op m seconds 50000; op o seconds 100000 after e1 carries a@1x6; event e2 uses y:40000 latency 1000 after o carries a@1x6; op m2 seconds 15000; op z seconds 10000 after e2"} {
}

// -----

// The least cost of a run is read at the digit's smallest count: a@1x3 runs
// only in 3, where p (c1 10000, c_3 5000) adds 3 x 5000 - 10000 = 5000, so
// the least cost exceeds E' = 4500. In 2 chunks p would add only
// 2 c(2) - c1 = 2500 and the stall would pass.
// SCREEN-LABEL: chunk runs @least_cost_at_smallest_count
// SCREEN: stall o on e: E 4500 dependencies 4500{{$}}
// SCREEN: screen o: insignificant{{$}}
// SCREEN-NOT: run 0
// SCREEN: queries
module @least_cost_at_smallest_count attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 chunk 5000 carries a@1x3; event e uses x:3500 latency 1000 after p carries a@1x3; op o seconds 100000 after e"} {
}

// -----

// K is the largest count a@1x6 allows, 6: p's 20000 hides 5/6 of it,
// 16666.7 - 1000 = 15666.7.
// CREDIT-LABEL: chunk runs @credit_at_count_6
// CREDIT: credit o on e: a@1x6 k 6 prefix [p] 20000 suffix [] 0 exposure 81000 latency 1000 credit 15666.7{{$}}
module @credit_at_count_6 attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x6; event e uses x:80000 latency 1000 after p carries a@1x6; op o seconds 100000 after e"} {
}

// -----

// A run's chunks take the places of a collective outside the run, and the
// part of its delay beyond its chain's slack comes off g. c, released at c1's
// finish (31500) onto an idle x, moves 32500..37500. The producer run at k = 8
// releases e's chunks from 11000, one each 10000, so c finds both places of x
// taken, follows e's chunk 2 and finishes at 47000, 9500 late; e's chunks 3
// to 7 then follow c, 5000 later each, so o starts at 97000 against 162000.
// Nothing reads c's chain, whose last step c2 finishes at 168500, so its
// slack runs to the program's end at 172010: 3510. g = 65000 - (9500 - 3510)
// = 59010.
// CHECK-LABEL: chunk runs @neighbour_delayed_by_chunks
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [p e] g 59010{{$}}
// CHECK: run 0 a@1x8: [p:8 e:8]{{$}}
module @neighbour_delayed_by_chunks attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op s seconds 1000; event c1 uses y:29500 latency 1000 after s; event c uses x:5000 latency 1000 after c1; event c2 uses y:130000 latency 1000 after c; op p seconds 80000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 10000 after e; op z seconds 10 after o"} {
}

// -----

// As @neighbour_delayed_by_chunks, with z, now 1000 long, reading c2: the
// chain's slack runs to z's start at 172000, 3500, not to the program's end
// at 173000. g = 65000 - (9500 - 3500) = 59000.
// CHECK-LABEL: chunk runs @neighbour_delayed_read_within_slack
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [p e] g 59000{{$}}
module @neighbour_delayed_read_within_slack attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op s seconds 1000; event c1 uses y:29500 latency 1000 after s; event c uses x:5000 latency 1000 after c1; event c2 uses y:130000 latency 1000 after c; op p seconds 80000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 10000 after e; op z seconds 1000 after o,c2"} {
}

// -----

// A delayed chain read long after it finishes is charged nothing. At k = 8
// the producer side's chunks delay h, which c releases, by 20250 on x. n,
// the only reader of h, starts at 192000, so h's slack is far above the
// delay, and the two-sided run's g is its time alone, 78750, above the
// consumer-only run's 70000.
// CHECK-LABEL: chunk runs @delayed_chain_with_slack
// CHECK: candidate at o: two-sided a@1x8 k 8 budget 92571.4 items [p e o] g 78750{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 80000 items [e o] g 70000{{$}}
// CHECK: run 0 a@1x8: [p:8 e:8 o:8]{{$}}
module @delayed_chain_with_slack attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; link y 1 in-flight 1; op a seconds 1000; event c uses y:2000 latency 1000 after a; event h uses x:2000 latency 1000 after c; op p seconds 10000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; op n seconds 10 after h"} {
}

// -----

// An outside collective is never admitted before its frozen admission. f,
// released at s's finish, needs w too, which hw holds until 202000, so f
// was admitted then, and e queued behind it on x. f is in flight on x during
// the window, but enters the streams at 202000, after the run's chunks, which
// move from 12000 as e alone on x would: every candidate's g is as without f.
// Admitted at its release, f would hold x from 2000.
// CHECK-LABEL: chunk runs @outside_never_earlier
// CHECK: candidate at o: consumer a@1x8 k 2 budget 80000 items [e o] g 281000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 4 budget 80000 items [e o] g 301000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 80000 items [e o] g 311000{{$}}
module @outside_never_earlier attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 1; op s seconds 1000; event hw uses w:200000 latency 1000 after s; event f uses x:50000,w:1000 latency 1000 after s; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 150000 after e carries a@1x8; op z seconds 10 after o,f,hw"} {
}

// -----

// A collective on a link the run doesn't use stays out of the streams. y
// moves on w only; q, which releases it, runs 2000 late in the windows with
// p's chunks (8 x 1500 against 10000), but y's delay is not the run's, so
// every candidate's g is as without y. y finishes after o, so it has no
// slack and any delay charged to it would show in g.
// CHECK-LABEL: chunk runs @negative_no_holder_same_scores
// CHECK: candidate at o: producer a@1x8 k 2 budget 80000 items [p e] g 4857.14{{$}}
// CHECK: candidate at o: two-sided a@1x8 k 2 budget 152000 items [p e o] g 44857.1{{$}}
// CHECK: candidate at o: consumer a@1x8 k 2 budget 80000 items [e o] g 40000{{$}}
// CHECK: candidate at o: producer a@1x8 k 4 budget 80000 items [p e] g 7285.71{{$}}
// CHECK: candidate at o: two-sided a@1x8 k 4 budget 101333 items [p e o] g 67285.7{{$}}
// CHECK: candidate at o: consumer a@1x8 k 4 budget 80000 items [e o] g 60000{{$}}
// CHECK: candidate at o: producer a@1x8 k 8 budget 80000 items [p e] g 8500{{$}}
// CHECK: candidate at o: two-sided a@1x8 k 8 budget 86857.1 items [p e o] g 74000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 80000 items [e o] g 70000{{$}}
module @negative_no_holder_same_scores attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 10000 chunk 1500 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op q seconds 5000; event y uses w:180000 latency 1000 after q; op o seconds 100000 after e carries a@1x8; op z seconds 10 after o,y"} {
}

// -----

// A candidate whose window spans more than window-events (2 here) list
// events has no g: the producer and two-sided windows run from p to o (3),
// the consumer's from e to o (2), which is scored and taken.
// WINDOW-LABEL: chunk runs @window_capped
// WINDOW: candidate at o: producer a@1x8 k 2 budget 80000 items [p e] window capped{{$}}
// WINDOW: candidate at o: two-sided a@1x8 k 2 budget 162000 items [p e o] window capped{{$}}
// WINDOW: candidate at o: consumer a@1x8 k 2 budget 80000 items [e o] g 40000{{$}}
// WINDOW: run 0 a@1x8: [e:8 o:8]{{$}}
module @window_capped attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 20000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; op z seconds 10000 after o"} {
}

// -----

// Transfers released together go in the window's layout order. k releases e
// and f at 10000; e comes first in the list, so its chunks take x first, as
// e took it whole in the rollout, and f, behind them, finishes at 91000 as
// it did there. At k = 4 o's chunks run 21000..81000: g = 30000.
// CHECK-LABEL: chunk runs @release_tie_in_layout_order
// CHECK: candidate at o: consumer a@1x4 k 4 budget 40000 items [e o] g 30000{{$}}
// CHECK: run 0 a@1x4: [e:4 o:4]{{$}}
module @release_tie_in_layout_order attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op k seconds 10000; event e uses x:40000 latency 1000 after k carries a@1x4; event f uses x:40000 latency 1000 after k; op o seconds 60000 after e carries a@1x4; op z seconds 10 after o,f"} {
}

// -----

// A held chain issued at a run item follows the group in the layout, so at
// k = 4 e's last chunk, released with f at p's last chunk (21000), goes
// ahead of f, and o's last chunk ends at 81000: g = 72000. f then finishes
// 29000 past its rollout finish, which its slack absorbs: z, its only
// reader, starts at 153000, 101000 after f finished in the rollout.
// CHECK-LABEL: chunk runs @issue_point_after_group
// CHECK: candidate at o: two-sided a@1x4 k 4 budget 54666.7 items [p e o] g 72000{{$}}
module @issue_point_after_group attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; op q seconds 1000; op p seconds 20000 carries a@1x4; event f uses x:30000 latency 1000 after q issue p; event e uses x:40000 latency 1000 after p carries a@1x4; op o seconds 60000 after e carries a@1x4; op z seconds 10 after o,f"} {
}

// -----

// A program input's chunks are released at 0, so the span starts there. h
// moves 1000..101000, before the device is free at m's finish (104000), and
// e's chunks queue behind it. At k = 2 they move 101000..111000 and r's
// chunks run 106000..136000: g = 5000; at k = 4 r runs from 104000 to
// 134000: g = 7000.
// CHECK-LABEL: chunk runs @span_from_program_input
// CHECK: candidate at r: consumer a@1x4 k 2 budget 10000 items [e r] g 5000{{$}}
// CHECK: candidate at r: consumer a@1x4 k 4 budget 9333.33 items [e r] g 7000{{$}}
// CHECK: run 0 a@1x4: [e:4 r:4]{{$}}
module @span_from_program_input attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; event h uses x:100000 latency 1000 carries a@1x4; op m seconds 104000; event e uses x:10000 latency 1000 carries a@1x4; op r seconds 30000 after e carries a@1x4; op z seconds 10 after h"} {
}
