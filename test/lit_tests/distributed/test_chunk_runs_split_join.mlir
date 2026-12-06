// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs="screen=true split-join=free" 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs="screen=true split-join=pass" 2>&1 >/dev/null | FileCheck %s --check-prefix=PASS
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs="model=true split-join=free" 2>&1 >/dev/null | FileCheck %s --check-prefix=MODEL
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs="model=true split-join=pass" 2>&1 >/dev/null | FileCheck %s --check-prefix=MODEL-PASS
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs="expand=true split-join=free" 2>&1 >/dev/null | FileCheck %s --check-prefix=EXPAND
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs="expand=true split-join=pass" 2>&1 >/dev/null | FileCheck %s --check-prefix=EXPAND-PASS

// How a chunk run's splits and joins are priced: one memory pass each
// (2 bytes / M) by default, or free under split-join=free, the same in the
// planner's score, the stall screen, the model's drop rule and the expanded
// list. Unless a case says otherwise: memory of 100 B/ns with no event
// traffic, links of 1 B/ns with 2 in flight, L = 1000. Plain: p 0..40000,
// e 40000..81000, o waits E = 41000.

// The shape of GraphCast small's stalls: every candidate splits or joins a
// tile of 2 MB (p) or 2.2 MB (e), passes of 40000 and 44000. Free, they hide
// the wait as if the tiles had no bytes: the producer side at k = 8 (35000),
// the two-sided run (41000, whose join of e for z lies past its window) and
// the consumer side (35000). Charged:
// - producer: o reads e's join, 44000 on the device before o: 35000 - 44000;
// - two-sided: the join of e for z comes off g whole: 41000 - 44000;
// - consumer: p's split runs 40000..80000 ahead of o's chunks, only its first
//   6000 hidden by e's first chunk, and the join of e comes off whole:
//   121000 - (80000 + 40000) - 44000.
// CHECK-LABEL: chunk runs @join_free_takes_run
// CHECK: screen o: served
// CHECK: candidate at o: producer a@1x8 k 8 budget 40000 items [p e] g 35000{{$}}
// CHECK: candidate at o: two-sided a@1x8 k 8 budget 46857.1 items [p e o] g 41000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 40000 items [e o] g 35000{{$}}
// CHECK: at o: run 0 kept
// PASS-LABEL: chunk runs @join_free_takes_run
// PASS: screen o: served
// PASS: candidate at o: producer a@1x8 k 8 budget 40000 items [p e] g -9000{{$}}
// PASS: candidate at o: two-sided a@1x8 k 8 budget 46857.1 items [p e o] g -3000{{$}}
// PASS: candidate at o: consumer a@1x8 k 8 budget 40000 items [e o] g -43000{{$}}
// PASS: at o: no run
module @join_free_takes_run attributes {distributed.test_chunk_runs = "launch 1000; memory 100 factor 0; link x 1 in-flight 2; op p seconds 40000 out 2000000 carries a@1x8; event e uses x:40000 latency 1000 after p out 2200000 carries a@1x8; op o seconds 40000 after e carries a@1x8; op z seconds 1000 after e"} {
}

// -----

// p carries no digit, so the only shape is the consumer side, which splits
// p's tile of 2.5 MB for e. The screen's least cost is L, free, or
// L + 50000 > E' = 41000 charged.
// CHECK-LABEL: chunk runs @split_free_serves_stall
// CHECK: screen o: served
// CHECK: at o: run 0 kept
// PASS-LABEL: chunk runs @split_free_serves_stall
// PASS: screen o: insignificant
// PASS-NOT: remark: candidate
// PASS: remark: queries
module @split_free_serves_stall attributes {distributed.test_chunk_runs = "launch 1000; memory 100 factor 0; link x 1 in-flight 2; op p seconds 40000 out 2500000; event e uses x:40000 latency 1000 after p carries a@1x8; op o seconds 40000 after e carries a@1x8; op z seconds 1000 after o"} {
}

// -----

// o carries no digit, so only the producer side runs, and z reads p whole:
// a join of p's 1.8 MB tile (36000) after p's last chunk. Charged, 6000 of it
// hides under e's last chunk, so g = 35000 - 30000 = 5000 >= L and the
// planner keeps the run, but its credit falls short of L plus the run's
// overhead, which counts the whole join: the model drops it. Free, the
// credit of 35000 needs only L, so the planner and the model agree.
// CHECK-LABEL: chunk runs @model_keeps_free_join_run
// PASS-LABEL: chunk runs @model_keeps_free_join_run
// MODEL-LABEL: chunk runs @model_keeps_free_join_run
// MODEL: candidate at o: producer a@1x8 k 8 budget 40000 items [p e] g 35000{{$}}
// MODEL: at o: run 0 kept
// MODEL-NOT: remark: dropped run
// MODEL: estimate
// MODEL-PASS-LABEL: chunk runs @model_keeps_free_join_run
// MODEL-PASS: candidate at o: producer a@1x8 k 8 budget 40000 items [p e] g 5000{{$}}
// MODEL-PASS: at o: run 0 kept
// MODEL-PASS: dropped run 0
module @model_keeps_free_join_run attributes {distributed.test_chunk_runs = "launch 1000; memory 100 factor 0; link x 1 in-flight 2; op p seconds 40000 out 1800000 carries a@1x8; event e uses x:40000 latency 1000 after p carries a@1x8; op o seconds 40000 after e; op z seconds 1000 after p"} {
}

// -----

// A consumer run at k = 8 that splits p's tile of 100 KB for e and joins o's
// for z: passes of 2000 each when charged. The expanded list keeps both in
// its order either way. Charged, the split's first chunk (250) delays e's
// first chunk and so every later step, and the join (2000) runs between o's
// last chunk and z: the expanded time is 2250 more than free.
// MODEL-LABEL: chunk runs @expanded_split_join_take_no_time
// MODEL-PASS-LABEL: chunk runs @expanded_split_join_take_no_time
// EXPAND-LABEL: chunk runs @expanded_split_join_take_no_time
// EXPAND: expanded time 87000{{$}}
// EXPAND: expanded [p split(p)#0 e#0 split(p)#1 e#1 {{.*}} o#7 join(o) z]
// EXPAND-PASS-LABEL: chunk runs @expanded_split_join_take_no_time
// EXPAND-PASS: expanded time 89250{{$}}
// EXPAND-PASS: expanded [p split(p)#0 e#0 split(p)#1 e#1 {{.*}} o#7 join(o) z]
module @expanded_split_join_take_no_time attributes {distributed.test_chunk_runs = "launch 1000; memory 100 factor 0; link x 1 in-flight 2; op p seconds 40000 out 100000; event e uses x:40000 latency 1000 after p carries a@1x8; op o seconds 40000 after e out 100000 carries a@1x8; op z seconds 1000 after o"} {
}

// -----

// Free splits hold their tile: splitting p's 1000 bytes for e, where
// 9500 of 10000 are held, refuses every candidate under either setting.
// CHECK-LABEL: chunk runs @negative_memory_check_counts_free_bytes
// CHECK: candidate at o: consumer a@1x8 k 8 budget 40000 items [e o] g {{[0-9.]+}} refused by memory{{$}}
// CHECK: at o: no run
// PASS-LABEL: chunk runs @negative_memory_check_counts_free_bytes
// PASS: candidate at o: consumer a@1x8 k 8 budget 40000 items [e o] g {{[0-9.]+}} refused by memory{{$}}
// PASS: at o: no run
module @negative_memory_check_counts_free_bytes attributes {distributed.test_chunk_runs = "launch 1000; memory 100 factor 0 capacity 10000; link x 1 in-flight 2; op p seconds 40000 out 1000; event e uses x:40000 latency 1000 after p held 9500 carries a@1x8; op o seconds 40000 after e carries a@1x8"} {
}
