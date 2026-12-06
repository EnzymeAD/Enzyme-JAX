// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=model=true 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs="model=true judge=true memory-passes=1" 2>&1 >/dev/null | FileCheck %s --check-prefix=JUDGE
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs="model=true credits=true" 2>&1 >/dev/null | FileCheck %s --check-prefix=CREDIT

// The estimate of a plan's time with chunk runs (ChunkModel.h): the
// critical-path model with and without the runs, M(runs) and M(no runs),
// against the rollout of the runs expanded. Unless a case says otherwise:
// links of 1 B/ns with 2 collectives in flight, memory unbounded and events
// drawing none of it, so the model and the rollout time alike.

// A producer-side run, as test_chunk_runs.mlir's
// @producer_side_small_supplier: o starts 70000 earlier, so M(runs) and the
// expanded rollout both take 286000 - 70000.
// CHECK-LABEL: chunk runs @model_pair_producer
// CHECK: run 0 a@1x8: [q:8 p:8 e:8]{{$}}
// CHECK: model without 286000 with 216000 passes [216000]{{$}}
// CHECK: estimate 216000{{$}}
// CHECK: expanded 216000 error {{.*}} model gap {{-?0$}}
module @model_pair_producer attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op r seconds 10000 carries a@1x8; op q seconds 90000 after r carries a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// A consumer-side run, as @consumer_side_enough_work: o ends 70000 earlier.
// CHECK-LABEL: chunk runs @model_pair_consumer
// CHECK: run 0 a@1x8: [e:8 o:8]{{$}}
// CHECK: model without 291000 with 221000 passes [221000]{{$}}
// CHECK: expanded 221000 error {{.*}} model gap {{-?0$}}
module @model_pair_consumer attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; op n seconds 100000 after o carries a@1x8"} {
}

// -----

// A two-step chain on two links, chunked from its producer to its reader in
// 4: p's chunks of 15000 release e1's and e2's chunks of 1000 + 10000 each, so
// e2's last chunk lands at 82000 and o's chunks of 25000 run from 60000 to
// 160000, against 242000 whole. Judged, o's stall of 82000 is gone: its first
// chunk starts as p's last ends.
// CHECK-LABEL: chunk runs @model_two_step_chain
// CHECK: run 0 a@1x8: [p:4 e1:4 e2:4 o:4]{{$}}
// CHECK: model without 242000 with 160000 passes [160000]{{$}}
// CHECK: expanded 160000 error {{.*}} model gap {{-?0$}}
// JUDGE-LABEL: chunk runs @model_two_step_chain
// JUDGE: judged 160000 runs 1{{$}}
// JUDGE: judged largest stall 0{{$}}
module @model_two_step_chain attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 60000 carries a@1x8; event e1 uses x:40000 latency 1000 after p carries a@1x8; event e2 uses y:40000 latency 1000 after e1 carries a@1x8; op o seconds 100000 after e2 carries a@1x8"} {
}

// -----

// Two collectives of p on one link, both read by o, chunked in 2 together.
// Each chunk of y waits on the link behind the chunk of e released with it:
// e#0 moves 51000-81000, y#0 81000-101000, e#1 101000-131000 and y#1
// 131000-151000, so o's chunks of 50000 end at 151000 and 201000.
// CHECK-LABEL: chunk runs @model_shared_link_fan_out
// CHECK: run 0 a@1x8: [p:2 e:2 y:2 o:2]{{$}}
// CHECK: model without 301000 with 201000 passes [201000]{{$}}
// CHECK: expanded 201000 error {{.*}} model gap {{-?0$}}
module @model_shared_link_fan_out attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 100000 carries a@1x8; event e uses x:60000 latency 1000 after p carries a@1x8; event y uses x:40000 latency 1000 after p carries a@1x8; op o seconds 100000 after e,y carries a@1x8"} {
}

// -----

// The memory floor on the measured case: a memory-bound kernel beside a GiB
// on a 1024 B/ns link, chunked in 8, memory 3000 B/ns shared with events at 2
// bytes per byte moved. Each of p's chunks after the first gets what the
// transfer leaves of memory, 952 B/ns, while it moves, so the model without
// memory passes gives L + (B + f V (1 - 1/k)) / M + a / k = 2195077 against
// the rollout's 2195080, where p's flop-bound twin below takes 1568728.
// CHECK-LABEL: chunk runs @floor_memory_bound_fast_link
// CHECK: run 0 a@1x8: [p:8 e:8]{{$}}
// CHECK: model rho 0.682667 memory passes on
// CHECK: plain model without 2.48623e+06 with 2.19{{[4-6][0-9]*}}e+06{{$}}
// CHECK: expanded 2.19508e+06 error
module @floor_memory_bound_fast_link attributes {distributed.test_chunk_runs = "launch 6000; memory 3000 factor 2; link x 1024 in-flight 2; op p seconds 1431655 bytes 4294967296 carries a@1x8; event e uses x:1073741824 latency 6000 after p carries a@1x8; op z seconds 1 after e"} {
}

// -----

// The same kernel bound by flops: the floor never binds.
// CHECK-LABEL: chunk runs @floor_flop_bound_fast_link
// CHECK: plain model without 2.48623e+06 with 1.56873e+06{{$}}
// CHECK: expanded 1.56873e+06 error {{.*}} model gap {{-?0$}}
module @floor_flop_bound_fast_link attributes {distributed.test_chunk_runs = "launch 6000; memory 3000 factor 2; link x 1024 in-flight 2; op p seconds 1431655 carries a@1x8; event e uses x:1073741824 latency 6000 after p carries a@1x8; op z seconds 1 after e"} {
}

// -----

// On a 50 B/ns link the transfer draws 100 B/ns of memory, so the
// memory-bound kernel keeps its pace: the run takes p's first chunk, L and
// the whole transfer, 178957 + 6000 + 21474836 + 1, as its flop-bound twin
// below does.
// CHECK-LABEL: chunk runs @floor_memory_bound_slow_link
// CHECK: model rho 0.0333333 memory passes off
// CHECK: plain model without 2.29125e+07 with 2.16598e+07{{$}}
// CHECK: expanded 2.16598e+07 error {{.*}} model gap {{-?0$}}
module @floor_memory_bound_slow_link attributes {distributed.test_chunk_runs = "launch 6000; memory 3000 factor 2; link x 50 in-flight 2; op p seconds 1431655 bytes 4294967296 carries a@1x8; event e uses x:1073741824 latency 6000 after p carries a@1x8; op z seconds 1 after e"} {
}

// -----

// The flop-bound twin on the 50 B/ns link: the same run and time as above.
// CHECK-LABEL: chunk runs @floor_flop_bound_slow_link
// CHECK: plain model without 2.29125e+07 with 2.16598e+07{{$}}
module @floor_flop_bound_slow_link attributes {distributed.test_chunk_runs = "launch 6000; memory 3000 factor 2; link x 50 in-flight 2; op p seconds 1431655 carries a@1x8; event e uses x:1073741824 latency 6000 after p carries a@1x8; op z seconds 1 after e"} {
}

// -----

// The memory passes at rho = 1. A memory-bound kernel w outside the run and
// e's transfer each fill memory alone, so they share it while both run, and
// in the rollout o is held only 12000 past w. The model without memory
// passes times both at full pace, sees o wait 200000 on e, and credits the
// consumer-side run with all of it: its estimate is far below the rollout of
// the expanded run. The memory passes take the sharing up, on both sides of
// the difference.
// CHECK-LABEL: chunk runs @memory_passes_fast_link
// CHECK: run 0 a@1x8: [e:2 o:2]{{$}}
// CHECK: model rho 1 memory passes on
// CHECK: expanded {{[0-9.e+]+}} error {{-?[01]\.[0-9]+}}% plain error {{-?([5-9]|[1-9][0-9])\.[0-9]+}}% model gap
module @memory_passes_fast_link attributes {distributed.test_chunk_runs = "launch 6000; memory 3000 factor 2; link x 1500 in-flight 2; op p seconds 10000; event e uses x:600000000 latency 6000 after p carries a@1x8; op w seconds 200000 bytes 600000000; op o seconds 400000 after e carries a@1x8; op z seconds 1 after o"} {
}

// -----

// The same program on a 200 B/ns link: rho = 0.133 is below 0.15, so no
// memory pass runs and the model is the plain one.
// CHECK-LABEL: chunk runs @memory_passes_below_rho
// CHECK: model rho 0.133333 memory passes off
// CHECK: model without [[WITHOUT:[0-9.e+]+]] with [[WITH:[0-9.e+]+]] passes {{\[}}[[WITH]]{{\]$}}
// CHECK: plain model without [[WITHOUT]] with [[WITH]]{{$}}
module @memory_passes_below_rho attributes {distributed.test_chunk_runs = "launch 6000; memory 3000 factor 2; link x 200 in-flight 2; op p seconds 10000; event e uses x:80000000 latency 6000 after p carries a@1x8; op w seconds 200000 bytes 600000000; op o seconds 400000 after e carries a@1x8; op z seconds 1 after o"} {
}

// -----

// The measured case whose memory passes cycle without damping: the run's
// consumer item o is memory-bound, so its chunks and e's chunk transfers
// share memory. Taken undamped, the shares of one pass reverse those of the
// pass before, and M(runs) alternates between two times. Damped, the passes
// stop before the limit of 12, once one moves the time by less than 0.1%,
// with the estimate within 1% of the expanded rollout.
// CHECK-LABEL: chunk runs @memory_passes_damped_settle
// CHECK: model rho 1 memory passes on
// CHECK: model without {{[0-9.e+]+}} with {{[0-9.e+]+}} passes {{\[([0-9.e+]+ ){1,10}[0-9.e+]+\]$}}
// CHECK: expanded {{[0-9.e+]+}} error {{-?0\.[0-9]+}}% plain error
module @memory_passes_damped_settle attributes {distributed.test_chunk_runs = "launch 6000; memory 3000 factor 2; link x 1500 in-flight 2; op p seconds 10000; event e uses x:600000000 latency 6000 after p carries a@1x8; op o seconds 400000 bytes 1200000000 after e carries a@1x8; op z seconds 1 after o"} {
}

// -----

// A later operator waiting on an unmoved collective absorbs the gain: the run
// at o's stall moves o 70000 earlier, but z waits for h until 402000 either
// way, so M(runs) is M(no runs), the estimate is not below the simulated time
// and the plan keeps no runs.
// CHECK-LABEL: chunk runs @not_on_critical_path
// CHECK: at o: run 0 kept
// CHECK: model without 412000 with 412000 passes
// CHECK-NOT: dropped run
// CHECK: estimate keeps no runs
module @not_on_critical_path attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op s seconds 1000; event h uses w:400000 latency 1000 after s; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e chunk 13000 carries a@1x8; op z seconds 10000 after o,h"} {
}

// -----

// The two models' passes taken in step. On @memory_passes_damped_settle's
// timeline M(no runs) moves no transfer beside o and settles at once (its
// third take equals its second), while M(runs) needs eight takes. Each alone
// would stop at its own pass; together both run to the first pass at which
// both have settled, so the estimate reads them at one pass.
// CHECK-LABEL: chunk runs @memory_passes_lockstep
// CHECK: model passes read 8 without [816001 816001 816001 816001 816001 816001 816001 816001] with {{\[([0-9.e+]+ ){7}[0-9.e+]+\]$}}
module @memory_passes_lockstep attributes {distributed.test_chunk_runs = "launch 6000; memory 3000 factor 2; link x 1500 in-flight 2; op p seconds 10000; event e uses x:600000000 latency 6000 after p carries a@1x8; op o seconds 400000 bytes 1200000000 after e carries a@1x8; op z seconds 1 after o"} {
}

// -----

// A dropped run's re-take stays in step with M(no runs). Two stalls at rho =
// 1: @memory_passes_fast_link's consumer run at o, and a producer run at r
// whose chunks of q cost 35000 at 8, so at 2 its kernel adds more device time
// than o's start gains, and the run is dropped. M(runs) is taken again
// without it, stepping against M(no runs)'s passes, and both are read at one
// pass.
// CHECK-LABEL: chunk runs @memory_passes_retake_lockstep
// CHECK: run 0 b@1x8: [q:2 f:2]{{$}}
// CHECK: model passes read 7 without {{\[([0-9.e+]+ ){6}[0-9.e+]+\]}} with {{\[([0-9.e+]+ ){6}[0-9.e+]+\]$}}
// CHECK: dropped run 0
module @memory_passes_retake_lockstep attributes {distributed.test_chunk_runs = "launch 6000; memory 3000 factor 2; link x 1500 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event e uses x:600000000 latency 6000 after p carries a@1x8; op w seconds 200000 bytes 600000000; op o seconds 400000 after e carries a@1x8; op q seconds 100000 chunk 35000 carries b@1x8; event f uses y:80000 latency 6000 after q carries b@1x8; op r seconds 10000 after f; op z seconds 1 after o,r"} {
}

// -----

// Judging (the JUDGE run, with the plain model) re-proposes in rounds,
// seeded with the round before. In the rollout o1 stalls on e1, and its run
// moves the work after o1 earlier, so q's collective f is released while c
// still holds link y: in round 1's simulation o2 stalls on f, after the chunks
// of o1. Round 2 keeps round 1's run, adds one at o2 on the plan's own
// events, and every item stays within 8 chunks.
// JUDGE-LABEL: chunk runs @rounds_keep_cap
// JUDGE: round 1 time [[ROUND1:[0-9.e+]+]]{{$}}
// JUDGE: round 1 run 0 a@1x8: [p1:{{[248]}} e1:{{[248]}} o1:{{[248]}}]{{$}}
// JUDGE: round 2 time {{[0-9.e+]+}}{{$}}
// JUDGE: round 2 run 0 a@1x8: [p1:{{[248]}} e1:{{[248]}} o1:{{[248]}}]{{$}}
// JUDGE: round 2 run 1 a@1x8: [f:{{[248]}} o2:{{[248]}}]{{$}}
// JUDGE: judged {{[0-9.e+]+}} runs 2{{$}}
module @rounds_keep_cap attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p0 seconds 1000 carries a@1x8; event c uses y:180000 latency 1000 after p0 carries a@1x8; op p1 seconds 10000 carries a@1x8; event e1 uses x:80000 latency 1000 after p1 carries a@1x8; op o1 seconds 100000 after e1 carries a@1x8; op q seconds 20000 after o1 carries a@1x8; event f uses y:30000 latency 1000 after q carries a@1x8; op r seconds 31000 carries a@1x8; op o2 seconds 50000 after f carries a@1x8; op z seconds 1000 after c,o2"} {
}

// -----

// No round beats the rollout: judging falls back to it. Memory is shared as
// in @memory_passes_fast_link, and c, which w releases, ends 4000 after o. The
// plain model shares nothing, sees o wait 200000 on e and c end early, and
// keeps the run; in the simulation the run moves o earlier, but c sets the
// time, so round 1 is no faster.
// JUDGE-LABEL: chunk runs @judge_falls_back
// JUDGE: time [[TSIM:[0-9.e+]+]]{{$}}
// JUDGE: run 0 a@1x8: [e:{{[248]}} o:{{[248]}}]{{$}}
// JUDGE: estimate {{[0-9.e+]+}}{{$}}
// JUDGE: round 1 time [[TSIM]]{{$}}
// JUDGE-NOT: round 2
// JUDGE: judged [[TSIM]] runs 0{{$}}
// JUDGE-NOT: judged largest stall
module @judge_falls_back attributes {distributed.test_chunk_runs = "launch 6000; memory 3000 factor 2; link x 1500 in-flight 2; link y 100 in-flight 2; op p seconds 10000; event e uses x:600000000 latency 6000 after p carries a@1x8; op w seconds 200000 bytes 600000000; event c uses y:41000000 latency 6000 after w; op o seconds 400000 after e carries a@1x8; op z seconds 1 after o,c"} {
}

// -----

// A run whose removal doesn't raise M(runs) is pruned before the rounds. Both
// stalls get a run that moves their operator earlier, but z waits on c past o2
// either way, so only the run at o1 moves the time. The pruned run's stall is
// back in round 1's times, and round 2 adds it again, but that round is no
// faster, so round 1's runs are judged. Their largest stall is that one,
// unchanged: o2 waits from q's end at 11000 until e2's at 92000.
// JUDGE-LABEL: chunk runs @judge_prunes
// JUDGE: judge pruned a@1x8: [q:8 e2:8 o2:8]{{$}}
// JUDGE: round 1 time [[ROUND1:[0-9.e+]+]]{{$}}
// JUDGE: round 1 run 0 a@1x8: [p:8 e1:8 o1:8]{{$}}
// JUDGE: judged [[ROUND1]] runs 1{{$}}
// JUDGE: judged largest stall 81000{{$}}
module @judge_prunes attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; link w 1 in-flight 2; op p0 seconds 1000; event c uses w:223000 latency 6000 after p0; op q seconds 10000 carries a@1x8; event e2 uses y:80000 latency 1000 after q carries a@1x8; op o2 seconds 100000 after e2 carries a@1x8; op z seconds 1000 after o2,c; op p seconds 10000 carries a@1x8; event e1 uses x:80000 latency 1000 after p carries a@1x8; op o1 seconds 100000 after e1 carries a@1x8"} {
}

// -----

// Two runs that recover the same time: each moves the chain's end 78750
// earlier, but z also waits on c, which ends 1000 before z could start with
// either run. Removing either one alone raises M(runs) by nothing, so pruning
// takes them one at a time: the first goes, and the second, now needed,
// stays.
// JUDGE-LABEL: chunk runs @judge_prunes_one_of_redundant
// JUDGE: time [[TSIM:[0-9.e+]+]]{{$}}
// JUDGE: judge pruned a@1x8:
// JUDGE-NOT: judge pruned
// JUDGE: round 1 time [[ROUND1:[0-9.e+]+]]{{$}}
// JUDGE: judged [[ROUND1]] runs 1{{$}}
module @judge_prunes_one_of_redundant attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; link w 1 in-flight 2; op p0 seconds 1000; event c uses w:338000 latency 6000 after p0; op q seconds 10000 carries a@1x8; event e2 uses y:80000 latency 1000 after q carries a@1x8; op o2 seconds 100000 after e2 carries a@1x8; op p seconds 10000 carries a@1x8; event e1 uses x:80000 latency 1000 after p carries a@1x8; op o1 seconds 100000 after e1 carries a@1x8; op z seconds 1000 after o1,c"} {
}

// -----

// Credited time (lns::creditedRollout): T_opt = T_sim - (M_0 - M_credit),
// each credited chain's reader starting up to the credit ahead of the chain
// in M_credit. Here the plain model times as the rollout does.

// One critical stall: the prefix p, q, r gives e a credit of 47125
// (test_chunk_runs.mlir's @credit_prefix_only). e ends at 136000, so o
// starts at 88875 and ends 47125 earlier: 236000 - 47125 = 188875.
// CREDIT-LABEL: chunk runs @credit_model_single_stall
// CREDIT: credit o on e: {{.*}} credit 47125{{$}}
// CREDIT: credit models without 236000 with 188875{{$}}
// CREDIT: credited time 188875{{$}}
module @credit_model_single_stall attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op r seconds 10000 carries a@1x8; op q seconds 40000 after r carries a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// Two stalls in series on one path: o (40000) is e1's suffix and e2's prefix,
// each credit 7/8 * 40000 - 1000 = 34000. o starts at 57000, 34000 before e1
// ends, and ends at 97000; e2 then ends at 178000, and z starts at 144000 and
// ends at 244000: the credits add, 312000 - 68000.
// CREDIT-LABEL: chunk runs @credit_model_series_add
// CREDIT: credit o on e1: {{.*}} credit 34000{{$}}
// CREDIT: credit z on e2: {{.*}} credit 34000{{$}}
// CREDIT: credit models without 312000 with 244000{{$}}
// CREDIT: credited time 244000{{$}}
module @credit_model_series_add attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event e1 uses x:80000 latency 1000 after p carries a@1x8; op o seconds 40000 after e1 carries a@1x8; event e2 uses y:80000 latency 1000 after o carries a@1x8; op z seconds 100000 after e2"} {
}

// -----

// The credited stall at o is off the critical path: f waits for h, issued
// at 1000 and moving until 401000, so o finishing 47125 earlier saves
// nothing. M_0 = M_credit = T_sim = 402000.
// CREDIT-LABEL: chunk runs @credit_off_critical_absorbed
// CREDIT: credit o on e: {{.*}} credit 47125{{$}}
// CREDIT: credit models without 402000 with 402000{{$}}
// CREDIT: credited time 402000{{$}}
module @credit_off_critical_absorbed attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op s seconds 1000; event h uses y:400000 latency 0 after s; op r seconds 10000 carries a@1x8; op q seconds 40000 after r carries a@1x8; op p seconds 5000 after q carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e; op f seconds 1000 after h,o"} {
}

// -----

// Fan-in: e's credit is 9000 and late's 60000 (test_chunk_runs.mlir's
// @credit_fan_in_both_chains). Each leads its own input: e (ending at 91000)
// lets o start at 82000, late (ending at 81000) at 21000, and o starts at the
// later, so only e's credit counts: 191000 - 9000 = 182000.
// CREDIT-LABEL: chunk runs @credit_fan_in_both_chains_model
// CREDIT: credit o on e: {{.*}} credit 9000{{$}}
// CREDIT: credit o on late: {{.*}} credit 60000{{$}}
// CREDIT: credit models without 191000 with 182000{{$}}
// CREDIT: credited time 182000{{$}}
module @credit_fan_in_both_chains_model attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link w 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op s seconds 10000; event late uses w:60000 latency 1000 after s carries a@1x8; op o seconds 100000 after e,late carries a@1x8"} {
}

// -----

// A chain step in two credited chains, and readers shorter than their leads:
// n stalls on e1 alone and o on the chain e1, e2 (L = 2000); both prefixes
// are p, credits 16500 and 15500. Each lead is on its reader's own edge and
// e1 keeps its link time, so e2 still ends at 182000. A reader ends no
// earlier than its input: n ends with e1 at 101000, and o, starting at
// 166500, with e2 at 182000, so o's lead saves its own 10000 of its 15500.
// CREDIT-LABEL: chunk runs @credit_model_chain_in_two_credits
// CREDIT: credit n on e1: {{.*}} credit 16500{{$}}
// CREDIT: credit o on e2: {{.*}} credit 15500{{$}}
// CREDIT: credit models without 192000 with 182000{{$}}
// CREDIT: credited time 182000{{$}}
module @credit_model_chain_in_two_credits attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 20000 carries a@1x8; event e1 uses x:80000 latency 1000 after p carries a@1x8; event e2 uses y:80000 latency 1000 after e1 carries a@1x8; op n seconds 10000 after e1; op o seconds 10000 after e2"} {
}

// -----

// A credited chain keeps its link time: e and f share link x, e moving first
// (11000 to 91000) and f after it (91000 to 171000), then g on y until
// 372000. e's credit of 80000 lets o start at 11000, but f still waits for
// e's whole transfer, so z ends at 373000 with or without the credit.
// CREDIT-LABEL: chunk runs @credit_keeps_link_busy
// CREDIT: credit o on e: {{.*}} credit 80000{{$}}
// CREDIT: credit models without 373000 with 373000{{$}}
// CREDIT: credited time 373000{{$}}
module @credit_keeps_link_busy attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; event f uses x:80000 latency 1000 after p; event g uses y:200000 latency 1000 after f; op o seconds 100000 after e carries a@1x8; op z seconds 1000 after g,o"} {
}

// -----

// No chain has a credit (p hides 875, under L), so no model is taken and
// T_opt is T_sim, 182000.
// CREDIT-LABEL: chunk runs @no_credit_no_model
// CREDIT: credit models none{{$}}
// CREDIT: credited time 182000{{$}}
module @no_credit_no_model attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 1000 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// The model keeps a run that moves its operator earlier by more than the
// run's own overhead, though by less than L: p's chunks hide (1 - 1/2) of
// e's 100 of transfer, so o starts 50 earlier in M(runs).
// CHECK-LABEL: chunk runs @model_keeps_run_below_latency
// CHECK: run 0 a@1x8: [p:2 e:2]{{$}}
// CHECK: model without 111100 with 111050 passes [111050]{{$}}
// CHECK: estimate 111050{{$}}
module @model_keeps_run_below_latency attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000 carries a@1x8; event e uses x:100 latency 1000 after p carries a@1x8; op o seconds 100000 after e"} {
}

// -----

// A judged round whose collapsed times hold two chains each behind the
// other: e's chunks and h share x one at a time, so e's last chunk waited
// behind h and h behind an earlier chunk of e. The round's stalls are still
// found, with no holder named twice. h, released at 11500, ran after e in
// the plain list, so the run that interleaves them doesn't delay it.
// JUDGE-LABEL: chunk runs @judge_collapsed_hold_cycle
// JUDGE: round 1 time 113410{{$}}
// JUDGE: judged 113410 runs 1{{$}}
// JUDGE: judged largest stall 1200{{$}}
module @judge_collapsed_hold_cycle attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 1; link y 1 in-flight 1; op a seconds 1000; event g uses y:9500 latency 1000 after a; event h uses x:2000 latency 1000 after g; op p seconds 10000 chunk 1400 carries a@1x8; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; op n seconds 10 after h"} {
}
