// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=model=true 2>&1 >/dev/null | FileCheck %s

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
// 160000, against 242000 whole.
// CHECK-LABEL: chunk runs @model_two_step_chain
// CHECK: run 0 a@1x8: [p:4 e1:4 e2:4 o:4]{{$}}
// CHECK: model without 242000 with 160000 passes [160000]{{$}}
// CHECK: expanded 160000 error {{.*}} model gap {{-?0$}}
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
