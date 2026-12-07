// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=split-join=free 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=expand=true 2>&1 >/dev/null | FileCheck %s --check-prefix=EXPAND
// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-chunk-runs=credits=true 2>&1 >/dev/null | FileCheck %s --check-prefix=CREDIT

// Chunk runs whose chunk collectives are collectives of their own (overlap
// emit): each chunk pays the step's whole latency L, after the chunk before it
// has finished, so k chunks take k L and the step's bytes. Under overlap
// backend the chunks are pieces of one streamed collective, whose latencies
// the in-flight rule overlaps. Links of 1 B/ns with 2 collectives in flight;
// kernel chunks cost c1 / k; splits and joins are free.

// A latency-bound collective (L = 10000, a = 4000) read by o (20000). At k = 2
// the chunks arrive at 22000 and 34000, so o ends at 44000, as it does
// unchunked: g = 0. k = 4 loses 15000. No run.
// CHECK-LABEL: chunk runs @negative_latency_bound
// CHECK: time 45000{{$}}
// CHECK: candidate at o: consumer a@1x4 k 2 budget 24000 items [e o] g 0{{$}}
// CHECK: candidate at o: consumer a@1x4 k 4 budget 44000 items [e o] g -15000{{$}}
// CHECK: at o: no run
// CHECK-NOT: run 0
// EXPAND-LABEL: chunk runs @negative_latency_bound
// EXPAND: expanded [p e o n]{{$}}
// CREDIT-LABEL: chunk runs @negative_latency_bound
// CREDIT-NOT: credit o on e
module @negative_latency_bound attributes {distributed.test_chunk_runs = "launch 1000; overlap emit; link x 1 in-flight 2; op p seconds 10000; event e uses x:4000 latency 10000 after p carries a@1x4; op o seconds 20000 after e carries a@1x4; op n seconds 1000 after o"} {
}

// -----

// The same list streamed by the backend: both chunks wait out their latency
// together, so k = 2 gains 2000 and the run is kept. The credit takes L once.
// CHECK-LABEL: chunk runs @latency_bound_streamed
// CHECK: time 45000{{$}}
// CHECK: candidate at o: consumer a@1x4 k 2 budget 4000 items [e o] g 2000{{$}}
// CHECK: run 0 a@1x4: [e:2 o:2]{{$}}
// EXPAND-LABEL: chunk runs @latency_bound_streamed
// EXPAND: expanded time 43000{{$}}
// CREDIT-LABEL: chunk runs @latency_bound_streamed
// CREDIT: credit o on e: a@1x4 k 4 prefix [] 0 suffix [o] 20000 exposure 14000 latency 10000 credit 4000{{$}}
module @latency_bound_streamed attributes {distributed.test_chunk_runs = "launch 1000; overlap backend; link x 1 in-flight 2; op p seconds 10000; event e uses x:4000 latency 10000 after p carries a@1x4; op o seconds 20000 after e carries a@1x4; op n seconds 1000 after o"} {
}

// -----

// A bandwidth-bound collective (L = 1000, a = 80000): the chunks' added
// latencies are small next to their transfers, and o (100000) has the work to
// hide them. At k = 8 each chunk takes 11000, one after another, and o's
// chunks of 12500 follow them from 21000: o ends at 121000 against 191000,
// g = 70000. Each budget grows by k L.
// CHECK-LABEL: chunk runs @bandwidth_bound
// CHECK: candidate at o: consumer a@1x8 k 2 budget 82000 items [e o] g 40000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 88000 items [e o] g 70000{{$}}
// CHECK: run 0 a@1x8: [e:8 o:8]{{$}}
// EXPAND-LABEL: chunk runs @bandwidth_bound
// EXPAND: expanded time 221000{{$}}
// CREDIT-LABEL: chunk runs @bandwidth_bound
// CREDIT: credit o on e: a@1x8 k 2 prefix [] 0 suffix [o n] 200000 exposure 81000 latency 1000 credit 80000{{$}}
module @bandwidth_bound attributes {distributed.test_chunk_runs = "launch 1000; overlap emit; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8; op n seconds 100000 after o carries a@1x8"} {
}

// -----

// A transfer o (20000) can't cover (L = 2000, a = 40000): more chunks add
// latency faster than they hide transfer. k = 4 gains most (9000: chunks at
// 22000, 34000, 46000 and 58000, o's last chunk ending at 63000 against
// 72000), and k = 2 (8000) is within L of it, so the smaller count is taken.
// The credit tries each count: k = 4 credits min(E', 15000 - 3 L) - L = 7000.
// CHECK-LABEL: chunk runs @communication_bound
// CHECK: candidate at o: consumer a@1x8 k 2 budget 44000 items [e o] g 8000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 4 budget 48000 items [e o] g 9000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 56000 items [e o] g 3500{{$}}
// CHECK: run 0 a@1x8: [e:2 o:2]{{$}}
// EXPAND-LABEL: chunk runs @communication_bound
// EXPAND: expanded time 65000{{$}}
// CREDIT-LABEL: chunk runs @communication_bound
// CREDIT: credit o on e: a@1x8 k 4 prefix [] 0 suffix [o] 20000 exposure 42000 latency 2000 credit 7000{{$}}
module @communication_bound attributes {distributed.test_chunk_runs = "launch 1000; overlap emit; link x 1 in-flight 2; op p seconds 10000; event e uses x:40000 latency 2000 after p carries a@1x8; op o seconds 20000 after e carries a@1x8; op n seconds 1000 after o"} {
}

// -----

// The same list with the default overlap (none), whose chunks are pieces of
// one collective: each chunk's latency runs under the one before it, so
// k = 8 gains most (17500) and is taken.
// CHECK-LABEL: chunk runs @communication_bound_pieces
// CHECK: candidate at o: consumer a@1x8 k 8 budget 40000 items [e o] g 17500{{$}}
// CHECK: run 0 a@1x8: [e:8 o:8]{{$}}
// EXPAND-LABEL: chunk runs @communication_bound_pieces
// EXPAND: expanded time 55500{{$}}
module @communication_bound_pieces attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:40000 latency 2000 after p carries a@1x8; op o seconds 20000 after e carries a@1x8; op n seconds 1000 after o"} {
}

// -----

// A chain of two steps, e on link x then f on link y (L = 2000, a = 40000
// each). A chunk of the chain takes 24000 (both steps), and chunk j + 1's
// first step goes only once chunk j's last step has finished, so at k = 4 the
// chunks reach o at 34000, 58000, 82000 and 106000 and o's chunks of 25000
// end at 134000.
// CHECK-LABEL: chunk runs @chain_head_after_chain_end
// CHECK: candidate at o: consumer a@1x8 k 4 budget 96000 items [e f o] g 60000{{$}}
// CHECK: candidate at o: consumer a@1x8 k 8 budget 112000 items [e f o] g 59500{{$}}
// CHECK: run 0 a@1x8: [e:4 f:4 o:4]{{$}}
// EXPAND-LABEL: chunk runs @chain_head_after_chain_end
// EXPAND: expanded time 135000{{$}}
module @chain_head_after_chain_end attributes {distributed.test_chunk_runs = "launch 1000; overlap emit; link x 1 in-flight 2; link y 1 in-flight 2; op p seconds 10000; event e uses x:40000 latency 2000 after p carries a@1x8; event f uses y:40000 latency 2000 after e carries a@1x8; op o seconds 100000 after f carries a@1x8; op n seconds 1000 after o"} {
}

// -----

// Nothing carries a digit, so no run is written: the list keeps its time
// under overlap emit.
// CHECK-LABEL: chunk runs @negative_no_carries
// CHECK: time 73000{{$}}
// CHECK-NOT: candidate
// CHECK-NOT: run 0
// EXPAND-LABEL: chunk runs @negative_no_carries
// EXPAND: expanded time 73000{{$}}
// EXPAND: expanded [p e o n]{{$}}
module @negative_no_carries attributes {distributed.test_chunk_runs = "launch 1000; overlap emit; link x 1 in-flight 2; op p seconds 10000; event e uses x:40000 latency 2000 after p; op o seconds 20000 after e; op n seconds 1000 after o"} {
}
