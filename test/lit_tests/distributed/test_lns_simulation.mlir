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
