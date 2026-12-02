// RUN: enzymexlamlir-opt %s --split-input-file --distributed-test-lns-schedule -verify-diagnostics

// The event list is required.
// expected-error @below {{expects a 'distributed.test_events' string attribute}}
module {
}

// -----

// An event's issue point is an earlier op.
// expected-error @below {{event 'e' is issued after 'd', which is not an earlier op}}
module attributes {distributed.test_events = "launch 1000; link x 1; event d uses x:10 latency 0; event e uses x:10 latency 0 issue d"} {
}

// -----

// An op takes no issue point.
// expected-error @below {{unknown keyword 'issue' in 'r'}}
module attributes {distributed.test_events = "launch 1000; link x 1; op o seconds 1; op r seconds 1 issue o"} {
}

// -----

// A step is a number.
// expected-error @below {{'seven' is not a step number}}
module attributes {distributed.test_events = "launch 1000; link x 1; op o seconds 1 step seven"} {
}
