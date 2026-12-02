// RUN: enzymexlamlir-opt %s --split-input-file --verify-each --distributed-test-lns-simulation -verify-diagnostics

// Malformed timelines and the simulation's guard are errors on the module.

// missing_timeline: the module has no timeline attribute.
// expected-error @below {{expects a 'distributed.test_timeline' string attribute}}
module {
}

// -----

// moments_not_an_integer: the guard attribute is not an integer.
// expected-error @below {{expects 'distributed.test_moments_per_activity' to be a non-negative integer}}
module attributes {distributed.test_timeline = "channel link 1", distributed.test_moments_per_activity = "many"} {
}

// -----

// unknown_statement_keyword: a statement starts with no known keyword.
// expected-error @below {{unknown keyword 'wire'}}
module attributes {distributed.test_timeline = "wire l 100"} {
}

// -----

// unknown_clause_keyword: an operator has no latency clause.
// expected-error @below {{unknown keyword 'latency' in 'o'}}
module attributes {distributed.test_timeline = "op o seconds 1 latency 2"} {
}

// -----

// clause_without_value: a clause keyword ends the statement.
// expected-error @below {{expected a value after 'uses' in 'e'}}
module attributes {distributed.test_timeline = "channel link 1; event e uses"} {
}

// -----

// malformed_channel: a channel statement lacks its capacity.
// expected-error @below {{expected 'channel <name> <capacity>'}}
module attributes {distributed.test_timeline = "channel link"} {
}

// -----

// activity_without_name: an activity statement is only its keyword.
// expected-error @below {{expected a name after 'event'}}
module attributes {distributed.test_timeline = "event"} {
}

// -----

// operator_without_seconds: an operator's first clause must be its seconds.
// expected-error @below {{expected 'seconds <s>' after operator 'o'}}
module attributes {distributed.test_timeline = "op o"} {
}

// -----

// number_does_not_parse: a capacity that is not a number.
// expected-error @below {{'fast' is not a number}}
module attributes {distributed.test_timeline = "channel link fast"} {
}

// -----

// number_not_finite: a capacity that parses but is not finite.
// expected-error @below {{'inf' is not a number}}
module attributes {distributed.test_timeline = "channel link inf"} {
}

// -----

// after_repeated: an activity has one after clause at most.
// expected-error @below {{'after' appears twice in 'e'}}
module attributes {distributed.test_timeline = "channel link 1; op a seconds 1; op b seconds 1; event e uses link:1 after a after b"} {
}

// -----

// latency_repeated: an event has one latency clause at most.
// expected-error @below {{'latency' appears twice in 'e'}}
module attributes {distributed.test_timeline = "channel link 1; event e uses link:1 latency 1 latency 2"} {
}

// -----

// uses_repeated: an activity has one uses clause at most.
// expected-error @below {{'uses' appears twice in 'o'}}
module attributes {distributed.test_timeline = "channel link 1; op o seconds 1 uses link:1 uses link:2"} {
}

// -----

// channel_defined_twice: two channels with one name.
// expected-error @below {{channel 'link' is defined twice}}
module attributes {distributed.test_timeline = "channel link 1; channel link 2"} {
}

// -----

// activity_defined_twice: two activities with one name.
// expected-error @below {{activity 'o' is defined twice}}
module attributes {distributed.test_timeline = "op o seconds 1; op o seconds 2"} {
}

// -----

// after_unknown_name: after names no activity.
// expected-error @below {{'o' is after 'x', which is not an earlier activity}}
module attributes {distributed.test_timeline = "op o seconds 1 after x"} {
}

// -----

// after_later_name: after names an activity defined later.
// expected-error @below {{'e' is after 'o', which is not an earlier activity}}
module attributes {distributed.test_timeline = "channel link 1; event e uses link:1 after o; op o seconds 1"} {
}

// -----

// unknown_channel: uses names no channel.
// expected-error @below {{unknown channel 'nic' in 'e'}}
module attributes {distributed.test_timeline = "channel link 1; event e uses nic:1"} {
}

// -----

// event_with_two_suppliers: an event is fed by one activity at most.
// expected-error @below {{event 'e' has more than one supplier}}
module attributes {distributed.test_timeline = "channel link 1; op a seconds 1; op b seconds 1; event e uses link:1 after a,b"} {
}

// -----

// event_without_uses: an event must use a channel.
// expected-error @below {{event 'e' uses no channel}}
module attributes {distributed.test_timeline = "event e latency 1"} {
}

// -----

// capacity_not_positive: a channel with no capacity.
// expected-error @below {{channel 'link' needs a capacity above 0}}
module attributes {distributed.test_timeline = "channel link 0"} {
}

// -----

// weight_not_positive: a use of no bytes.
// expected-error @below {{'e' needs bytes above 0 on 'link'}}
module attributes {distributed.test_timeline = "channel link 1; event e uses link:0"} {
}

// -----

// negative_seconds: an operator cannot take negative time.
// expected-error @below {{operator 'o' has negative seconds}}
module attributes {distributed.test_timeline = "op o seconds -1"} {
}

// -----

// negative_latency: an event cannot have negative latency.
// expected-error @below {{event 'e' has negative latency}}
module attributes {distributed.test_timeline = "channel link 1; event e latency -1 uses link:1"} {
}

// -----

// guard: with no moments allowed, the first moment trips the guard.
// expected-error @below {{the simulation is not getting anywhere: 0 moments per activity used up at t = 0, operator 0}}
module attributes {distributed.test_timeline = "channel link 1; op o seconds 1 uses link:1", distributed.test_moments_per_activity = 0} {
}

// -----

// link_in_flight_not_positive: a link's count of events in flight is at
// least 1.
// expected-error @below {{link 'l' needs a positive integer after 'in-flight', got '0'}}
module attributes {distributed.test_timeline = "link l 100 in-flight 0"} {
}

// -----

// link_malformed: a link takes a name, a capacity and an optional count.
// expected-error @below {{expected 'link <name> <capacity> [in-flight <n>]'}}
module attributes {distributed.test_timeline = "link l 100 in-flight"} {
}

// -----

// operator_uses_link: only events use links.
// expected-error @below {{operator 'o' uses link 'l'; only events use links}}
module attributes {distributed.test_timeline = "link l 100; op o seconds 1 uses l:10"} {
}

// -----

// issue_not_an_operator: an event's issue point is an earlier operator.
// expected-error @below {{event 'e' is issued after 'd', which is not an earlier operator}}
module attributes {distributed.test_timeline = "link l 100; event d uses l:10; event e uses l:10 issue d"} {
}

// -----

// issue_on_operator: only events take an issue point.
// expected-error @below {{unknown keyword 'issue' in 'r'}}
module attributes {distributed.test_timeline = "op o seconds 1; op r seconds 1 issue o"} {
}
