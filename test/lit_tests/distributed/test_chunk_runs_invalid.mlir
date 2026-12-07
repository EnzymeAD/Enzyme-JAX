// RUN: enzymexlamlir-opt %s --split-input-file --verify-each --distributed-test-chunk-runs -verify-diagnostics

// Malformed event lists are errors on the module.

// The module has no event list.
// expected-error @below {{expects a 'distributed.test_chunk_runs' string attribute}}
module @negative_missing_list {
}

// -----

// The list sets no launch latency, the stall threshold.
// expected-error @below {{expects a 'launch <ns>' statement}}
module @negative_missing_launch attributes {distributed.test_chunk_runs = "link x 1"} {
}

// -----

// A statement starts with no known keyword.
// expected-error @below {{unknown keyword 'wire'}}
module @negative_unknown_statement attributes {distributed.test_chunk_runs = "launch 1000; wire x 1"} {
}

// -----

// `launch` takes one value.
// expected-error @below {{expected 'launch <ns>'}}
module @negative_launch_arity attributes {distributed.test_chunk_runs = "launch"} {
}

// -----

// A value is not a number.
// expected-error @below {{'soon' is not a non-negative number}}
module @negative_not_a_number attributes {distributed.test_chunk_runs = "launch soon"} {
}

// -----

// `memory` takes a bandwidth and keyword-value pairs.
// expected-error @below {{expected 'memory <bandwidth> [factor <f>] [capacity <bytes>]'}}
module @negative_memory_arity attributes {distributed.test_chunk_runs = "launch 1000; memory 10 factor"} {
}

// -----

// Memory needs some bandwidth.
// expected-error @below {{memory needs a bandwidth above 0}}
module @negative_memory_bandwidth attributes {distributed.test_chunk_runs = "launch 1000; memory 0"} {
}

// -----

// `memory` has no `latency` clause.
// expected-error @below {{unknown keyword 'latency' in 'memory'}}
module @negative_memory_keyword attributes {distributed.test_chunk_runs = "launch 1000; memory 10 latency 2"} {
}

// -----

// `link` takes a name, a bandwidth and an optional in-flight count.
// expected-error @below {{expected 'link <name> <bandwidth> [in-flight <n>]'}}
module @negative_link_arity attributes {distributed.test_chunk_runs = "launch 1000; link x"} {
}

// -----

// The in-flight count is a positive integer.
// expected-error @below {{link 'x' needs a positive integer after 'in-flight', got '0'}}
module @negative_link_in_flight attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 0"} {
}

// -----

// A link needs some bandwidth.
// expected-error @below {{link 'x' needs a bandwidth above 0}}
module @negative_link_bandwidth attributes {distributed.test_chunk_runs = "launch 1000; link x 0"} {
}

// -----

// Two links share a name.
// expected-error @below {{link 'x' is defined twice}}
module @negative_link_twice attributes {distributed.test_chunk_runs = "launch 1000; link x 1; link x 2"} {
}

// -----

// An operator needs a name.
// expected-error @below {{expected a name after 'op'}}
module @negative_event_without_name attributes {distributed.test_chunk_runs = "launch 1000; op"} {
}

// -----

// An operator has no `latency` clause.
// expected-error @below {{unknown keyword 'latency' in 'o'}}
module @negative_unknown_clause attributes {distributed.test_chunk_runs = "launch 1000; op o seconds 1 latency 2"} {
}

// -----

// A clause appears twice.
// expected-error @below {{'seconds' appears twice in 'o'}}
module @negative_clause_twice attributes {distributed.test_chunk_runs = "launch 1000; op o seconds 1 seconds 2"} {
}

// -----

// A clause lacks its value.
// expected-error @below {{expected a value after 'out' in 'o'}}
module @negative_clause_without_value attributes {distributed.test_chunk_runs = "launch 1000; op o seconds 1 out"} {
}

// -----

// An operator needs its seconds.
// expected-error @below {{expected 'seconds <s>' in operator 'o'}}
module @negative_operator_without_seconds attributes {distributed.test_chunk_runs = "launch 1000; op o out 1"} {
}

// -----

// An event moves bytes on some link.
// expected-error @below {{event 'e' uses no link}}
module @negative_event_without_link attributes {distributed.test_chunk_runs = "launch 1000; link x 1; event e latency 1"} {
}

// -----

// Two events share a name.
// expected-error @below {{'o' is defined twice}}
module @negative_event_twice attributes {distributed.test_chunk_runs = "launch 1000; op o seconds 1; op o seconds 2"} {
}

// -----

// An event uses a link not defined.
// expected-error @below {{unknown link 'y' in 'e'}}
module @negative_unknown_link attributes {distributed.test_chunk_runs = "launch 1000; link x 1; event e uses y:1 latency 1"} {
}

// -----

// A digit is <axis>@<stride>x<extent> with an extent of at least 2.
// expected-error @below {{'a@1x1' in 'o' is not a digit <axis>@<stride>[><axis>@<stride>]x<extent> of extent at least 2}}
module @negative_bad_digit attributes {distributed.test_chunk_runs = "launch 1000; op o seconds 1 carries a@1x1"} {
}

// -----

// A digit's written name, after `>`, is <axis>@<stride> too.
// expected-error @below {{'a@1>bx8' in 'o' is not a digit <axis>@<stride>[><axis>@<stride>]x<extent> of extent at least 2}}
module @negative_bad_written_name attributes {distributed.test_chunk_runs = "launch 1000; op o seconds 1 carries a@1>bx8"} {
}

// -----

// A `>` needs a written name after it.
// expected-error @below {{'a@1>x8' in 'o' is not a digit <axis>@<stride>[><axis>@<stride>]x<extent> of extent at least 2}}
module @negative_empty_written_name attributes {distributed.test_chunk_runs = "launch 1000; op o seconds 1 carries a@1>x8"} {
}

// -----

// A section is a whole number.
// expected-error @below {{'first' is not a section number}}
module @negative_bad_section attributes {distributed.test_chunk_runs = "launch 1000; op o seconds 1 section first"} {
}

// -----

// `after` names only earlier events.
// expected-error @below {{'o' is after 'p', which is not an earlier event}}
module @negative_after_later attributes {distributed.test_chunk_runs = "launch 1000; op o seconds 1 after p; op p seconds 1"} {
}

// -----

// An event has one supplier.
// expected-error @below {{event 'e' has more than one supplier}}
module @negative_two_suppliers attributes {distributed.test_chunk_runs = "launch 1000; link x 1; op p seconds 1; op q seconds 1; event e uses x:1 latency 1 after p,q"} {
}

// -----

// The overlap is one of the mesh's modes.
// expected-error @below {{expected 'overlap <none|emit|backend>'}}
module @negative_bad_overlap attributes {distributed.test_chunk_runs = "launch 1000; overlap sometimes"} {
}
