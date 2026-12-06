// Malformed chunk options of the plan search are errors on the module,
// checked before the search reads anything.

// An unknown chunks mode and an unknown chunk estimate.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=always" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_CHUNKS
// UNKNOWN_CHUNKS: error: distributed-search-strategies: unknown chunks 'always' (known: off, winner, search)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search chunk-estimate=judge" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_ESTIMATE
// UNKNOWN_ESTIMATE: error: distributed-search-strategies: unknown chunk-estimate 'judge' (known: model, check)

// An unknown pricing of splits and joins.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search chunk-split-join=copy" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_SPLIT_JOIN
// UNKNOWN_SPLIT_JOIN: error: distributed-search-strategies: unknown chunk-split-join 'copy' (known: free, pass)

// An unknown chunk-refine mode, and one other than always without
// chunks=search.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search chunk-refine=never" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_REFINE
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=winner chunk-refine=credited" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REFINE_NEEDS_SEARCH
// UNKNOWN_REFINE: error: distributed-search-strategies: unknown chunk-refine 'never' (known: always, credited, check)
// REFINE_NEEDS_SEARCH: error: distributed-search-strategies: chunk-refine=credited needs chunks=search

// Chunk runs under a scheduled rollout order without schedule-winner, which
// would write them onto the list order they were not planned on.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=winner rollout-order=greedy schedule-winner=false" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHUNKS_NEED_SCHEDULE
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search rollout-order=greedy-walk schedule-winner=false" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHUNKS_NEED_SCHEDULE_WALK
// RUN: not enzymexlamlir-opt --distributed-search-strategies="schedule-winner=false" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DEFAULT_CHUNKS_NEED_SCHEDULE
// CHUNKS_NEED_SCHEDULE: error: distributed-search-strategies: chunks=winner under rollout-order=greedy needs schedule-winner (or chunks=off, or rollout-order=list for list-ordered IR with chunk runs)
// CHUNKS_NEED_SCHEDULE_WALK: error: distributed-search-strategies: chunks=search under rollout-order=greedy-walk needs schedule-winner (or chunks=off, or rollout-order=list for list-ordered IR with chunk runs)
// The default chunks=search and rollout-order=greedy alike.
// DEFAULT_CHUNKS_NEED_SCHEDULE: error: distributed-search-strategies: chunks=search under rollout-order=greedy needs schedule-winner (or chunks=off,

// Chunk runs under rollout-order=list, and no chunk runs under a scheduled
// order, pass the option checks without schedule-winner and stop only at the
// missing physical mesh.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=winner rollout-order=list schedule-winner=false" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PAST_OPTIONS
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=off rollout-order=greedy schedule-winner=false" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PAST_OPTIONS
// PAST_OPTIONS: error: expected exactly one distributed physical mesh in module, found 0

// Counts that must be positive.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=winner chunk-finalists=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_FINALISTS
// NO_FINALISTS: error: distributed-search-strategies: chunk-finalists must be positive
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search run-reach=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_REACH
// NO_REACH: error: distributed-search-strategies: run-reach must be positive
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search memory-passes=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_PASSES
// NO_PASSES: error: distributed-search-strategies: memory-passes must be positive

// Shares and rates out of range.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search memory-rho=-0.1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RHO
// RHO: error: distributed-search-strategies: memory-rho must be finite and non-negative, got -0.1
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search memory-damping=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DAMPING_ZERO
// DAMPING_ZERO: error: distributed-search-strategies: memory-damping must be in (0, 1], got 0
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search memory-damping=1.5" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DAMPING_ABOVE
// DAMPING_ABOVE: error: distributed-search-strategies: memory-damping must be in (0, 1], got 1.5
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search stall-coverage=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COVERAGE_ONE
// COVERAGE_ONE: error: distributed-search-strategies: stall-coverage must be in [0, 1), got 1
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search stall-coverage=-0.01" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COVERAGE_NEGATIVE
// COVERAGE_NEGATIVE: error: distributed-search-strategies: stall-coverage must be in [0, 1), got -0.01

module {
}
