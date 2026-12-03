// RUN: not enzymexlamlir-opt %s --distributed-test-chunk-runs=max-chunks=1 2>&1 | FileCheck %s --check-prefix=MAX
// RUN: not enzymexlamlir-opt %s --distributed-test-chunk-runs=run-reach=0 2>&1 | FileCheck %s --check-prefix=REACH
// RUN: not enzymexlamlir-opt %s --distributed-test-chunk-runs=hold-edges=0 2>&1 | FileCheck %s --check-prefix=HOLD
// RUN: not enzymexlamlir-opt %s --distributed-test-chunk-runs=moments-per-activity=1 2>&1 | FileCheck %s --check-prefix=GUARD
// RUN: not enzymexlamlir-opt %s --distributed-test-chunk-runs="screen=true stall-coverage=1" 2>&1 | FileCheck %s --check-prefix=COVERAGE
// RUN: not enzymexlamlir-opt %s --distributed-test-chunk-runs=judge=true 2>&1 | FileCheck %s --check-prefix=JUDGE
// RUN: not enzymexlamlir-opt %s --distributed-test-chunk-runs=split-join=copy 2>&1 | FileCheck %s --check-prefix=SPLIT-JOIN

// Options of the test pass out of range or missing what they need, and a
// rollout its guard stops, are errors on the module.

// MAX: error: max-chunks must be at least 2, got 1
// REACH: error: run-reach must be at least 1
// HOLD: error: hold-edges must be at least 1
// COVERAGE: error: stall-coverage must be in [0, 1), got 1
// JUDGE: error: judge needs model
// SPLIT-JOIN: error: unknown split-join 'copy' (known: free, pass)
// GUARD: error: rollout failed: the simulation is not getting anywhere: 1 moments per activity used up
module @negative_options attributes {distributed.test_chunk_runs = "launch 1000; link x 1 in-flight 2; op p seconds 10000; event e uses x:80000 latency 1000 after p carries a@1x8; op o seconds 100000 after e carries a@1x8"} {
}
