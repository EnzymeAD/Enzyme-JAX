#ifndef ENZYMEXLA_DISTRIBUTED_HLO_SCHEDULING_PASSES
#define ENZYMEXLA_DISTRIBUTED_HLO_SCHEDULING_PASSES

include "mlir/Pass/PassBase.td"

// Passes that run XLA's HLO passes on exported programs. They live in their
// own library, linked into enzymexlamlir-opt only, so that the XLA libraries
// they need stay out of the Python extension.

def ScheduleExportedProgramPass
    : Pass<"distributed-schedule-exported-program", "::mlir::ModuleOp"> {
  let summary = "Schedules an exported per-device StableHLO program with "
                "XLA's latency-hiding scheduler under the search's cost model, "
                "as StableHLO op order.";
  let description = [{
    Reads a module holding a distributed.PhysicalMesh and one per-device
    entry function, as distributed-score-exported-program does, and reorders
    the entry so that the scorer, which reads collectives and their first
    receives in program order, prices the schedule XLA's latency-hiding
    scheduler would give it. Every partitioner's program goes through the
    same step, so none is scored on the schedule it happened to emit.

    The pass:
      1. prepares the module as the scorer prepares its copy (entry public,
         calls inlined, CSE, canonicalization) and diagnoses what the scorer
         can't price;
      2. converts the entry to HLO, each op tagged so that its instructions
         can be traced back to it, and makes every collective an async
         start/done pair;
      3. takes the program's own order as the base schedule: each start where
         its collective is, each done just before the collective's first
         reader;
      4. schedules the entry (see schedule below);
      5. reorders the entry's ops by the schedule, each op at its first
         instruction and each collective at its start, constants first. Where
         a done is not directly followed by a reader of its collective, a
         stablehlo.optimization_barrier on the collective's results is placed
         at the done and every later use reads the barrier, so the scorer
         takes the barrier as the first receive.

    schedule:
      - latency-hiding (default): XLA's LatencyHidingScheduler, with the
        configuration XLA:GPU uses (aggressive scheduling policies), under the
        scorer's cost model:
          - each compute op costs its per-op roofline price in the first
            round. Each of the refine-rounds rounds after it:
              - cuts the previous round's order into the scorer's regions
                and prices them on the mesh's cost backend as the scorer does;
              - spreads each region's price over its ops in proportion to
                their per-op prices;
              - schedules again from the program's own order;
          - a collective's start-to-done latency is its chain's time alone on
            the scorer's timeline, memory traffic included;
          - each physical axis is one resource, with as many collectives in
            flight as the timeline allows on it (axis_collectives_in_flight,
            else the timeline's default);
          - the memory limit is the mesh's device_memory_capacity, raised to
            the program's own peak in its given order when that is higher;
            no limit without a capacity.
      - identity: no scheduling. The output is the prepared input, op for op.
      - sync: each done right after its start, so every collective is waited
        for where it is issued.

    report=<path> writes a JSON report: per round, the scheduler's own
    estimates of the entry's time and memory peak before and after, and the
    memory limit and its source; then the collectives whose issue point
    moved, the barriers written, and the seconds each step took.
  }];
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect", "mlir::func::FuncDialect",
    "mlir::stablehlo::StablehloDialect"
  ];
  let options = [
    Option<"entry", "entry", "std::string", "\"\"",
           "The per-device entry; empty takes @main_per_device, else @main">,
    Option<"schedule", "schedule", "std::string", "\"latency-hiding\"",
           "latency-hiding, identity or sync">,
    Option<"refineRounds", "refine-rounds", "unsigned", "1",
           "schedule=latency-hiding: rounds under region prices after the "
           "first, per-op round">,
    Option<"report", "report", "std::string", "\"\"",
           "Path of a JSON report; empty writes none">,
  ];
}

#endif // ENZYMEXLA_DISTRIBUTED_HLO_SCHEDULING_PASSES
