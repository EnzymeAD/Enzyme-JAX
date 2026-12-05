#ifndef ENZYMEXLA_DISTRIBUTED_HLO_SCHEDULING_PASSES
#define ENZYMEXLA_DISTRIBUTED_HLO_SCHEDULING_PASSES

include "mlir/Pass/PassBase.td"

// Passes that run XLA's HLO passes on exported programs (see the
// HloScheduling library in BUILD for why they live apart).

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
         calls inlined, constant-trip loops unrolled, CSE, canonicalization)
         and diagnoses what the scorer can't price, and send and recv, which
         it can't schedule. Every other function is made private, and the
         inliner drops those nothing references, so the output holds the
         entry alone;
      2. converts the entry to HLO, each op tagged so that its instructions
         can be traced back to it, and makes every collective an async
         start/done pair;
      3. takes the program's own order as the base schedule: each start where
         its collective is, each done just before the collective's first
         reader;
      4. schedules the entry (see schedule below);
      5. reorders the entry's ops by the schedule, each op at the instruction
         producing its result and each collective at its start, constants
         first. Where a done is not directly followed by a reader of its
         collective, a stablehlo.optimization_barrier on the collective's
         results is placed at the done and every later use reads the
         barrier, so the scorer takes the barrier as the first receive.

    A program that branches on partition_id through stablehlo.case, as a
    merged pipeline program does, is scheduled as XLA and a pipeline runtime
    would run it: steps 2 to 5 run on each branch of each case as an entry of its
    own, whose parameters are the values it reads from outside, and the ops
    around the cases keep their order. Under sync, steps 2 to 5 also run on
    the ops around the cases, each case one op, so that their collectives are
    waited for where issued. Under latency-hiding and sync, a collective
    around the cases is waited for no later than right before a case whose
    branch reads it (a barrier there), as a conditional or a stage's
    executable takes it as an operand. The scorer
    then prices each device class on the branches it takes
    (ExportedDeviceClasses.h), in the order scheduled here.
    A case on partition_id that the scorer can't resolve per device is
    diagnosed in step 1.

    schedule:
      - latency-hiding (default): XLA's LatencyHidingScheduler, with the
        configuration XLA:GPU uses (aggressive scheduling policies), under the
        scorer's cost model:
          - compute op costs:
              - round 0: each op's per-op roofline price;
              - each of the refine-rounds rounds after it: the order the
                previous round kept is cut into the scorer's regions, which are
                priced on the mesh's cost backend as the scorer does, and
                each region's price is spread over its ops in proportion to
                their per-op prices. The entry is then scheduled again from
                the program's own order;
          - a collective's start-to-done latency is its chain's time alone on
            the scorer's timeline, memory traffic included;
          - each physical axis is one resource, held by the collectives that
            move bytes on it, with as many in flight as the timeline allows
            on it (axis_collectives_in_flight, else the timeline's default);
          - the memory limit is the mesh's device_memory_capacity less the
            entry's parameters and results, as XLA:GPU sets it, raised to
            the program's own peak in its given order when that is higher;
            no limit without a capacity. A result counts once with the
            argument donated to it, paired as the scorer pairs them (each
            result with the first unmatched argument of its type); a
            branch's parameters donate nothing. The scheduler may still
            exceed the limit. With depth-memory-reduction (off by default),
            once over the limit the scheduler takes an op that adds no
            memory, else the deepest op, rather than the op that adds the
            least (XLA's depth_based_memory_pressure_reduction);
          - a round keeps the order it started from (the program's own for
            round 0, else the previous round's) when its schedule's peak
            exceeds the memory limit.
      - identity: no scheduling. The output is the prepared input, op for op.
      - sync: each done right after its start, so every collective is waited
        for where it is issued.

    report=<path> writes a JSON report: per round, the scheduler's own
    estimates of the entry's time and memory peak before and after, the
    entry's parameter and result bytes, the memory limit, its source,
    whether the schedule's peak exceeds it, and which order the round kept
    (the schedule or the order it started from); then the collectives whose
    issue point moved, the barriers written, and the seconds each step took.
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
           "Extra scheduling rounds after the first, each priced by region "
           "instead of per op (schedule=latency-hiding only)">,
    Option<"depthMemoryReduction", "depth-memory-reduction", "bool", "false",
           "Over the memory limit, take an op adding no memory, else the "
           "deepest (XLA's depth_based_memory_pressure_reduction; "
           "schedule=latency-hiding only)">,
    Option<"report", "report", "std::string", "\"\"",
           "Path of a JSON report; empty writes none">,
  ];
}

#endif // ENZYMEXLA_DISTRIBUTED_HLO_SCHEDULING_PASSES
