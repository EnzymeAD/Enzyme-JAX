#ifndef ENZYME_AD_JAX_DISTRIBUTED_PASSES
#define ENZYME_AD_JAX_DISTRIBUTED_PASSES

include "mlir/Pass/PassBase.td"

def ImportDistributedOperatorsPass
    : Pass<"distributed-import-operators", "::mlir::ModuleOp"> {
  let summary = "Turns operator tags into distributed.Term ops.";
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect",
    "mlir::stablehlo::StablehloDialect",
    "mlir::chlo::ChloDialect",
    "mlir::func::FuncDialect",
  ];
  let description = [{
    Runs first, before Shardy propagation and CHLO legalization, and turns
    the operators the grammar knows as kinds into distributed.Term ops that
    the distributed passes read through their kind. Every function is
    rewritten, since JAX wraps ops in private callees.

    A frontend tags an operator as a stablehlo.composite named
    "enzyme.distributed.<kind>", for the kinds sort, scan and stencil, with
    version 0 and the single-device reference as its decomposition:

      %y = stablehlo.composite "enzyme.distributed.scan" %x {
             composite_attributes = {dimension = 1 : i64, monoid = "add"},
             decomposition = @reference_scan}
           : (tensor<4x1024xf32>) -> tensor<4x1024xf32>

    Its composite_attributes name tensor dimensions and the kind's params:
      - sort: `dimension`, `descending` (default false); one operand, of
        integers.
      - scan: `dimension`, `monoid` ("add" or "affine"), `exclusive` and
        `reverse` (default false), and for affine `pair_dimension`, of
        extent 2; one operand.
      - stencil: `dimensions`, the data's spatial ones in the kernel's order,
        and `steps`; operands are the data and a kernel of extent 2 r + 1,
        r at least 1, in every dimension. Each step is a cross-correlation
        of the data with the kernel, as stablehlo.convolution computes it,
        with the data zero outside its extent.
    Every dimension not named is batch, of the same extent on the operand
    and the result.

    A taken tag becomes a Term with the kind's dimensions first and batch
    after, in their original order, between transposes and reshapes that
    drop and restore the batch dimensions of extent 1. A reverse scan is a
    scan between two reverses. A declined tag is warned about, naming the
    condition it fails, and its decomposition's body is cloned in its place.
    A decomposition left without uses is erased, so no tag reaches the
    distributed passes. The op's sdy.sharding is not carried over:
    propagation runs after.

    Once the tags are done, untagged HLO ops whose form is unambiguous are
    matched directly, in every remaining function:
      - a stablehlo.sort of one integer operand whose comparator is one LT
        (ascending) or GT (descending) compare of its two arguments in
        order, with no compare type or the elements' natural one, as JAX's
        jnp.sort of integers writes it. Float sorts are declined until the
        sort base cases order NaNs and signed zeros as JAX does.
      - a prefix-sum stablehlo.reduce_window, as JAX's cumsum on CPU and
        Reactant's accumulate write it, as an add scan: one operand, an add
        body and a zero init, a window of the whole extent N along one
        dimension and 1 elsewhere, padding (N - 1, 0) there ((0, N - 1) for
        a reverse scan) and 0 elsewhere, and strides and dilations of 1.
      - a chlo.scan, as JAX's cumsum on GPU writes it, as an add scan: one
        input and one zero init, a body returning the sum of its input and
        carry as both, and an unused carry. `is_reverse` is a reverse scan.
        Matching it here keeps chlo-legalize-to-stablehlo from turning it
        into a sequential while loop.
    An op that resembles a kind but fails a condition is warned about,
    naming the condition, and left as it is: any other stablehlo.sort, a
    chlo.scan of several inputs or whose body adds its input and carry, and
    a reduce_window with an add body whose window spans a whole dimension
    padded along it. Other ops stay silent: cumprod's, cummax's and
    cummin's scans and reduce_windows, and a full window without padding,
    which is a reduction such as a global pool.

    Rejected with a diagnostic: a declined tag whose decomposition has no
    body or more than one block, which can't be cloned in place.
  }];
}

def ConvertShardyBreaksPass
    : Pass<"distributed-convert-shardy-breaks", "::mlir::ModuleOp"> {
  let summary = "Turns Shardy reshards and propagation barriers into reshard "
                "points.";
  let dependentDialects = ["mlir::stablehlo::StablehloDialect"];
  let description = [{
    Keeps the breaks a frontend wrote in Shardy as breaks of the distributed
    pipeline, which otherwise drops them in distributed-strip-shardy. Each
    sdy.reshard becomes an enzymexla_reshard_point that breaks the dimensions
    whose sharding the reshard changes and passes the others through:
    resharding a 2-D tensor from {"a"}, {"b"} to {"a"}, {"c"} breaks only
    dimension 1.

    A dimension's sharding is its list of axis refs (sub-axes included, in
    order); replicated and unreduced axes and priorities don't count. The
    operand's sharding is read through any propagation barriers. Every
    dimension is broken when:
      - the operand has no sharding, as for any op result the frontend left
        unannotated (the pipeline runs without Shardy propagation);
      - the two shardings name different meshes;
      - a dimension is open on either side.
    Each sdy.propagation_barrier becomes a reshard point breaking every
    dimension; its allowed direction is ignored, since reshard points are
    undirected.

    The reshard's target layout is not kept: the search chooses both sides.
    Rejected with a diagnostic: a reshard or barrier on a value that is not a
    statically shaped ranked tensor.
  }];
}

def FreezeContractsPass
    : Pass<"distributed-freeze-contracts", "::mlir::ModuleOp"> {
  let summary = "Pins main's declared argument and result layouts.";
  let dependentDialects = [
    "mlir::stablehlo::StablehloDialect",
    "mlir::enzyme::axis::AxisDialect",
    "mlir::enzyme::distributed::DistributedDialect",
  ];
  let description = [{
    Runs before distributed-strip-shardy, unless the pipeline is told it
    controls the whole program: main's caller owns the tensors main receives
    and returns, so their declared sdy.sharding layouts are a contract the
    search may not change. Each argument or result of main with a declared
    sharding is pinned by a distributed.AnchorPartitioning. Each dimension's
    group is its declared digits as axis.factor ops on the PhysicalMesh's
    axes, major-first, then one device-local factor for the rest of the
    dimension. A reshard point breaking every dimension separates the pin
    from the body:

      argument: %arg -> anchor -> reshard point -> former uses of %arg
      result:   value -> reshard point -> anchor -> return

    so each pin has exactly one use; a further use would carry the pin's
    physical factors into the body's kernels. The Shardy mesh (device ids in
    row-major order over its axes) is matched against the PhysicalMesh's axes,
    which must number devices row-major in declaration order (extent-1 axes
    aside). A fully replicated declaration names no mesh axis, so it is
    pinned as replicated without the row-major and device-count checks.
    Values without a declared sharding, and scalars, are not pinned.

    Rejected with a diagnostic: an open (unconstrained) dimension, a mesh
    with explicit device_ids, a device count differing from the
    PhysicalMesh's, unreduced_axes, a declared digit that is not a digit of
    one physical axis, a dimension whose size is not divisible by its
    sharding, and a dynamic shape.
  }];
}

def StripShardyPass : Pass<"distributed-strip-shardy", "::mlir::ModuleOp"> {
  let summary = "Removes all Shardy IR except operator sharding rules.";
  let dependentDialects = ["mlir::stablehlo::StablehloDialect"];
  let description = [{
    Runs in shardy-to-distributed-pipeline once the passes that read Shardy
    IR (distributed-convert-shardy-breaks, distributed-freeze-contracts) are
    done: the pipeline derives every layout itself, so nothing after it may
    see a Shardy layout. Erases
    sdy.mesh, every sdy.* attribute except sdy.sharding_rule (on ops and on
    the arguments and results of functions and calls), replaces
    sdy.sharding_constraint, sdy.reshard and sdy.propagation_barrier by their
    operand, erases sdy.sharding_group and turns sdy.constant into
    stablehlo.constant. Any other Shardy op (a manual computation, a
    collective, a named computation) is an error, and so are shardings on a
    call to an external declaration or on the declaration it calls: the
    pipeline cannot reshard that function and does not keep its contract.
  }];
}

def ConvertMainToDistributedFunctionPass
    : Pass<"convert-main-to-distributed-function", "::mlir::ModuleOp"> {
  let summary = "Convert the main func.func into distributed.function.";
  let options = [
    Option<"dumpValueAxes", "dump-value-axes", "bool", "false",
           "Print ShardyLogicalAxisAnalysis axis symbols for each SSA value "
           "in main, before conversion">,
    Option<"dumpOperationAxes", "dump-operation-axes", "bool", "false",
           "Print ShardyLogicalAxisAnalysis axis symbols for each operation "
           "in main, before conversion">,
    Option<"deriveOperators", "derive-operators", "bool", "true",
           "Take each operator's string from its derivation frontier instead "
           "of its base case, for kinds that have rewrite rules. Records "
           "distributed.derive_operators on the module, which the axis "
           "analyses of materialize-distributed-collectives and "
           "cluster-distributed-kernels read; distributed-drop-sharding-choice "
           "removes it after them. Operators that derive (a dft) can become "
           "sharded; they manifest as term kernels and edge "
           "collectives in distributed-search-lowering-pipeline. On by "
           "default">,
    Option<"localEdgeBreaks", "local-edge-breaks", "bool", "true",
           "Keep a local operator digit apart from the non-local tensor digit "
           "it meets at an edge, instead of making the tensor's whole class "
           "local, so the tensor stays sharded and materialization gathers "
           "it at the edge. Without it, an op that runs unsharded (gather, "
           "scatter) localizes every dimension it meets. Records "
           "distributed.local_edge_breaks on the module for the later axis "
           "analyses, like derive-operators">,
    Option<"verifyShardingCoverage", "verify-sharding-coverage", "bool",
           "false",
           "Debug check of the axis analysis: errors on each operator whose "
           "final state its chosen string does not dominate, and remarks on "
           "each operator whose choice tightened the state it saw at its "
           "visit">,
    Option<"reportBreaks", "report-breaks", "bool", "false",
           "Print to stderr, before conversion, every break the axis "
           "analysis leaves: per stretch of a tensor dimension whose producer "
           "and consumer digits stay distinct, its edge, tensor, digits and "
           "reason (a merge conflict: local, order, overlap or unaligned; or "
           "a reshard point)">,
  ];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "sdy::SdyDialect",
    "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    Expects a unique func.func @main with a single block. Uses the current
    Shardy logical-axis analysis to build distributed.function partitioning
    axes and indexed sharding metadata, then rewrites the function body to a
    distributed.function with a distributed.yield terminator. If main has
    already been converted, the pass leaves it unchanged. The module may carry
    no Shardy IR but operator sharding rules (run distributed-strip-shardy
    first); anything else is an error. The module must carry its
    distributed.PhysicalMesh, whose axis extents' primes the analysis prices
    breaks against. Main's transitive callees are converted the same way, and
    every converted function's results pass through an AnchorPartitioning on
    its output contract, so later analysis builds keep them there. Axis
    metadata written in a converted body (an anchor's factors) moves to module
    scope.
  }];
}

def MaterializeDistributedCollectivesPass
    : Pass<"materialize-distributed-collectives", "::mlir::ModuleOp"> {
  let summary = "Replace reshard points with distributed collectives.";
  let options = [
    Option<"dumpValueAxes", "dump-value-axes", "bool", "false",
           "Print ShardyLogicalAxisAnalysis axis symbols for each SSA value "
           "in main, before collective materialization">,
    Option<"dumpOperationAxes", "dump-operation-axes", "bool", "false",
           "Print ShardyLogicalAxisAnalysis axis symbols for each operation "
           "in main, before collective materialization">,
  ];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "sdy::SdyDialect",
    "enzyme::distributed::DistributedDialect", "mlir::func::FuncDialect"
  ];
  let description = [{
    Runs on the unique main function-like op, removes reshard points, then
    materializes distributed collectives for reduction and layout conflicts
    inferred from Shardy logical-axis analysis.
  }];
}

def ClusterDistributedKernelsPass
    : Pass<"cluster-distributed-kernels", "::mlir::ModuleOp"> {
  let summary = "Cluster main compute ops into distributed.kernel regions.";
  let options = [
    Option<"dumpLogicalAxes", "dump-logical-axes", "bool", "false",
           "Print ShardyLogicalAxisAnalysis axis symbols for each operation in main">,
    Option<"kernelOrder", "kernel-order", "std::string", "\"waves\"",
           "How the kernels are ordered once formed: 'waves' (MLIR's "
           "topological sort of the block with the kernels appended, which "
           "tends to group them by communication depth) or 'source' (each "
           "kernel at its first member's position, then the block ordered by "
           "the section list schedule, keeping that order where dependencies "
           "allow). Default: waves">,
  ];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "sdy::SdyDialect",
    "enzyme::distributed::DistributedDialect", "mlir::func::FuncDialect"
  ];
  let description = [{
    Runs on the unique main function-like op and outlines clusterable compute
    operations into distributed.kernel regions while preserving SSA/topological
    ordering constraints. This pass assumes conversion to distributed.function
    and distributed collective materialization have already run.

    An operator whose chosen string differs from its base string (see
    derive-operators) is clustered alone, and its kernel carries the unit
    attribute `distributed.derivation_unit`. The attribute is the only trace
    of the derivation that outlives distributed-drop-sharding-choice.

    `kernel-order` chooses the order of the kernels in each function body.
    Under `waves` the kernels are created at the end of the block and MLIR's
    topological sort orders it. Under `source` each kernel and its input
    casts are created at its first member's position, and the list schedule
    of SectionSchedule.h orders the body's kernels and calls by that
    position where dependencies allow, each other op placed as early as its
    operands allow. Any other value is an error.
  }];
}

def StabilizeAxisOrderPass
    : Pass<"stabilize-axis-order", "::mlir::ModuleOp"> {
  let summary = "Canonicalize the textual placement of axis-algebra ops for "
                "determinism.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    Sorts axis algebra ops into the order they appear as uses. This has no
    semantics meaning: mainly this pass is used for canonicalization / to 
    simplify testing of otherwise arbitrary axis orderings.

    Expects --canonicalize (or equivalent DCE) to have already run: any
    axis-algebra op left unreferenced by a real op afterward is unexpected
    and is reported with a remark before being erased.
  }];
}

def InsertPhysicalMeshPass : Pass<"insert-physical-mesh", "::mlir::ModuleOp"> {
  let summary = "Inserts a module-level distributed.PhysicalMesh and axes based on the passed option.";
  let dependentDialects =
      ["enzyme::distributed::DistributedDialect"];
  let options = [
    Option<"configurationString", "configuration-string", "std::string", "\"\"",
           "Raw distributed.PhysicalMesh op. Exactly one of configuration string or file must be specified.">,
    Option<"configurationFile", "configuration-file", "std::string", "\"\"",
           "Path to file containing a distributed.PhysicalMesh op. Exactly one of configuration string or file must be specified.">,
  ];
  let description = [{The configuration string / file is expected to contain a well-formed distributed.PhysicalMesh op.}];
}

def DistributedVerifyKernelsPass
    : Pass<"distributed-verify-kernels", "::mlir::ModuleOp"> {
  let summary = "Explicitly run the verifiers of distributed kernel, function and call ops.";
  let description = [{
    Fails with the op's own diagnostic when any DistributedKernelOp,
    DistributedFunctionOp or DistributedCallOp is invalid (e.g. overlapping
    partitioning-axis slots, or a tensor sharded twice along one axis), even
    when the pass manager's per-pass verifier is disabled. Also fails when a
    kernel's partitioning_axes hold a factor of a physical mesh axis, which
    the search expects none of: the pass checks the output of
    shardy-to-distributed-pipeline, not of the search.
  }];
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
}

def SetDistributedLoggingPass
    : Pass<"set-distributed-logging", "::mlir::ModuleOp"> {
  let summary = "Mints a per-run logging directory and stamps its location "
                "as discardable attributes on the module.";
  let options = [
    Option<"root", "root", "std::string", "\"\"",
           "Master logging directory. Empty (the default) turns logging off "
           "entirely: this pass becomes a no-op, creating no directory and "
           "stamping no attributes. Non-empty mints "
           "<root>/<module-name-or-\"run\">-<date>-<random suffix>/ (with "
           "empty Main/ and Candidates/ subdirectories) and stamps its "
           "absolute path as distributed.logging_root on the module.">,
    Option<"moduleName", "module-name", "std::string", "\"\"",
           "Optional name folded into the run directory and stamped as "
           "distributed.logging_module_name; omitted from both when "
           "empty (the run directory then falls back to a plain \"run\" "
           "prefix).">,
    Option<"commit", "commit", "std::string", "\"\"",
           "Optional commit/version string, stamped as "
           "distributed.logging_commit when non-empty.">,
  ];
  let description = [{
    A standalone config pass, meant to run once, early, ahead of
    distributed-search-strategies (or a bare distributed-search-lowering-
    pipeline invocation re-finalizing an already-searched winner). Later
    passes read distributed.logging_root (and the optional module-name/
    commit attributes) off their own module, so no logging option has to be
    threaded through intervening passes. Cloning a module, e.g. one search
    candidate's disposable clone, carries these attributes along.
  }];
}

def DumpDistributedLoggingCheckpointPass
    : Pass<"dump-distributed-logging-checkpoint", "::mlir::ModuleOp"> {
  let summary = "Dumps the module to Candidates/<uid>/ir/<checkpoint-name>"
                ".mlir when per-candidate logging is active.";
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
  let options = [
    Option<"checkpointName", "checkpoint-name", "std::string", "\"\"",
           "This instance's checkpoint filename (e.g. "
           "\"01-before-kernel-costing\"), written as <checkpoint-name>.mlir.">,
    Option<"countCollectivesAs", "count-collectives-as", "std::string", "\"\"",
           "Attribute name to stamp the module's current collective count "
           "under: abstract distributed.Collective ops plus the stablehlo "
           "collective primitives they lower to (e.g. "
           "distributed.logging_num_collectives_before), for a later reader "
           "to pick back up. Empty (the default) skips "
           "counting; only the 02-before-collectives and 03-final instances "
           "pass a name.">,
  ];
  let description = [{
    Reads distributed.logging_root (set by --set-distributed-logging) and
    distributed.logging_candidate_uid off its own module and, when both are
    present, writes the module to
    <logging_root>/Candidates/<uid>/ir/<checkpoint-name>.mlir. Does nothing
    (no directory, no file, no error) when either is absent, which is the
    normal case for a non-logging run.

    distributed-search-strategies stamps the uid of its winner on the module
    it binds the winner's decisions onto, so the winner's own lowering writes
    its checkpoints and no other candidate's are written: the search prices
    candidates without lowering them.

    One instance exists per checkpoint: buildDistributedSearchLoweringPipeline
    inserts 01-before-kernel-costing, 02-before-collectives and 03-final. Each
    instance self-gates as above, so the only per-instance options are the
    checkpoint name and optional collective counting.
  }];
}

def DistributedToStablehloPass
    : Pass<"distributed-to-stablehlo", "::mlir::ModuleOp"> {
  let summary = "Exports a lowered distributed program as StableHLO with a "
                "global, shard_map-style entry.";
  let dependentDialects = [
    "mlir::func::FuncDialect", "stablehlo::StablehloDialect"
  ];
  let description = [{
    Runs after distributed-search-lowering-pipeline and produces a module that
    XLA compiles with SPMD partitioning and runs on global inputs:

    - Each DistributedFunction becomes a func.func of the same name,
      visibility and argument/result attributes. Its argument_shardings and
      output_shardings give each argument's and result's local type, which
      becomes the signature; boundary casts must agree with them and are
      erased. A value declared replicated keeps its type. DistributedCall
      becomes func.call.
    - The entry function @main becomes the private @main_per_device. A new
      public @main takes and returns the global types in the form
      jax.shard_map lowers to: custom_call @Sharding and
      @SPMDFullToShardShape into {manual}, the call, then @Sharding {manual}
      and @SPMDShardToFullShape back. Each global argument and result
      carries its tiled HloSharding as mhlo.sharding.
    - Axis, mesh and Shardy metadata ops are erased, along with every sdy.*
      and distributed.* discardable attribute. The module gets
      mhlo.num_partitions (the physical mesh's device count) and
      mhlo.num_replicas = 1.

    Scripts may run it on IR the pipeline has not lowered, so anything it can't
    translate (an unlowered collective, a cast away from a function boundary,
    a body that disagrees with its declared shardings, an unreduced entry
    result, any other distributed, axis or sdy op) is a diagnostic.
  }];
}

def CanonicalizeAxisMapsPass
    : Pass<"canonicalize-axis-maps", "::mlir::ModuleOp"> {
  let summary = "Rewrite axis.map mappings into maximal indivisible form.";
  let dependentDialects = ["enzyme::axis::AxisDialect"];
  let description =
      [{Rewrites each axis.map pair using splitDivisibleMappings,
        replacing mapping groups with maximal one - to - one split groups.}];
}

def RefinePartitioningSlotsPass
    : Pass<"refine-partitioning-slots", "::mlir::ModuleOp"> {
  let summary = "Splits kernel partitioning-axis slots so each is purely "
                "sharded or purely local.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    A partitioning-axis slot of a distributed.DistributedKernel is a space
    (an axis.product) that tensor dimensions select by index.
    distributed-per-device-lowering needs every slot to be purely physical or
    purely device-local, so that a device's digits and its local tile
    positions are never entangled in one slot. This pass replaces each slot
    that mixes the two kinds by one slot per maximal run of same-kind factors
    and rewrites every reference (the kernel's own shardings and the sharding
    attributes on body ops) to the run of new slots. The replacement products
    are new values; the original axis.product is never modified, since other
    users may share it. Fully local and empty slots are kept.

    This requires every factor's kind to be decided already, since later
    passes do not create slots.
  }];
}

def ManifestUnitsPass
    : Pass<"distributed-manifest-units", "::mlir::ModuleOp"> {
  let summary = "Replaces each derivation unit by its plan: one kernel per "
                "term other than a relayout, one edge collective per run of "
                "relayouts and one per end relayout that moves something.";
  let description = [{
    For each distributed.DistributedKernel marked distributed.derivation_unit,
    reads the contract of its body op from the kernel's slots, takes its plan
    from the plan source below and replaces the unit by the plan in program
    form, so the per-device lowering lowers the plan the unit was priced at (or
    the given one):

    - each term other than a relayout becomes a kernel whose slots bind every
      digit of the term's assignment (assignmentToIR) and whose body holds the
      term as a distributed.Term, beside reshape and transpose glue that
      converts the kernel's operand from its producer's view and, in the last
      kernel, its result to the unit's output view. The unit's price, made of
      its terms alone, leaves that glue out; the term kernel's own price
      includes it;
    - each run of consecutive relayouts becomes one edge collective between
      the kernels around it, or nothing when its two layouts agree;
    - each end relayout that moves something (a free slice included) becomes
      an edge between the unit's own declaration and the first kernel's
      argument (enter) or the last kernel's result (leave).

    Plan sources:
    - fixed (the default): choosePlan in UnitPlan.h. Its derivation starts
      and ends at the contract, so it has no end edges. When the search
      priced the unit, the plan must be the one it cached (asserted).
    - sparse (unit-plans=sparse): each unit's segment plan as KernelCostQuery
      prices it in solve mode within unit-budget-doublings, read from the
      unit level of the cost cache. After a plan search in the same context
      with the same unit-budget-doublings, the search has kept its answer's
      plans there, so the unit lowers the plan the search priced
      (units-cached). Otherwise the unit lowers a first answer, cached by an
      earlier solve-mode pricing or derived here (units-solved), which can
      differ from a plan a search in another process priced; a remark at the
      unit says so when a search in this context kept plans under other
      keys, which suggests the unit's key changed after the search. The plan is lowered as a given segment plan
      is, so a derivation that isn't a chain is an error at the unit's body
      op; so is, under record-unit-entries, a price, term or assignment of
      the plan priced again here that differs from its entry's. A unit that
      can't be priced is an error at the unit carrying the pricing's errors,
      and so is one whose budget is below its tile (unit-budget-doublings
      below 0).
    - segment-plan (debug): every unit is lowered from the given segment plan
      (`<derivation>|<layout>;...`, as distributed-print-segment-plans reads
      `plan`), placed on the unit's own skeleton (placeSegmentPlan in
      SegmentPlan.h), and no cache entry is read. Only a derivation that is a
      chain of one-input, one-output terms lowers: any other is an error at
      the unit's body op, and so is a plan that doesn't fit the unit. The
      option is an error with any unit-plans other than fixed. `impose-ties`
      (test only) builds the skeleton with the same extra tie classes as
      distributed-print-segment-plans, so a plan it prints under them reads
      the same stars here.

    Manifested kernels and edges carry distributed.derivation_term =
    array<i64: unit, term>: a change edge's term is its first relayout's, the
    enter edge's the number of terms and the leave edge's one more. Runs on
    bound IR (every factor physical or device-local), before
    refine-partitioning-slots.

    Chunks (distributed.chunk, ChunkAttribute.h): a unit's attribute lists
    its chunked terms.
    - Each term's item passes to the kernel or edge built for it, with its
      place moved to the view that kernel yields or that edge's output is in.
    - Before any unit is lowered, every chunked kernel and edge of the module
      is checked to carry the digit it names (verifyChunkItems).
    - Before a unit is lowered, its items are checked against its plan: an
      item that names no term, a digit its term can't be chunked along, or a
      relayout that moves nothing (it builds no edge) is an error at the unit.

    With unit-plans=explored, the units were priced from explore frontiers,
    which this pass cannot lower: any unit is an error.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect", "mlir::stablehlo::StablehloDialect",
    "mlir::sdy::SdyDialect"
  ];
  let options = [
    Option<"unitPlans", "unit-plans", "std::string", "\"fixed\"", "Where the units' plans come from: 'fixed' (choosePlan), 'explored' (explore frontiers, which this pass cannot lower) or 'sparse' (each unit's segment plan: the plan search's answer when it ran in this context, else the unit's first answer). Default: fixed">,
    Option<"unitBudgetDoublings", "unit-budget-doublings", "int", "1", "Under unit-plans=sparse: a unit's byte budget is its unreplicated tile times 2^r, floored and widened as in distributed-search-strategies; below 0 every unit refuses, an error. Within -62 to 62. Default: 1">,
    Option<"segmentPlan", "segment-plan", "std::string", "\"\"", "Debug: lower every unit from this segment plan, in formatSegmentPlan's form (e.g. 'block,base,base,base,base|7,13;9,15'), instead of its plan source. Needs unit-plans=fixed. Default: empty (off)">,
    Option<"imposeTies", "impose-ties", "std::string", "\"\"", "Test only, with segment-plan: tie classes beside the rules' for the plan's skeleton, as distributed-print-segment-plans takes them (classes separated by `;`, each term indices separated by `,`), so that a plan it prints under them lowers as printed. Default: empty (none)">,
    Option<"recordUnitEntries", "record-unit-entries", "bool", "false", "Keep, in the cost cache, the priced entry each unit is manifested from, for distributed-per-device-lowering's check-lowered-units: the fixed plan's, when the search or another pricing in this context priced the unit; the sparse source's, whose terms take their pieces from pricing its plan again here; a given segment plan's, which this pass prices with its pieces. Default: false">
  ];
  let statistics = [
    Statistic<"numUnitsCached", "units-cached",
              "Units under unit-plans=sparse whose plan the unit level of the "
              "cost cache already held">,
    Statistic<"numUnitsSolved", "units-solved",
              "Units under unit-plans=sparse solved by this pass">
  ];
}

def PerDeviceLoweringPass
    : Pass<"distributed-per-device-lowering", "::mlir::ModuleOp"> {
  let summary = "Lowers kernels and edge collectives to per-device form from "
                "the sharding assignment each op declares.";
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect", "enzyme::axis::AxisDialect",
    "sdy::SdyDialect", "mlir::func::FuncDialect",
    "stablehlo::StablehloDialect"
  ];
  let options = [
    Option<"verifyShardyLowering", "verify-shardy-lowering", "bool", "false", "Run the MLIR verifier between the internal Shardy lowering passes. Default: false">,
    Option<"dumpShardyModules", "dump-shardy-modules", "bool", "false", "Print the Shardy module created for each distributed kernel">,
    Option<"dumpLoweredModules", "dump-lowered-modules", "bool", "false", "Print each kernel's module after Shardy lowering, for debugging">,
    Option<"checkLoweredUnits", "check-lowered-units", "bool", "false", "Debug check: fail when a manifested term is not lowered as its unit was priced, or a chunked item as its sub-events (see the description). Needs the units' entries kept by distributed-manifest-units' record-unit-entries; a unit without one is skipped and counted. Default: false">,
    Option<"mutateLoweredUnits", "mutate-lowered-units", "std::string", "\"\"", "Test only, with check-lowered-units: deliberately break what the check compares, to see it catch it. A comma-separated list of mutations, applied to the checked terms in order, one each: `lowering` negates the first result of the term's first run kernel, and `outside` makes that kernel read its first operand through a negate outside the term; `assignment` alters the term's priced assignment, `reads` the reads of its first priced piece, `kind` that piece's kind, `pieces` drops its last priced piece, `outputs` alters the source of its first priced output, `collective` alters its first priced collective's normal form, `communication` its first priced communication op's form, and `run` its first priced run's text key; `communication-ids` retargets the first pair of the term's first communication op across a mesh axis its summary names no digit of, and `communication-channel` gives that op the channel handle of another communication op of the module; `glued` negates the first result of the module its first run holding folded glue was spliced from; `skip` leaves the term uncompared. A term without the piece a mutation needs passes it on to the next. On chunked items, each applied to the first item it applies to: `chunk-assignment` alters a chunked term's priced assignment, `chunk-count` forgets an item's last copy, `chunk-swap` moves a copy 0 after its copy 1, `chunk-partition` gives an ordinary kernel's copy 0 the partition id of copy 1, and `chunk-late-edge` moves an edge's copy 0 past the next kernel copy, when that copy doesn't read it. Default: empty (off)">
  ];
  let statistics = [
    Statistic<"numTermsChecked", "terms-checked",
              "Manifested terms check-lowered-units compared with their priced plan">,
    Statistic<"numUnitsSkipped", "units-skipped",
              "Units check-lowered-units skipped because no priced entry was kept for them">,
    Statistic<"numChunkItemsChecked", "chunk-items-checked",
              "Chunked items check-lowered-units compared with their sub-events">,
    Statistic<"numGlueTransposes", "glue-transposes",
              "Transposes among the glue ops around the terms of term kernels">,
    Statistic<"numPricedTermTransposes", "priced-term-transposes",
              "Transposes in the runs of term kernels' terms emitted without their glue, as a unit's terms are priced">,
    Statistic<"numLoweredTermTransposes", "lowered-term-transposes",
              "Transposes in the run and glue kernels the term kernels became, after glue folded into the runs next to it">
  ];
  let description = [{
    Lowers kernels and edge collectives to per-device form, reading each op's
    sharding assignment (see Dialect/Distributed/OpAssignments.h) from the IR
    after refine-partitioning-slots.

    Phase 0 reads everything without changing the IR and reports every problem
    it can foresee, so these fail the pass before anything is rewritten:
    - a logical axis anywhere it reads;
    - a strided layout (a dimension listing a device-local factor major to a
      physical one) that Shardy can't lower for the op that carries it: an op
      with a position-dependent or multi-factor dimension that holds a mesh
      digit, or an op with no sharding rule;
    - a base-case op (a strided one, a non-splat constant or reshape that holds
      a mesh digit, or an iota held along its own dimension) that is nested in
      a region or declares unreduced axes; a contiguous reshape may be nested;
    - a value declared differently, with either declaration strided, by its
      producer and its consumer (a body op, the kernel's results, or a cast,
      anchor, call or kernel across the kernel's boundary);
    - a strided entry boundary cast (see phase 1) that the export can't hoist:
      one that lists a replication factor; an entry argument that also reaches
      another cast or is used at its global type inside the entry; a result
      that is also used inside the entry or returned more than once;
    - a kernel result, or a cast, anchor or call tensor, that is not a ranked
      tensor;
    - a collective that can't be read from its anchors;
    - a collective reducing over a physical mesh digit, which this pass does
      not lower;
    - a base-case operator (dft, or a reshape that holds a mesh digit) whose
      assignment its base case does not admit.

    Phase 0 classifies each kernel body op:
    - a strided op that is relabel-invariant (see the classification in
      PerDeviceLowering.cpp) is left to Shardy, which lowers each dimension
      over its physical factors;
    - an op with a registered base case (dft), a reshape or non-splat constant
      that holds a mesh digit, and an iota held along its own dimension are
      lowered by that base case;
    - a contiguous reshape nested in a region is left to Shardy once its base
      case admits it;
    - splat constants and iotas held only along other dimensions stay with
      Shardy.

    Failures inside phase 1's builders (Shardy lowering of a kernel body, a
    base case's lowering, a relayout whose layouts share no atoms) are not
    foreseen by phase 0 and fail the pass on a partially rewritten module.

    Phase 1 rewrites the ops phase 0 read, in program order. Every value's local
    type becomes its per-device type, dividing each dimension by its physical
    factors only, since device-local factors stay inside a device's tensor:

    - casts and anchors keep the physical factors of their partitioning
      axes and retype their local side; a strided entry boundary cast, whose
      layout the exported HloSharding can't express, gets its global tensor
      re-laid out to the physical-major view before the cast (an argument) or
      back after it (a result);
    - a kernel's body is lowered through Shardy, over its physical factors,
      after each op with a base case is wrapped in a manual computation of its
      per-device code, which Shardy inlines; the kernel's remaining
      partitioning axes become empty products;
    - a term kernel (one distributed.Term and its reshape and transpose
      glue) becomes its term's pieces, cut at the term's collectives and
      communication ops as the search prices them: local run kernels,
      function-level collectives, and function-level communication ops (each
      with a channel handle of its own).
      Glue next to a run folds into it, so that its transposes compose with
      the term's own; glue next to a collective gets a local kernel of its
      own;
    - an edge collective is rebuilt as one atomic collective moving its input
      layout to its output layout, or disappears when nothing moves. A
      reduction over a device-local factor needs no collective: the producing
      kernel's op already reduced the whole dimension.

    A kernel or edge carrying distributed.chunk (an item of a chunk run, see
    Dialect/Distributed/ChunkAttribute.h) is lowered once on a chunk mesh
    (ChunkAxis.h) and emitted once per chunk (ChunkExpansion.h):
    - copy j reads the partition id id * k + j;
    - a collective lowered on the chunk mesh is rebuilt on the real mesh at the
      chunk's payload;
    - splits, partial splits and joins, built as local kernels, pass tiles
      into, between and out of a run's items, and anchors between items pass
      the chunks through;
    - consecutive items of a run are emitted chunk-major within a stage, each
      collective as soon as what it reads is there.

    Refused: a mesh marked as a chunk mesh; in phase 0, an item that doesn't
    carry its digit (ChunkItems.h); once every item is lowered and before any
    op is rewritten, a chunked term kernel whose glue isn't a chain on each
    side of its term or doesn't list the digit's slot, and runs that are
    inconsistent (items holding chunk digits that aren't prefixes of one list,
    items not connected by their tiles, or a tile chunked at different places
    by its writer and its reader). An item whose turn comes before the chunk
    it reads, or a tile something between a group's items reads whole, fails
    the pass on a partially rewritten module.

    The passes after it in distributed-search-lowering-pipeline, from
    drop-kernel-body-sharding-attrs on, run on its output.

    check-lowered-units compares each term kernel this pass lowered, tagged
    by distributed-manifest-units (distributed.derivation_term), with the
    term of the priced entry its unit was manifested from, before merging and
    fusion can change it:
    - the term's assignment, read from the IR, prints as the entry's;
    - the term's lowered pieces (its run kernels, collectives and
      communication ops, glue excluded) are, in order, of the entry's kinds
      and read the same term inputs, earlier pieces, copied constants and
      partition id;
    - the term's outputs come from the entry's term inputs, pieces and
      copied constants;
    - each run kernel's module, built and simplified as
      distributed-annotate-kernel-latency builds it, has the entry's text
      key, each collective the entry's normal form, and each communication op
      the entry's describeCommunication. A run holding folded glue is
      compared in two steps: its module must be the one spliced with the
      glue, and the same run of the term emitted without glue must have the
      entry's text key;
    - each communication op's device ids agree with its summary on the
      program mesh (checkCommunicationIds), and no two communication ops of
      the module share a channel handle.

    check-lowered-units also compares each chunked item's copies with its
    sub-events, with or without a priced entry. A sub-event is one chunk
    priced through the cost path's own routes (those of lns::ChunkPricer),
    at the chunk placement this pass reads off the item's attribute:
    - count: one copy per chunk of the item;
    - payload: each copy that reads a partition id reads id * k + j, and is
      the sub-event: an ordinary kernel's module has the text key of the
      kernel priced at the chunk's placement, an edge's collective the normal
      form of the collective between its chunked layouts without its
      chunk-axis atoms, and a term kernel's copy is compared as a term is
      above, with the term lowered on the chunk mesh;
    - order: the copies of each group of items expanded together are in the
      order rebuilt from the items' attributes and from what each copy reads
      in the IR. Kernels take turns stage by stage and, within a stage, step
      by step over the stage's largest count K, an item of k chunks at every
      K / k-th step, by position; a copy whose input isn't there waits, its
      item's later copies behind it; after each kernel copy (and before the
      first) every edge copy whose input is there follows, then the joins
      whose chunks are all there, then every waiting copy that is ready; a
      copy reading a tile whole through a join is ready once its join is.
    A chunked term kernel's term is also compared with the unit's priced
    term, by its kind and its assignment before chunking. A term kernel's
    copy emits its pieces together and counts as one sub-event for the
    order, and its pieces must be contiguous. A schedule that interleaves the
    pieces of consecutive copies is not representable as a chunk item, so
    the check never sees one.

    Limits:
    - which chunk, slice or regrouping each copy reads, and ops in a copy
      beyond its pieces, are not compared; the order is rebuilt from the
      reads the IR shows, so wiring that serializes copies (a join of every
      chunk split again) makes its order consistent too;
    - the sub-event shares the translation from attribute to chunk
      placement with the copies. Once the search writes chunk items, it is
      to record each item's priced sub-event for the check to compare with.
    The check runs inside this pass, before merge-adjacent-trivial-kernels
    and fusion can merge copies, so it compares what was priced.

    A mismatch is an error at the term's kernel naming the unit, the term
    and each comparison that failed. So is a priced term other than a
    relayout that no lowered term was compared with, as an error at the
    module. A remark per unit reports what was compared and the glue ops left
    out. Units without a priced entry (a unit priced in another context) are
    skipped and counted. Relayouts, which the manifest turns into edges, are
    not compared.
  }];
}

def ReportLoweredUnitsPass
    : Pass<"distributed-report-lowered-units", "::mlir::ModuleOp"> {
  let summary = "Reports how many of each unit's term collectives the "
                "pipeline fused or dropped, after check-lowered-units.";
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
  let description = [{
    Runs in distributed-search-lowering-pipeline with check-lowered-units,
    after distributed-fuse-collectives. For each unit whose term kernels
    distributed-per-device-lowering spliced collectives for, a remark gives
    how many of them no longer carry distributed.derivation_term on their
    await: fusion rebuilds the collectives it fuses without it, and dropping
    an identity collective removes it, and the two aren't told apart. Does
    nothing on a module the check didn't run on.
  }];
}

def DropKernelBodyShardingAttrsPass
    : Pass<"drop-kernel-body-sharding-attrs", "::mlir::ModuleOp"> {
  let summary = "Drops the per-op distributed.argument_shardings/"
                "output_shardings attributes inside every kernel body once "
                "distributed-per-device-lowering has consumed them.";
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
  let description = [{
    A DistributedKernelOp's body ops carry distributed.argument_shardings/
    output_shardings attributes indexing into that kernel's own
    partitioning_axes list (see DistributedKernelOp's doc comment).
    distributed-per-device-lowering is their last real consumer; once it has
    run, they're stale bookkeeping that nothing downstream reads, and they
    become outright dangling (indices into a slot list a later pass, e.g.
    merge-adjacent-trivial-kernels, may shrink or empty) if left in place.
    This pass unconditionally removes them from every op nested in a kernel
    body, expected to run any time after distributed-per-device-lowering.
  }];
}

def DropShardingRuleAttrsPass
    : Pass<"drop-sharding-rule-attrs", "::mlir::ModuleOp"> {
  let summary = "Drops stale sdy.sharding_rule attributes module-wide.";
  let dependentDialects = ["mlir::sdy::SdyDialect"];
  let description = [{
    Wraps mlir::sdy::removeShardingRules (the same logic behind Shardy's own
    sdy-drop-sharding-rules pass) but runs it directly on the whole module
    instead of nesting it under func::FuncOp: at this point in the pipeline
    the outer function is still a distributed.DistributedFunction, not a
    func.func, so the upstream, FuncOp-anchored pass would never find
    anything to run on. distributed-per-device-lowering is the last real
    consumer of these attributes; once it's done they're stale.
  }];
}

def DropShardingChoicePass
    : Pass<"distributed-drop-sharding-choice", "::mlir::ModuleOp"> {
  let summary = "Drops the recorded operator-string choices and the module's "
                "axis-analysis flags.";
  let description = [{
    Removes distributed.sharding_choice from every op in the module, including
    ops inside kernel bodies, and distributed.derive_operators and
    distributed.local_edge_breaks from the module.
    The choices only keep the axis analysis consistent across the passes that
    rebuild it (convert-main-to-distributed-function,
    materialize-distributed-collectives, cluster-distributed-kernels); nothing
    after clustering reads them.
  }];
}

def DropTrivialKernelShardingPass
    : Pass<"drop-trivial-kernel-sharding", "::mlir::ModuleOp"> {
  let summary = "Blanks a trivial kernel's own argument_shardings/"
                "output_shardings and empties its partitioning_axes.";
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
  let description = [{
    A kernel is trivial (see MergeAdjacentTrivialKernelsPass) once every
    operand/result's local-scope type already equals its body's
    block-argument/yielded-value type -- no partitioning axis divides its
    declared extent by anything but 1. Such a kernel's argument_shardings/
    output_shardings and partitioning_axes are then pure, unused bookkeeping
    (every dim_partitioning_axes entry could only ever resolve to an
    extent-1 slice), so this pass blanks them: empty dim_partitioning_axes
    per operand/result, and an empty partitioning_axes list. This is what
    lets the axis-algebra chain feeding those slots become dead code for a
    later cse/canonicalize to remove, for every trivial kernel -- not just
    ones merge-adjacent-trivial-kernels happens to fuse. Expected to run any
    time after distributed-per-device-lowering, which is what establishes
    triviality in the first place.
  }];
}

def DropIdentityPartitioningAnchorsPass
    : Pass<"drop-identity-partitioning-anchors", "::mlir::ModuleOp"> {
  let summary = "Unconditionally drops partitioning-anchor metadata that is "
                "no longer needed once lowering has completed.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    distributed.AnchorPartitioning's input/output types are always
    structurally identical, so every instance is a semantic no-op: it exists
    only to keep an axis-to-tensor-axis binding discoverable for earlier
    passes that consume PartitioningAnchorOpInterface (chiefly
    distributed-per-device-lowering). Once that pass has run, the metadata
    has already been fully consumed, so every AnchorPartitioning op can
    simply be dropped in favor of its own input, and any Cast op whose
    input/output types happen to already be equal can be folded the same
    way. This pass runs after distributed-per-device-lowering, never
    earlier: before it, the bindings are still needed.
  }];
}

def MergeAdjacentTrivialKernelsPass
    : Pass<"merge-adjacent-trivial-kernels", "::mlir::ModuleOp"> {
  let summary = "Merges physically-adjacent distributed.kernel ops that no "
                "longer carry any real sharding.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    A distributed.kernel is "trivial" once every operand/result's local-scope
    type equals its body block-argument/yielded-value's global-scope type --
    i.e. distributed-per-device-lowering has already divided every partitioning
    axis down to an extent of 1, so no real sharding is left for that kernel
    to describe. Two trivial kernels that are immediate block neighbors are
    pure serial computation split across an unnecessary op boundary, and are
    merged into a single kernel that returns everything either constituent
    kernel returned. Any direct SSA dependency between the pair (the second
    kernel consuming one of the first's results) is rewired to the shared
    internal value instead of round-tripping through the now-removed kernel
    boundary. Chains of more than two adjacent trivial kernels collapse to
    one op in a single run, since each merge produces a new kernel that is
    itself revisited. Leaves any now-unused kernel results in place --
    dropping those is a separate pass.

    A CastGlobalToLocal/CastLocalToGlobal is often left directly between two
    otherwise-mergeable kernels purely as an artifact of emission order, not
    a real dependency: a CastGlobalToLocal reading straight from a block
    argument doesn't depend on anything computed earlier in the block, and a
    CastLocalToGlobal whose only use is the block's terminator has nothing
    downstream depending on where it sits. This pass also sweeps such casts
    up to just past the last thing they actually depend on, or down to just
    before the terminator, respectively, so the merge above only has to
    reason about strict physical adjacency.
  }];
}

def SinkKernelBoundaryValuesPass
    : Pass<"sink-kernel-boundary-values", "::mlir::ModuleOp"> {
  let summary = "Moves a constant or arg-only pure computation into the one "
                "kernel that consumes it, instead of threading it across a "
                "kernel boundary as an ordinary operand.";
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
  let description = [{
    A kernel body stands for a single-device program on its own (the
    standalone module buildKernelBodyModule builds), so every value the body
    reads
    should be either a genuine data-dependent argument or a
    constant/computation the body materializes itself. Clustering instead
    assigns a function-level constant, or a pure computation reachable only
    from a kernel's own arguments (e.g. a transpose of a weight argument),
    to whichever DistributedKernelOp first needs it; a later kernel that
    needs the value then receives it as an ordinary cross-kernel operand,
    which hides from that kernel's standalone module what the value
    actually is.

    For each DistributedKernelOp operand whose defining op is another
    DistributedKernelOp's result, this pass walks the corresponding yielded
    value's producer chain within that kernel's body. If every op on the
    chain is a constant or free of memory effects, and every chain leaf that
    is a block argument corresponds to a value already present, by SSA
    identity, among the consuming kernel's own operands (so nothing sunk
    ever needs a new cross-kernel edge), the chain is a candidate to move.

    A chain sinks only into its single consumer. Privacy is judged over the
    union of all chains from one producer to that consumer, including the
    producer's yield slots: every op in the union must be read only by the
    union itself or by yield slots whose results only that consumer reads.
    A chain with several consumers, or one the producer also uses itself,
    stays where it is, so no work is computed twice.

    A sunk chain is cloned into the consuming kernel's body and the block
    arguments' uses are redirected to the clones. The producer's result and
    the consumer's now-unused operand are removed by the pruning
    canonicalizations on DistributedKernelOp. The pass erases a producer
    left with no used result and no side effects itself, because the
    kernel canonicalization refuses to remove an all-dead kernel.

    Expected to run after distributed-merge-adjacent-trivial-kernels, so it
    only has to handle producer/consumer pairs merging did not already fuse
    into one body.
  }];
}

def InlineKernelsPass : Pass<"distributed-inline-kernels", "::mlir::ModuleOp"> {
  let summary = "Dissolves every distributed.DistributedKernel wrapper by "
                "inlining its body into the surrounding block.";
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    distributed-per-device-lowering replaces a kernel's interior with locally-
    lowered ops but leaves the distributed.DistributedKernel wrapper op
    itself in place. This pass closes that gap: it splices each kernel
    body's operations into its parent block in the kernel's place, remaps
    block arguments to the kernel's own operands, replaces uses of the
    kernel's results with the values yielded by its terminator, and erases
    the now-empty kernel op.

    Runs after distributed-per-device-lowering has fully localized every kernel
    body. Downstream passes and readers see real ops with real SSA
    dependencies, each carrying its distributed.latency, in place of an opaque
    distributed.DistributedKernel wrapper.

    distributed.DistributedCall / distributed.DistributedFunction are a
    function-call boundary and are left untouched here. A kernel inside a
    called function's body is still reached and inlined, since this pass
    walks the whole module rather than just the entry function.
  }];
}

def LowerCollectivesPass
    : Pass<"distributed-lower-collectives", "::mlir::ModuleOp"> {
  let summary = "Replaces every atomic distributed.Collective/Await pair "
                "with the real StableHLO op chain its decomposition plan "
                "calls for.";
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect", "stablehlo::StablehloDialect"
  ];
  let description = [{
    A distributed.Collective's PrimitiveStep chain (CollectiveDecomposer.h's
    planCollective) is a pure-data decomposition plan with no MLIR ops of its
    own. This pass turns a chosen chain into a real StableHLO op chain; see
    CollectivePrimitiveBuilders.h for its exact shape.

    Mesh/device cost parameters come from the unique physical mesh's optional
    metadata, else abstract defaults (MeshCostMetadata.h), matching every
    other consumer of planCollective. Each collective is planned
    independently, with no state shared across invocations. An unplannable
    collective fails the pass with a diagnostic rather than being skipped,
    since a candidate that lowered this far is expected to have every
    collective plannable.
  }];
}

def HoistKernelPartitionIdPass
    : Pass<"hoist-kernel-partition-id", "::mlir::ModuleOp"> {
  let summary = "Hoists stablehlo.partition_id out of DistributedKernelOp "
                "bodies into a new scalar operand/block argument.";
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect", "stablehlo::StablehloDialect"
  ];
  let description = [{
    stablehlo.partition_id can end up inside a kernel body from two sources
    in distributed-per-device-lowering: Shardy's own local lowering, and the
    base cases that decode a device's digits from it (decodeDeviceCoordinates).
    Left in place, it would tie the kernel's standalone module
    (buildKernelBodyModule), which describes one device's computation in
    isolation, to which device runs it.

    For every kernel with one or more occurrences directly in its body (there
    may be several, always deterministic and identical), this pass builds one
    stablehlo.partition_id in the kernel's parent scope, appends it as a new
    trailing operand with a matching block argument and (dimensionless, since
    the op is a rank-0 scalar) argument_shardings entry, rewrites every
    in-body occurrence to that block argument, and erases the now-dead
    op(s). A kernel with no such op is left untouched.

    Expected to run after distributed-per-device-lowering (where the op is
    introduced) and before distributed-annotate-kernel-latency (where
    kernel modules are built).
  }];
}

def AnnotateKernelLatencyPass
    : Pass<"distributed-annotate-kernel-latency", "::mlir::ModuleOp"> {
  let summary = "Annotates every op of every local-size distributed.kernel "
                "body with its single-device latency, from the cost backend "
                "the physical mesh's device_target names.";
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect", "mlir::func::FuncDialect"
  ];
  let options = [
    Option<"dumpKernelModulesTo", "dump-kernel-modules-to", "std::string", "\"\"",
           "If non-empty, write each kernel's body as a standalone module "
           "(one func.func mirroring the kernel's local-scope ABI) under "
           "this directory, one kernel-<random>.mlir file per kernel, as "
           "the backend receives it. Randomly suffixed rather than indexed "
           "since this pass runs once per search candidate, sharing one "
           "directory across many runs; nothing here needs to map a dump "
           "back to the candidate or kernel that produced it.">
  ];
  let statistics = [
    Statistic<"numBackendAnnotateCalls", "backend-annotate-calls",
              "Number of CostBackend::annotate calls">
  ];
  let description = [{
    By the time this pass runs, distributed-per-device-lowering has already
    divided every kernel's operands/results down to local (per-device)
    sizes, so each kernel body is a plain, unsharded HLO subgraph: the
    single-device program the kernel stands for.

    For each kernel, this pass builds that program as a standalone module
    (buildKernelBodyModule), canonicalizes it and runs CSE, has the
    CostBackend registered for the unique physical mesh's device_target
    annotate it (CostBackend.h), and splices the result back into the
    kernel (spliceKernelBodyModule). Annotated modules are cached in the
    context's CostCache, keyed by the backend, its target and the simplified
    module, so identical kernels, within one module or across search
    candidates, reach the backend once. Afterwards
    every op of every kernel body carries distributed.latency, which is
    what the search prices kernel ops from. A device_target with no
    registered backend is an error.
  }];
}

def DropIdentityCollectivesPass
    : Pass<"drop-identity-collectives", "::mlir::ModuleOp"> {
  let summary = "Drops distributed.Collective ops that perform no real "
                "communication.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    Runs canonicalize-axis-maps as an internal sub-pass to put every
    distributed.Collective's mapping into maximal one-to-one factor form,
    then drops any collective that does no reduction, maps its input mesh
    to a structurally identical output mesh with a fully identity mapping,
    and produces an output type identical to its own input -- i.e. one that
    performs no real communication. Each such collective's
    distributed.Await uses are replaced directly by its own input_object.
  }];
}

def DistributedSearchStrategiesPass : Pass<"distributed-search-strategies", "::mlir::ModuleOp"> {
  let summary = "Searches for distribution strategies mapping logical axes to physical execution";
  // Every dialect any pass in buildDistributedSearchLoweringPipeline
  // (cloneAndApplyDecisions runs it in a nested PassManager for dump-best and
  // check-parts) could ever need must be loaded here, not left to that nested
  // run's own dependent-dialect preloading:
  // this pass's runOnOperation() is already inside the outer PassManager's
  // multi-threaded execution context by the time it starts, and MLIR
  // disallows loading a not-yet-loaded dialect at that point (it either
  // hard-errors or deadlocks contending on the same thread pool).
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect", "enzyme::axis::AxisDialect",
    "sdy::SdyDialect", "stablehlo::StablehloDialect", "mlir::func::FuncDialect"
  ];
  let options = [
    Option<"dumpKernelModulesTo", "dump-kernel-modules-to", "std::string", "\"\"", "If non-empty, write each kernel the search lowers to price it, as a standalone module of its per-device body, under this directory. A kernel already priced for another plan is not lowered again, so it is written once. Useful for measuring how many distinct kernel shapes a real search actually visits. Default: \"\"">,
    Option<"dumpBest", "dump-best", "bool", "false", "Print the lowered IR of the best search candidate, with its rollout time and sum of part prices, for debugging. Default: false">,
    Option<"disableVerifier", "disable-verifier", "bool", "true", "Disable the MLIR verifier when binding decisions onto, and running the internal lowering pipeline on, candidate clones (dump-best and check-parts), for runtime reasons. Default: true">,
    Option<"logProgress", "log-progress", "bool", "false", "Log one line of the search's counters once it ends. Default: false">,
    Option<"memoryCapacity", "memory-capacity", "uint64_t", "0", "Bytes one device holds, in place of the physical mesh's device_memory_capacity; 0 keeps the mesh's. Under a capacity each plan's record carries its overflow: the bytes past the capacity at the fullest point of its memory account (main's arguments throughout, each kernel's results until their last reader, the output of each edge that moves data from the first point after the edge to its last use), and plans that overflow less rank first, then by time. log-progress then logs a memory line, and Main/info.json gains lns.memory. Default: 0">,
    Option<"memoryScreen", "memory-screen", "std::string", "\"dominance\"", "Which children a search under a memory capacity rolls out. dominance: not a child whose memory account overflows more than the current plan's record, which would lose to it whatever its time; it is answered by a stand-in that loses every comparison, and checked again if met again. The search makes the same moves as with off for as long as both run, each screened child saving its rollouts, so under a finite search-rollouts it makes more moves. Check-parts and fail-on-bad-candidate see only the plans rolled out, so they can meet different plans than with off. off: every child. Ignored without a capacity. log-progress's memory line and Main/info.json's lns.memory count the plans screened, those screened again when met again, and those rolled out after screening. Default: dominance">,
    Option<"memoryEntry", "memory-entry", "std::string", "\"fit\"", "How a search under a memory capacity picks its start and restart plans. fit: the start plan is nothing sharded if its memory account fits, else, as every restart's plan, an entry plan: random plans, each relieved toward (1 - memory-margin) of the capacity by placing digits (one axis, or two axes an edge relates, into a group, evicting the group's members in conflict with them) that lower the summed excess the most; the first that fits the capacity, else the one of least excess. It draws entry-draws plans, or one after an entry plan none of whose draws fit, until a draw fits again. off: as without a capacity. Ignored without a capacity. log-progress's memory line and Main/info.json's lns.memory count the entry plans that fit and don't, their draws, relief steps and evictions, and log-progress gives the start plan. Default: fit">,
    Option<"entryDraws", "entry-draws", "unsigned", "4", "The most random plans an entry plan draws (memory-entry=fit). Must be positive. Untuned. Default: 4">,
    Option<"memoryMargin", "memory-margin", "double", "0.02", "Relief aims at (1 - memory-margin) of the capacity, so that the plans it makes fit with room; a plan is still ranked by its overflow against the capacity itself. In [0, 1). Ignored without a capacity. Untuned. Default: 0.02">,
    Option<"memoryRepair", "memory-repair", "std::string", "\"pressure\"", "Whether a search under a memory capacity draws the pressure repair, which places the destroyed plan's wanted digits, relieves it (as entry plans are relieved), fills it by the greedy repair and relieves it again if the fill broke the aim. pressure: while the current plan is feasible and its memory account overflows the capacity, every move draws it, aimed at (1 - memory-margin) of the capacity, until a child's account overflows no less than its parent's, whether or not the child is feasible or screened; that stall lasts until the current plan overflows less, or the search restarts, and the moves draw among the repairs as without a capacity meanwhile. While the current plan fits but its account's peak is above the target, a move draws it with chance pressure-band-share, aimed at the capacity. Otherwise the moves are as without a capacity, drawing no other random number. off: never. Ignored without a capacity. log-progress's memory line and Main/info.json's lns.memory count the pressure repairs, their relief steps and evictions, their children whose account fits, the stalls, and the moves made from a feasible plan over the capacity and, with a positive share, in the band. Default: pressure">,
    Option<"pressureBandShare", "pressure-band-share", "double", "0", "The chance a move from a plan that fits the capacity but whose memory account peaks above (1 - memory-margin) of it draws the pressure repair (memory-repair=pressure). In [0, 1]. Untuned. Default: 0">,
    Option<"memoryCheck", "memory-check", "bool", "false", "Debug check of the memory account: on every evaluated plan, at its record binding, compares each kernel step's operand and result tiles and each edge's copy with the plan's parts, a difference failing the search. Builds the account without a capacity too. Default: false">,
    Option<"failOnBadCandidate", "fail-on-bad-candidate", "bool", "true", "Fail this pass outright the first time any plan the search evaluates fails (one of its kernels can't be lowered for pricing, one of its collectives can't be planned, or its parts can't be read), printing the cause and the plan's uid (its parts are available through --set-distributed-logging=root=<dir>). Setting this to false is a debugging opt-out: a failing plan is instead counted infeasible and failed, the search routes around it, and the count is shown under log-progress. A binding a plan's walk can't price fails the pass naming the plan and the binding, with no candidate log; with false it rates infinite and is counted as a bad trial, shown under log-progress and in Main/info.json's lns.bad_trials. Default: true">,
    Option<"searchRollouts", "search-rollouts", "unsigned", "2000", "The budget, in rollouts: a new plan's start binding takes one and its binding walk one per trial binding; a plan met before costs none; the last move and its restart may spend past it. Must be positive. Untuned. Default: 2000">,
    Option<"bindingWalk", "binding-walk", "bool", "true", "Walk each new plan's binding from its start binding (binding-start) on the critical-path model, rolling out each descent's end, and points halfway back when it loses. The best binding rolled out is kept. false rolls each plan out once, at its start binding. Default: true">,
    Option<"bindingStart", "binding-start", "std::string", "\"assignment\"", "The binding a new plan is first rolled out under and its walk starts from. assignment: the linear assignment of the plan's groups to mesh digits, each group charged, on each mesh digit of its prime, the time its share of the plan's communication takes on that digit's link, the events read at the median link; first-fit where every mesh digit of each group's prime has the same link, or where the plan's parts or events can't be read at the median link. first-fit: the first free mesh digits. Main/info.json's lns.assignment counts the plans solved, skipped and fallen back, and the solved ones moved off first-fit. lns.median_part_cache counts its median reads' hits and misses. Default: assignment">,
    Option<"partCache", "part-cache", "std::string", "\"on\"", "How a plan's parts are read. Each kernel's and edge's core (what its price and events read) is cached for the search; full parts (slots, assignments, layouts) are read only for the candidate log, check-parts, memory-check and the answer, under the mesh digits bound to the logical axes the op reads, and checked against their cores. on: an ordinary kernel's core is cached under which of its digits share a mesh digit and their primes, which is what its price reads; derivation units, term kernels and edges under the mesh digits bound to their logical axes. positional: every core under the mesh digits bound to the logical axes its op reads. off: every plan's parts are read fresh. check: as on, and every cache hit is also read fresh and compared, a difference failing the search. Main/info.json's lns.part_cache counts the hits and misses, in all and for kernels and edges apart, and the detail reads. Default: on">,
    Option<"searchMoves", "search-moves", "unsigned", "5000", "The cap on moves (one destroy and one repair each), since a search circling among plans met before spends no rollouts. Untuned. Default: 5000">,
    Option<"destroyFraction", "destroy-fraction", "double", "0.3", "A move unshards between 1 and this share of the current plan's sharded digits. In (0, 1]. Untuned. Default: 0.3">,
    Option<"patience", "patience", "unsigned", "30", "Moves without a new best before the search restarts from a random plan. Untuned. Default: 30">,
    Option<"lnsDestroys", "lns-destroys", "std::string", "\"random,blamed,opportunity,color-group,operator-neighborhood\"", "The destroys a move draws among, uniformly, as a comma list. random: a uniform sample of the current plan's sharded digits. blamed: a sample biased toward digits of low net score: the compute a digit saves on the critical path less the delay its communication causes critical kernels; an infeasible current plan, which has no scores, gets random's sample. opportunity: for an unsharded digit with no legal group, the members of one group of its prime that conflict with it (the group whose conflicting members' net scores sum least), removed so that the repair first places the digit there; the digit is drawn biased toward high estimated gain less the net scores given up; it is available only when some digit is blocked with such a group, and an infeasible current plan gets random's sample; its opportunity costs count in Main/info.json's lns.estimates. color-group: every digit of a uniformly drawn group. operator-neighborhood: every sharded digit a uniformly drawn kernel's slots read. fix: a Kempe exchange between two groups of one prime that the critical-path model expects to gain from under the inherited binding, taken apart so that the repair first places each moved digit where the exchange sends it; it is available only when some exchange gains more than 1e-9 of the current plan's model time, and its exchanges are ranked only when it is drawn. An unavailable draw is counted (lns.destroys.<kind>.unavailable) and another destroy drawn, spending no move. An unknown, empty or repeated name is an error, and so is a list of destroys that can be unavailable (opportunity, fix) only. Main/info.json's lns.destroys counts each kind's uses. Default: every destroy but fix">,
    Option<"lnsRepairs", "lns-repairs", "std::string", "\"random,greedy,regret\"", "The repairs a move draws among, uniformly, as a comma list. random: a uniform number of uniformly drawn digits added at uniformly drawn legal groups. greedy: the digit and group of highest estimated gain, one at a time while it is positive, now and then (5%) the second best instead, when it also gains. regret: one at a time, among the digits whose best estimated gain is positive, the one whose best group gains most over its second best, into its best group. The estimates count kernel time saved on the current plan's critical steps and communication added on every step, each event timed alone; Main/info.json's lns.estimates counts the gains and cpu_seconds.estimates their CPU. An unknown, empty or repeated name is an error. Main/info.json's lns.repairs counts each kind's uses. Default: every repair">,
    Option<"searchSeed", "search-seed", "unsigned", "0", "Random seed of the search, so a run is reproducible from its command line. Default: 0">,
    Option<"unitPlans", "unit-plans", "std::string", "\"fixed\"", "Where a derivation unit's plan, and so its price, comes from: 'fixed' (the first string of its operator that dominates its contract, priced term by term) or 'sparse' (each unit priced by a sparse deriver over segment plans within unit-budget-doublings, read from an archive of first answers per mask, one at the mesh's own links and one at the median link; a plan is infeasible only where a budget is below a unit's tile, a unit with no derivation unit is a bad candidate, and any other failure to price a unit (the deriver's, a budget that never fits, an archived price its terms disagree with) fails the search as a fault of the pricing, at either link; the best plan is the answer; the repairs' gain estimates read units through the median archive; lns.units counts each archive's answers and their widenings per read of a unit (part-cache=check re-reads included, and a unit read again widens again), its keys and its deriver's work, lns.cpu_seconds.units.sparse their CPU, and lns.winner_units gives each unit of the answer with its plan text; the answer's unit plans are kept in the cost cache, where distributed-manifest-units with unit-plans=sparse and the same unit-budget-doublings reads them in the same context). Under sparse, dump-best lowers the winner's units as the search priced them. Default: fixed">,
    Option<"checkUnitPrices", "check-unit-prices", "bool", "false", "Debug check under unit-plans=sparse: each unit the search prices at the mesh's own links is compared with its plan text priced afresh with positional atom keys, and a difference fails the search. Default: false">,
    Option<"atomKey", "atom-key", "std::string", "\"on\"", "unit-plans=sparse: how the sparse derivers' atom ledgers key the terms and relayouts they price (lns::AtomKeyOptions): 'on' shares one price per canonical key, 'off' keys atoms by position, and 'check' also prices every atom a canonical key answered by its positional key and fails the search on any difference. 'check' changes only the search's time; 'off' can also change which first answers the derivers find (it keys the archives' answers and the estimates the derivers choose layouts by), and so the result. Default: on">,
    Option<"unitBudgetDoublings", "unit-budget-doublings", "int", "1", "unit-plans=sparse: a unit's byte budget per device is its unreplicated tile times 2^r, a stand-in for a device's capacity, floored at what the unit is handed and widened until its deriver has a plan (Main/info.json's lns.units.widened counts the doublings); below 0 every unit refuses and the plan is infeasible. Within -62 to 62. Untuned. Default: 1">,
    Option<"forcePartKeyFault", "force-part-key-fault", "std::string", "\"\"", "Debug only, for tests of how a part-cache difference fails the search: 'kernel' or 'edge' leaves the key axis of highest index out of the key of every kernel's or every edge's core, so that a hit may be stale. It needs a comparison of cores with fresh reads, else it is an error: part-cache=check, which compares every hit, or part-cache=on or positional with a candidate log (set-distributed-logging), memory-check or check-parts, whose detail reads compare each record's cores. Default: none">,
    Option<"forcePricingFault", "force-pricing-fault", "std::string", "\"\"", "Debug only, for tests of how a pricing fault fails the search. Under unit-plans=sparse: forces every comparison of one pricing check to disagree, as if the pricing were wrong: 'atom-key' (the derivers' atom ledgers, with atom-key=check also given) or 'sparse-reprice' (a unit's archived plan priced again against its archived price). A suffix '@start', '@candidate' or '@estimate' confines it to the start bindings' assignments, the candidates' parts or the gain estimates; a comparison made and memoized in an earlier phase is not made again, so a confined check reaches only the comparisons first made in its phase. A check that can never fire is an error: its plans or mode not given, or a phase the search's other options leave without unit prices ('@start' under binding-start=first-fit, '@estimate' without an opportunity destroy, a greedy or regret repair). Any fault fails the search, whatever fail-on-bad-candidate says. Default: empty (none)">,
    Option<"checkParts", "check-parts", "std::string", "\"\"", "Debug check of the search's pricing: for the first N plans evaluated with a feasible record ('all' for every one; empty for none), at each one's record binding, compares the parts the plan was priced from (each kernel's slots and assignment, each edge collective's layouts and normal form) with the same parts read from the plan's IR with its decisions applied and its units manifested. The two readings price through the same cache, so prices are not checked independently. A unit's term kernel that holds only its term must also cost the term's price, within 1e-6 relative (lns::pricesAgree), since under atom keys that price may come from another placement's kernel. A difference fails the search, or with fail-on-bad-candidate off is warned about, counted as failed and makes the plan infeasible. Units are manifested as the winner's lowering manifests them (unit-plans, unit-budget-doublings); under unit-plans=sparse each checked plan's unit plans are kept in the cost cache for this, as the answer's are, and a unit's relayouts are compared by whether they move something and their cost, not their layouts. A plan whose units the manifest doesn't lower yet (it reports 'not yet implemented', as for a sparse plan that isn't a chain) can't be checked: it draws a warning and stays a candidate. The readings comparison is the hard check; the check also lowers the plan up to and including kernel inlining, sums its kernels' distributed.latency and its collectives' planCollective durations, and remarks the leaf's sums against them with their deltas. The sum delta is only remarked, since the lowering can legitimately change the program the leaf prices: FuseCollectives (which can merge chains), MergeAdjacentTrivialKernels and a boundary chain sunk into its consumer (which can duplicate it). Default: empty">
  ];
}

def MakeReplicationsExplicitPass
    : Pass<"distributed-make-replications-explicit", "::mlir::ModuleOp"> {
  let summary = "Makes every distributed.Collective's mesh bookkeeping "
                "explicitly cover every physical mesh axis.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    A distributed.Collective's input_mesh/output_mesh/mapping are only
    required to account for whichever physical axes they actually mention --
    a physical axis absent from input_mesh entirely is well-defined (the
    value is uniformly replicated across it) but that meaning is only
    recoverable by reasoning about the whole module's PhysicalMesh from
    outside the collective op itself. This pass makes that meaning explicit
    once: for every physical axis of the module's PhysicalMesh missing from
    a collective's input_mesh or output_mesh, it inserts an explicit
    ReplicationAxis factor (and a matching identity Replicate->Replicate
    mapping pair) so every axis of the whole mesh is always directly
    represented on both sides, and downstream passes never need to infer
    replication from omission.
  }];
}

def AtomizeCollectivesPass
    : Pass<"distributed-atomize-collectives", "::mlir::ModuleOp"> {
  let summary = "Rewrites every distributed.Collective into atomic form: one "
                "factor per mesh atom, atom-to-atom mapping pairs.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    Rewrites every distributed.Collective into atomic form. A collective is
    atomic when:

      * every mesh atom appears once in input_mesh and once in output_mesh,
      * every mapping pair is one piece: one factor to one factor, or, for
        an indivisible piece (3*2 against 2*3, where no cut makes the two
        sides agree), one run of atom factors to another, and
      * on each axis, any two factors the collective mentions (mesh,
        reduction or mapping) are either equal or disjoint.

    An atom is a piece of an axis that no factor of the collective cuts
    further. The rewrite asserts its own result is atomic
    (isCollectiveAtomic in CollectiveAtoms.h); nothing in the IR marks a
    collective as atomic for other passes to check.

    Expects distributed-make-replications-explicit to have run. A collective
    with no common atom basis (cuts on an axis that do not nest, such as 2
    and 3 on an axis of 6) is left unrewritten with a remark; the pass still
    succeeds, since such a collective is an infeasible sharding candidate
    rather than a bug.
  }];
}

def FuseCollectivesPass
    : Pass<"distributed-fuse-collectives", "::mlir::ModuleOp"> {
  let summary = "Fuses a distributed.Collective with the collective that "
                "consumes its result, e.g. reduce + slice into a "
                "reduce-scatter.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    Fuses a pair of collectives (C1, C2) where C2's input_object is C1's
    result (through C1's single Await) and nothing else uses that result,
    repeating until no pair fuses so chains collapse. The fused collective
    reads C1's input, produces C2's output type, and is atomic (the pass
    asserts this, see isCollectiveAtomic in CollectiveAtoms.h). This makes
    role combinations reachable that two separate collectives never show,
    such as reduce-scatter (an all-reduce followed by a slice).

    The pair is resolved into one shared atom space in which C1's output tile
    and C2's input tile are the same axes, so the two are cut consistently
    even when they were written with different factorizations. Composition is
    then per atom:

      * a pair (L1 -> R1) of C1 and (L2 -> R2) of C2 with R1 the same digit as
        L2 compose to (L1 -> R2); a replicate digit composes like any other,
      * C1's reduced atoms stay reduced, and a C2 reduced atom is followed
        back through the C1 pair that produced it, whose source becomes
        reduced (C2 must not reduce an atom C1 produced from a replicate,
        which the pass asserts),
      * C1 and C2 reductions are merged into one group with one body.

    A pair is left alone, with a remark on C2 saying why, when C1's result has
    another user, the reduction bodies are not the same recognized kind, a C2
    reduction traces back to a device-local tile atom of C1's input (the model
    only reduces over mesh atoms), the two collectives touch different mesh
    axes, the joint atom space cannot be built, or a mapping pair has an
    indivisible piece in the joint space (composition relates atoms one to
    one).

    Expects distributed-make-replications-explicit to have run, so that every
    mesh atom appears on both sides of both collectives. Idempotent.
  }];
}

def ScoreExportedProgramPass
    : Pass<"distributed-score-exported-program", "::mlir::ModuleOp"> {
  let summary = "Prices an exported per-device StableHLO program, from any "
                "partitioner, under the search's cost model and writes a JSON "
                "report.";
  let description = [{
    Reads a module holding a distributed.PhysicalMesh and one per-device
    entry function, as every partitioner's executors run it, and prices it
    the way the search prices its own plans: compute through the CostBackend
    the mesh's device_target names, communication through the collective
    planner. The program is left unchanged; the pass works on a copy.

    Preparation, on the copy:
      1. Every func.call into the entry is inlined.
      2. CSE, then canonicalization with region simplification off.
      3. What it can't price is diagnosed as an error: stablehlo.while,
         stablehlo.case and stablehlo.if (whether the index depends on
         partition_id or on data), a call left after inlining, a collective
         kind without a normal form, and non-static shapes.

    Compute is cut, in program order, into regions between collectives and
    their first receives, each priced as a kernel and deduplicated
    (ExportedRegions.h). Collectives are decoded from their device ids onto
    the mesh's digits and planned (HloCollectiveDecoding.h).
    Nothing at the program's boundary is priced: arguments arrive in each
    partitioner's layout, as the executors time them.

    The report (schema "enzymexla.exported-score/1", times in seconds, bytes
    per device) gives:
      - the headline, the overlap makespan: the rollout's simulation of the
        regions on the device's stream in program order, each collective's
        chain running in the background from where the program issues it,
        once its operands have arrived, until the region at or after its
        first receive waits for it;
      - the serial sum: the timeline's regions and collectives each timed
        alone, with nothing overlapped, so it bounds the makespan. A
        collective's time alone includes its traffic through the memory
        channel, which its planned price leaves out;
      - compute by op class, and collectives grouped by kind, digits and
        bytes with their serial and exposed time (the part that delays
        compute);
      - the top regions by time times multiplicity, and the backend's
        invocations and cache hits;
      - peak memory per device over the regions in program order, with and
        without donating the arguments the program returns updated, against
        the mesh's device_memory_capacity. Whether a peak fits is reported
        and never enforced;
      - with reference-seconds, the heavy tier the regions would take: a
        region is big-ticket when its latency times the number of regions
        sharing its price reaches heavy-share times the reference, and each
        big-ticket price is one heavy invocation. Every region is still
        priced by the mesh's backend.

    With reference-only the pass reports only the reference: the roofline
    time of the entry's ops (the frontend program, unsharded) over the mesh's
    device count, the number the pipeline passes back as reference-seconds.

    With graph, the same run also writes the program it priced as a
    dependency graph (schema "enzymexla.exported-graph/1", ExportedGraph.h):
    its regions with their prices and modules, its collectives with their
    decoded groups and the planner's chains, and the edges the overlap
    timeline reads. A simulator trace writer reads it.

    With modules, it writes each distinct region's module to that directory
    as <module id>.mlir (ExportedModules.h): the @kernel the backend priced,
    without the optimization barriers that start it and annotated with each
    op's latency, in the calibration harness's kernel form, listed in
    manifest.jsonl. Regions share a module by modules-key: pricing, the
    scorer's normalized pricing key, or text, the exact module. Without
    normalize-offsets the pricing key is the text key.

    The report is the same with or without the graph and modules.

    Output paths: an empty report, or report=-, prints the report to stdout;
    graph=- prints the graph to stdout, so the report then needs a path, and
    the graph and report can't name the same file.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect", "mlir::stablehlo::StablehloDialect"
  ];
  let options = [
    Option<"report", "report", "std::string", "\"\"",
           "Path of the JSON report; empty or '-' prints it to stdout">,
    Option<"top", "top", "unsigned", "20",
           "How many regions the report's top list holds">,
    Option<"entry", "entry", "std::string", "\"\"",
           "The per-device entry; empty takes @main_per_device, else @main">,
    Option<"referenceSeconds", "reference-seconds", "double", "0.0",
           "The heavy tier's reference: the workload's unsharded roofline "
           "time per device, from a reference-only run; 0 reports no tier">,
    Option<"heavyShare", "heavy-share", "double", "0.001",
           "The heavy tier's threshold as a share of reference-seconds">,
    Option<"referenceOnly", "reference-only", "bool", "false",
           "Report only the reference time of the entry and stop">,
    Option<"normalizeOffsets", "normalize-offsets", "bool", "true",
           "Share prices among regions equal up to the values the cost "
           "backend's prices don't depend on (CostBackend::"
           "normalizeForPricing; for the roofline, slice and pad offsets and "
           "constant values); false shares them only among equal texts">,
    Option<"graph", "graph", "std::string", "\"\"",
           "Path of the program's dependency graph (JSON); '-' prints it to "
           "stdout, and empty writes none">,
    Option<"modules", "modules", "std::string", "\"\"",
           "Directory to write each distinct region's module to, with "
           "manifest.jsonl; empty writes none">,
    Option<"modulesKey", "modules-key", "std::string", "\"pricing\"",
           "What makes two regions one module: `pricing`, the scorer's "
           "normalized pricing key, or `text`, the exact module">
  ];
}

def PrintComputeCostPass
    : Pass<"distributed-print-compute-cost", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the roofline compute cost of each op in "
                "every distributed kernel body as remarks.";
  let description = [{
    Each costed op gets a remark with its flops, bytes and roofline time, and
    the module gets a summary remark. The device's peak rates come from the
    unique physical mesh's device_flops and device_mem_bandwidth, else abstract
    defaults; the options override both. See ComputeCost.h for the model.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let options = [
    Option<"flops", "flops", "double", "-1.0",
           "Peak FLOP per time unit of one device; negative uses the mesh's "
           "device_flops">,
    Option<"memBandwidth", "mem-bandwidth", "double", "-1.0",
           "Peak memory bytes per time unit of one device; negative uses the "
           "mesh's device_mem_bandwidth">
  ];
}

def PrintCostBackendsPass
    : Pass<"distributed-print-cost-backends", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the device_target names of the cost "
                "backends linked into this binary as a remark.";
  let description = [{
    Optional backends register themselves when their library is linked, so
    the list depends on the build flags (src/enzyme_ad/jax/BUILD).
  }];
}

def PrintCollectivePlanPass
    : Pass<"distributed-print-collective-plan", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports each atomic collective's normal form "
                "(mesh atom roles and primitive) as remarks.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let options = [
    Option<"chain", "chain", "bool", "false",
           "Also report the decomposition of each collective into primitive "
           "steps with their footprints">,
    ListOption<"bandwidths", "bandwidths", "double",
               "With chain: bandwidth per physical mesh axis; the mesh's "
               "axis_bandwidths (else 1) when omitted">,
    Option<"disableAllToAll", "disable-all-to-all", "bool", "false",
           "With chain: do not offer all-to-all, so tile-to-tile atoms use "
           "gather + local slice">,
    Option<"disableReduceScatter", "disable-reduce-scatter", "bool", "false",
           "With chain: do not offer reduce-scatter, so reduced atoms "
           "scattering onto a tile atom use all-reduce + local slice">,
    Option<"disableRelayVariants", "disable-relay-variants", "bool", "false",
           "With chain: decompose mesh-coupled components only by the "
           "half-split, without fused exchanges, path closures or "
           "conjugations">,
    Option<"disablePeelVariants", "disable-peel-variants", "bool", "false",
           "With chain: do not offer a peel for a (Reduced, Replicate) atom, "
           "so it is always a flat all-reduce">,
    Option<"groupedSteps", "grouped-steps", "bool", "true",
           "With chain: also offer steps that advance several units of one "
           "kind on one physical axis at once (all-gather, all-to-all, "
           "all-reduce, reduce-scatter); false offers single-atom steps "
           "only">,
    Option<"kOrder", "k-order", "int64_t", "-1",
           "With chain: run the heuristic step orderer, expanding only the "
           "top N ranked candidates at each state (N = 1 is the narrowest). "
           "It ranks the lowest size tier, a higher-tier group that a "
           "lowest-tier step contests (right after that step), then steps "
           "that make a waiting unit ready. The chain is then chosen by its "
           "completions: at each state, every candidate the orderer ranks is "
           "priced by that budgeted search from the state it leads to, and "
           "the cheapest is taken; if that exceeds max-states, the budgeted "
           "search's own chain is taken. Negative leaves the orderer off "
           "(exact search)">,
    Option<"kVariant", "k-variant", "int64_t", "-1",
           "With chain: keep only the top N non-baseline variants of each "
           "component; negative leaves it unlimited. Enables the orderer's "
           "budget like k-order">,
    Option<"maxStates", "max-states", "int64_t", "-1",
           "With chain: give up after expanding more than N decomposer "
           "states; negative leaves it unlimited. Enables the orderer's "
           "budget like k-order">,
  ];
  let description = [{
    Emits one remark per distributed.Collective describing its
    NormalizedCollective: each mesh atom with its (in, out) roles and the
    communication primitive those roles call for, the tile atoms, the input
    payload size in bytes, and each reduction group's kind. Does not change
    the IR. A collective that is not atomic or cannot be resolved gets a
    remark saying so; run distributed-atomize-collectives first. A collective
    with an indivisible piece also gets a remark, since atomizing does not
    remove that piece.

    With chain=true, a second remark per collective gives the chain the
    decomposer chose (each step's kind, atoms, payloads, latency, per-axis
    volume and demand, and duration), the outcome of the independent
    semantic check of that chain, and the SSA ports that attach the chain to
    the surrounding program. Costs use the uniform defaults of
    MeshCostParams over the mesh axes' extents, with the bandwidths option
    overriding per-axis bandwidth. disable-all-to-all and
    disable-reduce-scatter exercise the gather + slice and all-reduce + slice
    alternatives, which the search selects only where they are cheaper (for
    example a gather that unblocks a slice, which then shrinks the payload of
    a later gather).
    disable-relay-variants restricts mesh-coupled components to the
    half-split so the baseline can be compared with the cheaper variants.
    disable-peel-variants restricts a (Reduced, Replicate) atom to the flat
    all-reduce so that baseline can be compared with the peel.
    grouped-steps (on by default) lets one collective advance several atoms
    of one physical axis, priced over the product of their extents.
    k-order, k-variant and max-states supply a PlanBudget to the decomposer;
    giving any of them (a nonnegative value) switches the heuristic step
    orderer on, with the unset ones unlimited. Without any, the search is
    the exact one.
  }];
}

def CheckCollectiveMemoPass
    : Pass<"distributed-check-collective-memo", "::mlir::ModuleOp"> {
  let summary = "Debug pass: compares the collective memo's price with the "
                "decomposer's on every atomic collective.";
  let description = [{
    For each distributed.Collective that normalizes (run
    distributed-atomize-collectives first), plans it with the exact
    decomposer at the physical mesh's cost parameters, prices the same
    collective through the collective memo (see Dialect/Distributed/
    CollectiveMemo.h), and compares the two. A collective whose memo price
    differs from the plan's by more than `tolerance`, relatively, gets a
    remark with both prices and the relative error. With report-all, every
    collective gets a remark with its canonical key, the class that priced it
    (frontier or greedy), both prices and the relative error. The IR is left
    unchanged.

    Frontiers are memoised in the context's CostCache, so a mask seen before is
    a hit, which -mlir-pass-statistics counts along with the frontier sizes.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let options = [
    Option<"tolerance", "tolerance", "double", "0.001",
           "Relative error above which a collective is reported as a "
           "mismatch">,
    Option<"reportAll", "report-all", "bool", "false",
           "Report every collective, not only mismatches">,
  ];
  let statistics = [
    Statistic<"numChecked", "collectives-checked",
              "Collectives priced by both the decomposer and the memo">,
    Statistic<"numFrontierClass", "frontier-class",
              "Collectives priced from a frontier">,
    Statistic<"numGreedyClass", "greedy-class",
              "Collectives priced by the greedy orderer">,
    Statistic<"numMismatches", "mismatches",
              "Collectives whose memo price is off by more than the tolerance">,
    Statistic<"numMemoHits", "memo-hits",
              "Frontier lookups answered by the cache">,
    Statistic<"numMemoBuilds", "memo-builds",
              "Frontiers built because the cache had none">,
    Statistic<"numBuiltPlans", "built-frontier-plans",
              "Plans summed over the frontiers built">,
    Statistic<"largestFrontier", "largest-frontier",
              "Plans of the largest frontier built">,
    Statistic<"numUnplannable", "unplannable",
              "Collectives that did not normalize or plan">
  ];
}

def PrintGrammarOperatorsPass
    : Pass<"distributed-print-grammar-operators", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports each op's grammar operator description "
                "(kind, operator axes, base signature) as remarks.";
  let description = [{
    One remark per op that recognize() describes:

      grammar <kind> axes <operator axes> signature [<one per axis>] params ...

    Ops described through their Shardy rule have kind `sdy.<op name>`. The
    program is left unchanged.
  }];
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
  let options = [
    Option<"canonical", "canonical", "bool", "false",
           "Also print the description with its axes canonicalized "
           "(canonicalizeAxes)">,
    Option<"shardingTypes", "sharding-types", "bool", "false",
           "Also print the sharding types of each operator axis (the kind's "
           "shardingTypes hook, or those derived from the signature for an "
           "sdy. kind), and for each registered grammar term">,
  ];
}

def PrintKernelCostsPass
    : Pass<"distributed-print-kernel-costs", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the cost of each distributed kernel's "
                "lowered single-device program as remarks.";
  let description = [{
    Prices each distributed.DistributedKernel through KernelCostQuery, which
    lowers the kernel alone, as distributed-per-device-lowering would, and
    sums the cost backend's latencies of its ops. One remark per kernel:
    `kernel cost <nanoseconds> slots <canonical slots>` (with ` plan fixed`,
    ` plan explored` or ` plan sparse <plan>` after the slots for a
    derivation unit, the sparse plan in formatSegmentPlan's form), where the
    canonical slots are the part of the kernel's slots that its lowering
    depends on (see canonicalSlots in KernelCostQuery.h). A kernel that can't
    be lowered is an error carrying the lowering's own diagnostics, and fails
    the pass.

    The IR must be bound (every factor physical or device-local) and not yet
    lowered. It is left unchanged. Kernels share the context's CostCache, so a
    kernel with the same canonical key as an earlier one is a cache hit, which
    -mlir-pass-statistics counts.

    A kernel marked distributed.derivation_unit is priced from the plan the
    unit-plans option names, as the search would price it.

    A kernel carrying `distributed.kernel_chunk = {slot = s, factor = f}` is
    priced as one chunk along factor `f` (major-first) of its slot `s`, a
    device-local factor whose extent is the chunk count: lowered alone on a
    copy of the mesh with a chunk axis holding that factor (see ChunkAxis.h).
    Its remark's slots are the chunk's, the factor a mesh digit.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect", "mlir::stablehlo::StablehloDialect",
    "mlir::sdy::SdyDialect"
  ];
  let options = [
    Option<"unitPlans", "unit-plans", "std::string", "\"fixed\"", "Where a derivation unit's plan comes from: 'fixed', 'explored' (the cheapest plan of its explore key at the contract's binding) or 'sparse' (see distributed-search-strategies for the others). Under 'sparse' each unit is priced by the first answer of a sparse deriver of its own at the mesh's own links, within unit-budget-doublings; the remark names its segment plan. Default: fixed">,
    Option<"checkUnitPrices", "check-unit-prices", "bool", "false", "Under unit-plans=explored or sparse, check each unit's price against its plan priced part by part, a difference failing the unit's pricing; under sparse, its segment plan priced afresh. Default: false">,
    Option<"unitBudgetDoublings", "unit-budget-doublings", "int", "1", "Under unit-plans=sparse: a unit's byte budget is its unreplicated tile times 2^r, floored and widened as in distributed-search-strategies; below 0 every unit refuses. Within -62 to 62. Default: 1">,
    Option<"dumpKernelModulesTo", "dump-kernel-modules-to", "std::string", "\"\"", "If non-empty, write each kernel module lowered on a cache miss, simplified, as a new file under this directory (see KernelCostQuery). Default: \"\"">
  ];
  let statistics = [
    Statistic<"numKernelQueryHits", "kernel-query-hits",
              "Kernels whose price was in the cache">,
    Statistic<"numKernelQueryMisses", "kernel-query-misses",
              "Kernels lowered and priced afresh">
  ];
}

def PrintOpAssignmentsPass
    : Pass<"distributed-print-op-assignments", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the TermAssignment read from each "
                "kernel, kernel body op and collective as remarks.";
  let description = [{
    Reads the TermAssignment of each op below from the IR. The IR must come
    after refine-partitioning-slots and before the passes that fold
    device-local digits away (see Dialect/Distributed/OpAssignments.h). One
    remark per:

      - distributed.DistributedKernel: `kernel assignment {...}`, over its
        arguments and yielded values;
      - body op of a kernel with distributed.argument_shardings:
        `assignment {...}`;
      - distributed.Collective: `collective assignment {...} reduced [digits]`
        with the input layout as the only input and the output layout as the
        only output.

    Each assignment is printed with printTermAssignment and read back with
    parseTermAssignment, which must agree (asserted). A reading that fails is
    an error and fails the pass. The IR is left unchanged.
  }];
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
}

def LowerGrammarTermPass
    : Pass<"distributed-lower-grammar-term", "::mlir::ModuleOp"> {
  let summary = "Test pass: lowers one grammar term under a TermAssignment "
                "to a per-device program behind a global XLA entry.";
  let description = [{
    Finds the one GrammarTerm carrying a `distributed.term_assignment`
    attribute (see parseTermAssignment), lowers it with its kind's base case,
    and replaces the module's functions by:

    - `@main_per_device`, the term's per-device program at local shapes;
    - `@main`, the global-shaped entry XLA compiles with SPMD partitioning.
      It wraps the per-device program in the sharding custom calls
      distributed-to-stablehlo uses: each argument is relaid into a tile-major
      boundary tensor, tiled by the held mesh digits, and entered into the
      manual program, and the results leave the same way. Arguments and results
      of `@main` are replicated, so XLA does the slicing and gathering.

    enzymexlamlir-opt registers the test kinds `test_scale` (parts read off
    its lowering), `test_negate` (hand-written parts) and `test_shift` (a
    cyclic shift, which communicates) for exercising the harness. Every kind
    is lowered by its base case; `print-parts` prints its parts, the
    hand-written ones when it has them and otherwise those read off its
    lowering (partsOf). The PhysicalMesh is erased from the output unless the
    lowering left other distributed ops, such as the collectives of a relayout
    or a held srt_swap, which `lower-collectives` lowers to StableHLO.

    The lowering builds device ids for the StableHLO communication its base
    case emits, and the pass fails unless each such op's ids agree with its
    `distributed.communication` summary (checkCommunicationIds).

    A term also carrying `distributed.term_chunk` (see parseChunk) is lowered
    as one chunk `j` of `k` along the digit the attribute names on each
    tensor, which must be independent (termChunkRejection): on a copy of the
    mesh with a chunk axis holding that digit (see ChunkAxis.h), the
    per-device program reading the partition id `id·k + j`. `@main` then
    takes and returns chunk `j`'s tensors, and a mesh the lowering's
    collectives still name is the chunk mesh. `print-parts`, `check-parts`
    and `lower-collectives` reject a chunk.
  }];
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect",
    "stablehlo::StablehloDialect",
    "func::FuncDialect",
  ];
  let options = [
    Option<"checkParts", "check-parts", "bool", "false",
           "Fail unless the kind's parts equal those read off its lowering "
           "(partsByLowering)">,
    Option<"printParts", "print-parts", "bool", "false",
           "Print the kind's parts to stderr, one entry per part">,
    Option<"mutate", "mutate", "std::string", "\"\"",
           "Deliberately break the test, to see the checks catch it: "
           "`lowering` adds one to every output of the lowering; `part` "
           "alters the first part (a kernel's result shape, or a "
           "collective's payload), and `drop-part` drops the last part, "
           "before check-parts compares them; `communication-ids` retargets "
           "the first communication op's first pair across a digit its "
           "summary doesn't declare, before its ids are checked">,
    Option<"exposeReplicas", "expose-replicas", "bool", "false",
           "Give each output of @main a leading dimension over the mesh "
           "digits the output doesn't hold, so every replica's copy is "
           "returned, not one per replica group">,
    Option<"lowerCollectives", "lower-collectives", "bool", "false",
           "Lower the collectives the term's lowering emitted to StableHLO "
           "(distributed-lower-collectives) and drop the axis values left "
           "unused, so the result holds no distributed ops">,
  ];
}

def PrintAtomKeysPass
    : Pass<"distributed-print-atom-keys", "::mlir::ModuleOp"> {
  let summary = "Debug pass: groups test-harness terms by their canonical "
                "atom keys.";
  let description = [{
    Reads every GrammarTerm carrying a `distributed.term_assignment` attribute
    (parseTermAssignment, as distributed-lower-grammar-term reads its one
    term), in IR order, and reports one remark per term:

      atom key: group <g>
      atom key: group <g> form <f> payload <bytes>

    the second for a relayout term. A group is a distinct AtomKey among the
    module's terms, numbered by first appearance, and a form a distinct
    relayout form. A non-relayout term is keyed by termAtomKey, its digit
    roles read from its own roles with the kind's peeled batch axes as batch;
    a relayout term by relayoutAtomKey from its input to its output, which
    must be factored alike. Link classes are the term mesh's at its
    PhysicalMesh's cost parameters.

    `reductions=off` keys every term positionally (every reduction Off), so
    the groups show what the canonical keys merge.

    With `check`, every reduction is in Check mode and each term is also
    priced through one AtomLedger on the module's cost setup (its one
    PhysicalMesh, at that mesh's cost parameters): a term whose key the
    ledger already holds is priced again by its positional key (a relayout
    from its own normal form) and compared. The first difference is an error
    on its term and fails the pass. Otherwise one remark per group of two or
    more assignments, then the ledger's counters:

      atom key: group <g>: <k> assignments, one price
      atom ledger: term misses <n> relayout form misses <n> relayout size
          misses <n> hits <n> checks <n>

    Malformed options and assignments are errors and fail the pass. The IR
    is left unchanged.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect"
  ];
  let options = [
    Option<"reductions", "reductions", "std::string", "\"on\"",
           "`on` applies every key reduction, `off` none">,
    Option<"check", "check", "bool", "false",
           "Price every term through an AtomLedger with every reduction in "
           "Check mode; a merged assignment pricing differently from its "
           "positional key is an error">,
  ];
}

def PrintUnitPlansPass
    : Pass<"distributed-print-unit-plans", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the fixed plan of each derivation unit "
                "as remarks.";
  let description = [{
    For each distributed.DistributedKernel marked distributed.derivation_unit,
    reads the contract of its body op from the kernel's slots, chooses its
    plan (choosePlan in UnitPlan.h) and prices it as the search does
    (KernelCostQuery). One remark per unit:

      unit plan: contract <string> chose <index>: <string> by <derivation>
          cost <nanoseconds>
        term <i> <kind>: <input placement> -> <output placement> cost <ns>

    where `chose base:` replaces `chose <index>:` when the base string
    dominates the contract and places (the plan is then the single base-case
    term), a placement lists each dimension's digit extents, a held digit
    suffixed `@<mesh digit>`, and the unit's cost is the sum of its terms'. A
    unit with no plan or no price is an error carrying the reason (e.g. no
    string, base or frontier, dominates its contract), and fails the pass.

    The IR must be bound (every factor physical or device-local). It is left
    unchanged.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect", "mlir::stablehlo::StablehloDialect",
    "mlir::sdy::SdyDialect"
  ];
}

def PrintGeneralPlansPass
    : Pass<"distributed-print-general-plans", "::mlir::ModuleOp"> {
  let summary = "Debug pass: materializes a chosen derivation of one operator "
                "and prices it at given holdings, reported as a remark.";
  let description = [{
    The module holds one operator of a registered grammar kind (a
    program-form distributed.Term, or an op a registered recognizer
    describes, such as a complex fft) and one PhysicalMesh. The operator's
    derivation is chosen step by step (`derivation`) and materialized into an
    instance of the operator, batch included (GeneralPlan.h). Its plan digits
    are the derivation IR's atoms cut to primes, and its mesh digits each
    physical axis's primes; the mesh digits of extent at least 2 are the ones
    a holding lists.

    `derivation` lists the steps in pre-order, separated by `,`: `base`,
    `<rule>` (choice 0) or `<rule>:<choice>`, each rule step followed by the
    derivations of the terms it builds, in IR order. The default is `base`.

    With `mode=describe`, one remark:

      general plan: derivation <derivation>
        mesh digits: <i> = axis <a> stride <s> extent <e>; ... held: [<i> ...]
        term <t> <kind> from <step>: inputs [tensor <n>, ...]
            outputs [tensor <n>, ...] key <key>
        tensor <n> = term <t> output <p>: dim <d> [d<id>(<extent>, axis <a>)
            ...] ... batch [d<id>(<extent>) ...]

        boundary input <p> = tensor <n>: dim <d> [d<id> ...] ...
        boundary output <p> = tensor <n>: dim <d> [d<id> ...] ...
        relayout term <t>: d<id>->d<id> ... [d<id> ...]->[d<id> ...]

    listing the terms and the tensor nodes in IR order. `from` is the rule
    step the term is an occurrence of, `operator` for the base derivation. A
    tensor node is listed at the term position that writes it, or a boundary
    input at the first that reads it: its role dimensions there, major-first,
    each digit with the term's operator axis it belongs to, then its batch.
    The boundary lines give each input and output of the operator per logical
    dimension, in the operator's own order, as its plan digits major-first.
    Each relayout line pairs its input plan digits with the output plan digits
    they become, dimension by dimension; a dimension whose sides are cut into
    different extents is printed as its two digit lists.

    With `mode=price`, `holdings` holds every tensor node, the boundary ones
    included, so the plan has no end relayouts: per node in IR order,
    separated by `;`, the plan digit each held mesh digit holds or `-`,
    separated by `,`. Each term is assigned the holdings of its tensor nodes
    (assignGeneralTerm), so a layout changes only across a relayout. One
    remark:

      general plan: derivation <derivation>
        term <t> <kind> cost <ns>
          part <part>
        term <t> <kind> refused: its base case does not admit <in> -> <out>
        total <ns>

    with each part as print-parts prints it (printPart). `holdings` may hold
    several plans separated by `|`: they share the derivation, and each
    plan's lines follow a `plan <i>` line, in order. Terms are priced as
    KernelCostQuery::priceTerms prices a unit's: a relayout by the collective
    between its layouts (relayoutForm), planned and priced at the mesh's cost
    parameters (priceForm); any other term by priceKindTerm, through its
    lowering: a local lowering is one kernel module annotated by the cost
    backend, and a lowering that communicates is cut at its collectives, each
    priced by priceForm and each local run between them a kernel module.
    The parts listed are the kind's (partsOf). With `dump-kernel-modules-to`,
    each kernel module a term is priced by is written there. A term whose base
    case doesn't admit its assignment is refused and the others are still
    priced; the total is then `inf: <n> terms refused`. A pricing failure is
    an error, with no remark.

    Malformed options are errors and fail the pass. The IR is left unchanged.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect", "mlir::stablehlo::StablehloDialect",
    "mlir::sdy::SdyDialect"
  ];
  let options = [
    Option<"mode", "mode", "std::string", "\"describe\"",
           "`describe` prints the materialized derivation; `price` prices it "
           "at `holdings`">,
    Option<"derivation", "derivation", "std::string", "\"base\"",
           "The derivation's steps in pre-order, separated by `,`: `base`, "
           "`<rule>` or `<rule>:<choice>`">,
    Option<"holdings", "holdings", "std::string", "\"\"",
           "Per tensor node in IR order, separated by `;`: per held mesh "
           "digit, the plan digit it holds or `-`, separated by `,`. Several "
           "plans are separated by `|`">,
    Option<"dumpKernelModulesTo", "dump-kernel-modules-to", "std::string",
           "\"\"",
           "If non-empty, write each kernel module a term is priced by under "
           "this directory (dumpKernelModule)">,
  ];
}

def PrintPlanDigitsPass
    : Pass<"distributed-print-plan-digits", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the plan search's view of the program "
                "and, given a plan, its legality, id and canonical binding, "
                "the plan's leaf, its events, their rollout, its "
                "single-digit edits, its binding walk and its unbound "
                "events.";
  let description = [{
    Reads the program as the plan search does (lns::DigitProgram) and reports
    it as remarks. On each logical axis the search sees, in its order:

      logical axis <i>: primes [<p> ...] conflicts [<j> ...]

    where the conflicts are the axes whose digits may not share a mesh digit
    with its own, itself included. On the physical mesh, one remark:

      mesh digits
        mesh digit <m>: physical axis <a> stride <s> prime <q> link class <c> term mesh index <t>

    where the term mesh index is the digit's index in refineToPrimeMesh's
    mesh, which also holds a digit for each extent-1 physical axis.

    With `plan`, one remark on the module:

      plan [<group> ...]: legal | illegal: <reason>
        id [<group> ...]
        canonical binding [<m> ...]

    where a group prints as `<prime>:{<axes>}`, the plan in the order given,
    its id in canonical order. `id` is printed only for a legal plan, and
    `canonical binding` only with `binding` as well.

    A malformed option is an error that fails the pass: a number that doesn't
    parse, a group prime that is not prime, an axis or mesh digit out of
    range, an axis repeated within a group, `binding` without `plan`, a
    binding not of one mesh digit per group, a mesh digit bound twice, or a
    mesh digit whose prime is not its group's. Without `leaf`, the IR is left
    unchanged.

    With `leaf` (which needs a legal `plan` and a `binding`, else it is an
    error), the bound plan is written as the factors of each logical axis
    (lns::leafBindingsOf) and priced as a search leaf, in one more remark:

      leaf
        logical axis <i>: [<extent>@<mesh digit>, ..., <extent> local]
        cost: kernels <ns> collectives <ns> | unpriceable: <reason>

    Its parts are then compared with those read from a clone of the module
    with the plan applied and its derivation units manifested by their fixed
    plans, giving the remark `leaf parts match the applied IR` or an error
    listing the differences. Writing the leaf adds a GetPhysicalMeshAxes to
    the module when none is left.

    With `moves` (which needs a legal `plan`, else it is an error), one more
    remark on the module gives the plan's single-digit edits (lns::addable,
    lns::add, lns::drop) and its first-fit binding (lns::firstFitBinding),
    groups indexed as the plan was given and `new` standing for a new group:

      moves
        sharded [<axis>@<group> ...]
        addable axis <i> prime <q>: groups [<g> ... new]
        add axis <i> prime <q> at <g|new>: <plan id>
        drop <axis>@<group>: <plan id>
        first-fit binding [<m> ...]

    with an `addable` line per unsharded digit that has a legal group, an
    `add` line per such digit and group, and a `drop` line per sharded digit,
    dropped alone. Plan ids print as the `id` line does. The first-fit
    binding gives one mesh digit per group of the plan's id, in id order, so
    two group orders of one plan print the same binding.

    With `part-keys` (which needs a legal `plan` and a `binding`, else it is
    an error), one more remark on the module gives the key the plan search's
    part cache stores each kernel's core under (lns::OpAxes, lns::PartCache) at
    the bound plan, a line per PreparedProgram kernel:

      part keys
        kernel <k>: ordinary|positional axes [<a> ...] key [<n> ...]

    where an ordinary kernel's key is lns::kernelKey's and a positional one's
    (a derivation unit or a term kernel) lns::placementKey's, both printed
    flat.

    With `machine`, one more remark on the physical mesh gives the machine
    the search shares out (lns::Machine), built with `vector-width` and
    `event-memory-factor`:

      machine
        link <a>: bandwidth <B/ns> B/ns round latency <ns> ns in flight <n|unbounded>
        memory: bandwidth <B/ns> B/ns event factor <f>
        device: flops <per ns> per ns launch latency <ns> ns vector width <n> capacity <bytes>|none
        mesh digit <m>: link <a> level <a> shared []
        median link: bandwidth <B/ns> B/ns round latency <ns> ns

    with a link line per physical axis, giving the most collectives in flight
    on it, and a mesh digit line per mesh digit. The capacity is
    `memory-capacity`, else the mesh's device_memory_capacity.
    The median link line is left out on a mesh without mesh digits. A zero
    `vector-width` or a negative or non-finite `event-memory-factor` is an
    error that fails the pass.

    With `order`, one more remark on the module gives the order one device
    runs the program in (lns::ProgramOrder), call sites unrolled, a line per
    step:

      order
        step <i>: kernel <k> call <c> inputs [<j> ...]
        step <i>: edge <e> call <c> inputs [<j> ...]
        step <i>: end call 0 inputs [<j> ...]

    where <k> and <e> index PreparedProgram's kernels and edges, <c> is the
    call instance (0 for main, then one per call in walk order), and each
    input is the step producing an operand, followed by `#<r>` when it is the
    step's result <r> other than 0, or `input` for a program input.

    With `schedule`, one more remark per distributed function body, in module
    order, gives the body's sections (SectionGraph) in their order and the
    measure of that order:

      schedule @<function>: peak held <bytes> B
        section <i>: kernel | unit | call @<callee>
        edge <j>|input -> <i>: head start <n>[ tight]

    The peak is the most bytes held while one section runs: a section's
    result from its section to its last reader (to the end when returned),
    the body's arguments throughout, all at global static bytes. An `edge`
    line is given per producer and reader linked through a collective, by
    reader, then producer: the head start is the number of sections between
    them (before the reader, for an input), and `tight` marks an edge that no
    other section can sit between in any order. A top-level op with a region
    other than a kernel, a call or a collective is an error.

    With `events` (which needs a legal `plan` and a `binding`, else it is an
    error), the bound plan is priced as `leaf` prices it and the events it
    forces in that order (lns::boundEvents) are reported in one more remark on
    the module, with the sum of their times alone (lns::aloneSeconds):

      events
        event <i>: kernel step <s>[ term <t>[ piece <p>]] seconds <ns> bytes <b> inputs [<j> ...] carries [<digit> ...]
        event <i>: <kind> step <s>[ term <t>[ piece <p>]] chain <c> latency <ns> ns volume [<axis>:<bytes> ...] digits [<m> ...] after <j>|input carries [<digit> ...]
        events alone <ns> ns, sum of parts <ns> ns

    where <s> is the step of the `order` lines, <t> a unit's term, <p> the
    piece of a communicating kind term the event is part of, <c> the
    position in the collective's chain, the volume lists the physical axes
    the step moves bytes on, and `after` names the event that supplies the
    data. `carries` lists the digits the event can be chunked along
    (lns::assignCarries), each `<a>@<stride>x<extent>` for a digit of
    logical axis <a> at that stride within it, or `u<p>@s<s>x<extent>` for a
    class private to the unit of step <s>, named by its lowest plan digit
    <p>. Kernels and edges carry digits under any plan source; among units,
    only the terms of fixed-plan units carry digits, and not a
    communicating term's pieces.
    Times are nanoseconds. A remark `events match the sum of parts`
    follows when the two sums differ by at most half a nanosecond per
    communication event (the rounding of each step's price) plus 1e-9 of the
    larger sum's magnitude (floating-point summation), else a warning gives
    both. A
    plan with a rejected kernel or unit or an unplannable collective gives
    the remark `events infeasible: <reason>` instead.

    With `chunk-prices` (which needs `events`), one more remark gives the
    price of one chunk of each requested event along a digit it carries
    (lns::ChunkPricer::perChunk):

      chunk prices
        event <i> <digit>: kernel over-k <ns>[ query <ns> agrees|differs | query rejected: <reason>]
        event <i> <digit>: collective chunk <ns> ns [<step>; ...] whole <ns> ns [<step>; ...]

    A kernel event's chunk is its time over the digit's extent; with
    `chunk-query` the kernel, or the unit's term, is also priced by the cost
    query lowered at the chunk's placement, and `agrees` says the two agree
    within a relative 1e-6. The query is the reference: the time over the
    extent is exact only when every op's cost falls by the extent at the
    chunk tile. It is too cheap when an op is paid whole by every chunk (an
    init value, a communicating term's latency) and too dear when an op
    shrinks or vanishes at the chunk tile (the chunk digit's per-element
    index decode becomes scalar, a transpose becomes a reshape). A
    communication event's chunk is its collective re-planned at the chunk's
    payload, at the link parameters the whole was priced at, beside the
    whole collective, each step
    `<kind> in <bytes> out <bytes> <ns> ns`. Asking for a digit the event
    doesn't carry is an error. A plan whose events are infeasible gets no
    chunk prices.

    With `memory` (which needs a legal `plan`, else it is an error), one more
    remark on the module gives what one device holds under the plan
    (lns::MemoryAccount), at each point of the program order: each kernel
    step, then `end`.

      memory: capacity <bytes>|none
        point <i> step <s>|end: held <bytes> copies [<edge step>:<bytes> ...]
        overflow <bytes> violation <bytes>

    Held counts:
    - main's arguments, at every point;
    - each kernel result, from its step to the last point reading it
      (directly or through edges; `end` reads main's results);
    - the copies listed: the output of each edge that moves data under the
      plan, from the first point after the edge through its last use. A
      kernel or `end` reading it uses it at that point. An edge reading it
      uses it through the first point after that edge if that edge moves
      data, else through that edge's own last use.

    Tiles are global bytes over the primes the plan shards of each logical
    axis. The overflow is the most held less the capacity, and the violation
    the sum of each point's excess, both at least 0; the line is left out
    without a capacity. With `memory-check`, the plan is bound at `binding`
    (first-fit without one), and its parts' operand and result tiles and
    identity edges are compared with the account, giving the remark `memory
    matches the parts` or an error listing the differences.

    With `relieve` (which needs `memory` and a capacity, else it is an
    error), one more remark gives the plan search's relief of `plan` toward
    (1 - `memory-margin`) of the capacity (lns::relieve): each placement, of
    one axis or a related pair into a group, with the group's members it
    evicts, largest relief of the summed excess over the target first, then
    fewest evicted, then the gain the repairs' estimate gives with every step
    counted, until the plan reaches the target or nothing relieves.

      relief of <plan> to <target>
        place <axis>:<prime>[,<axis>:<prime>] in <group>|new[ evicting [<axis> ...]] relief <bytes>
        fits|unfit <plan>

    With `rollout` (which needs a legal `plan` and a `binding`, else it is an
    error), those events are timed on one device by the fluid simulation
    (lns::rollout), communication overlapping compute, and one more remark on
    the module gives the time beside the leaf's sum of parts and when each
    kernel event ran:

      rollout time <ns> ns, sum of parts <ns> ns[, overflow <bytes>]
        model time <ns> ns critical [<i> ...]
        op <i>: step <s>[ term <t>[ piece <p>]] start <ns> finish <ns> delay <ns> slices [<j>: <ns> ...][ delays [<a>@<g>:<ns> ...]]
        event <j>: start <ns> finish <ns> exposed <ns> owners [<a>@<g>:<fraction> ...]
        rollout critical [<i> ...]

    where <i> is the kernel's event (the `events` lines' index), <s> and <t>
    as there, the overflow (given under a capacity) is the memory account's,
    and the delay is what waiting and sharing cost the kernel
    beyond its time alone. The slices split the delay by the communication
    event <j> responsible, and an `event` line is given per communication
    event with some exposed time (its share of the kernels' delays). An
    event's owners are the sharded digits it moves off its mesh digits,
    reduces over, or places there from a frozen argument (lns::eventOwners):
    logical axis <a> in group <g>, groups indexed as `plan` gives them, with
    the fraction of the event each owns to two decimals. A kernel's `delays`
    share its slices out over their events' owners (lns::delaysByOwner),
    given when some slice is owned; both list digits by group, then axis. The
    model line gives the critical-path model (lns::criticalPathModel), the
    same events timed alone except that links take them in turn under the
    in-flight rule, and the events on its critical path, by event index; the
    `rollout critical` line gives the rollout's own critical path
    (lns::CostRecord::criticalPath). Times are whole nanoseconds. A last
    remark `rollout matches|is below|is above the sum of parts` compares the
    time with the sum of parts, within the tolerance of `events`' check. An
    infeasible plan gives the remark `rollout infeasible: <reason>` instead.

    With `heuristics` (which needs a legal `plan` and a `binding`, else it is
    an error), the rollout's record gives the credit and blame of each sharded
    digit (lns::creditAndBlame), as the plan search's blamed destroy ranks
    them, in one more remark on the module:

      heuristics
        digit <a>@<g>: credit <ns> blame <ns> net <ns>
        step <s>: unsharded <ns> sharded <ns> critical <0|1>

    with digits named as `rollout`'s `delays` name them, by group, then axis,
    and a `step` line per kernel step (a kernel or a unit) in program order:
    its kernel events' seconds under the nothing-sharded plan and under
    `plan`, and whether one of them is on the rollout's critical path. A
    critical step's saving (unsharded less sharded) is split evenly over the
    sharded digits of its slots' axes as their credit; each critical kernel's
    delays by owner are their blame; net is credit less blame. Values print
    to six significant digits. When the nothing-sharded plan is infeasible,
    each step line says `no baseline` in place of its unsharded seconds and
    no digit earns credit. An infeasible plan gives the remark
    `heuristics infeasible: <reason>` instead.

    With `fixes` (which needs a legal `plan` and a `binding`, else it is an
    error), the plan search's fix destroy ranks the bound plan's Kempe
    exchanges (lns::rankFixes) in one more remark on the module:

      fixes model <ns>
        <score> chain <size>: <changed plan> binding [<m> ...]

    with the plan's model time (lns::criticalPathModel) at `binding`, then a
    line per exchange scoring above 1e-9 of it, best first: its score (that
    model time less the changed plan's at its binding), its chain size, the
    changed plan's groups in the parent's order with a new group last, and
    its binding inherited from `binding` in canonical form. Values print to
    six significant digits. Parts are read as `walk` reads them.

    With `gains` (which needs a legal `plan` and a `binding`, else it is an
    error), the plan is rolled out at `binding`, and the digits of `remove`
    are taken out of it (lns::takeOut) to give a draft whose groups keep their
    mesh digits of `binding` as hints. `remove` lists `<axis>@<group>`
    digits, groups indexed as `plan` gives them; an unsharded or repeated
    digit, or text that doesn't parse, is an error. One more remark on the
    module gives what the plan search's repairs estimate (lns::GainEstimator):

      gains draft [<group> ...] hints [<m>|- ...] model <ns>
        <axis>:<prime> into <g>|new: gain <ns> saved <ns> added <ns> model <ns>
        <axis>:<prime> regret <ns> best <ns> into <g>|new
        opportunity <axis>:<prime>: value <ns> clear <g> blockers [<a>@<g> ...]

    The header's model is the critical-path model (lns::criticalPathModel) of
    the draft at its first-fit binding at the mesh's own links. Per digit the
    draft can take (lns::addable), a line per legal group gives its gain, the
    critical kernel time it saves and the communication it adds, and that
    model time less the model time of the draft with the digit added; then
    a `regret` line gives the best gain less the second best (less 0 with
    one group), the best gain and its group (lns::regret). An `opportunity`
    line follows per digit of `plan` with no legal group that some group of
    its prime could take once cleared (lns::opportunityDigits): the cleared
    group, of `plan`, whose blockers have the least summed net score, and
    the digit's gain there less that net (lns::opportunityCost). Credit,
    blame and net are `heuristics`' and the critical steps those its `step`
    lines mark; for an infeasible plan every step counts as critical and no
    `opportunity` line is given. Estimates read parts at the median link
    through a part cache. A gain is `unpriceable` when a part it reads can't
    be priced, and a model `infeasible` when either plan is. Values print to
    six significant digits.

    With `walk`, the binding walk (lns::mcpWalk) runs on `plan`, which must be
    legal, or on the plan without groups when `plan` is unset; it starts from
    `binding`, or from the first-fit binding without one, and one more remark
    on the module gives it:

      walk start [<binding>] rollout <ns> ns model <ns> ns
        path <d>: [<binding>] model <ns> ns
        trial [<binding>] rollout <ns> ns kept|lost
      walk end [<binding>] rollout <ns> ns, <t> trials, <r> ratings

    with a `path` line per point of descent <d>, in order, followed by the
    trials rolled out on that path. Bindings print canonical, as `binding`
    takes them; times are whole nanoseconds (`inf` for an infeasible plan),
    the model's as lns::criticalPathModel gives them, and <r> counts the
    walk's price calls. Parts are read and rolled out as `rollout`
    does; a part that can't be read makes its binding infeasible.

    With `unbound-events` (which needs a legal `plan` and no `binding`, else
    it is an error), the plan's events before it has a binding
    (lns::unboundEvents) are reported in one more remark on the module: the
    plan bound first-fit, its parts priced with every physical axis at the
    median link, and each communication step's rounds and bytes shared out
    over the groups on the mesh digits it covers (split evenly, or for a
    step on several physical axes, each axis's over the groups on it):

      unbound events binding [<m> ...] median link: bandwidth <B/ns> B/ns round latency <ns> ns
        event <i>: <as the `events` lines>
          shares [<g>: <rounds> rounds <bytes> B ...]

    where the binding gives each group's mesh digit in the order `plan` lists
    its groups, <g> indexes those groups, and a `shares` line follows each
    communication event (empty for a step on no group's mesh digit). Event
    latencies and volumes are the median link's. An infeasible plan gives
    the remark `unbound events infeasible: <reason>` instead.

    With `assignment` (which needs a legal `plan` and no `binding`, else it
    is an error), the plan's starting binding (lns::assign) is reported in
    one more remark: its parts read under its first-fit binding at the median
    link, each group charged on each mesh digit of its prime the time of its
    unbound shares there (lns::assignmentCharges), and each prime's groups
    assigned to mesh digits by lns::hungarian:

      assignment solved|fallback: <reason>, links differ|alike, first-fit [<m> ...] binding [<m> ...]
        group <g> <prime>:{<axes>}: [<m>: <ns> ...]

    with a `group` line per group when solved, its prime's mesh digits
    rising. Bindings are canonical and list each group's mesh digit in the
    order `plan` lists its groups. A plan whose parts can't be read or whose
    unbound events are infeasible falls back to first-fit, with the reason.
    Alike links are solved too: the print never skips them.

    With `hungarian`, whether or not a `plan` is given, the solver's answer
    on the given matrix is reported as

      hungarian [<column per row> ...] total <cost>

    An empty `hungarian` value leaves the option unset. A ragged or empty
    matrix (such as `;`), more rows than columns, or an entry that is not a
    finite number is an error.
  }];
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect", "enzyme::axis::AxisDialect",
    "sdy::SdyDialect", "stablehlo::StablehloDialect", "mlir::func::FuncDialect"
  ];
  let options = [
    Option<"plan", "plan", "std::string", "\"\"",
           "Groups separated by `;`, each `[<prime>:]<axis>,...` with prime 2 "
           "when omitted; an empty entry is an empty group. `none` is the "
           "plan of no groups, sharding nothing.">,
    Option<"binding", "binding", "std::string", "\"\"",
           "Comma-separated mesh digit indices, one per group of `plan`; "
           "`none` binds the plan of no groups.">,
    Option<"leaf", "leaf", "bool", "false",
           "Write the bound plan of `plan` and `binding` as a leaf, price it, "
           "and check its parts against the IR with the plan applied.">,
    Option<"moves", "moves", "bool", "false",
           "Report the single-digit edits of `plan` and its first-fit "
           "binding.">,
    Option<"partKeys", "part-keys", "bool", "false",
           "Report the key the plan search's part cache stores each "
           "kernel's core under, at `plan` and `binding`.">,
    Option<"machine", "machine", "bool", "false",
           "Report the machine the plan search reads from the physical mesh.">,
    Option<"order", "order", "bool", "false",
           "Report the order of steps one device runs the program in, with "
           "each step's producers.">,
    Option<"schedule", "schedule", "bool", "false",
           "Report, per distributed function body, its sections, its peak "
           "held bytes at global sizes and its candidate edges with their "
           "head start and tightness.">,
    Option<"events", "events", "bool", "false",
           "Report the events the bound plan of `plan` and `binding` forces, "
           "and check their times alone against its sum of parts.">,
    Option<"chunkPrices", "chunk-prices", "std::string", "\"\"",
           "With `events`, report the price of one chunk of events along "
           "digits they carry: `all` for every digit of every event, or "
           "comma-separated `<event>:<digit>` with the digit as `carries` "
           "prints it. Empty reports none.">,
    Option<"chunkQuery", "chunk-query", "bool", "false",
           "With `chunk-prices`, also price each kernel event's chunk by the "
           "cost query at the chunk's placement.">,
    Option<"rollout", "rollout", "bool", "false",
           "Report the time of the bound plan of `plan` and `binding` when "
           "one device runs its events, beside its sum of parts and its "
           "critical-path model.">,
    Option<"heuristics", "heuristics", "bool", "false",
           "Report the credit, blame and net score of each sharded digit of "
           "the bound plan of `plan` and `binding`, and each kernel step's "
           "saving.">,
    Option<"fixes", "fixes", "bool", "false",
           "Report the Kempe exchanges of the bound plan of `plan` and "
           "`binding` that the critical-path model expects to gain from, "
           "best first.">,
    Option<"gains", "gains", "bool", "false",
           "Report the estimated gain of each digit the draft of `plan` "
           "less `remove` can take, in each of its legal groups, with each "
           "digit's regret and each blocked digit's opportunity cost.">,
    Option<"remove", "remove", "std::string", "\"\"",
           "Comma-separated sharded digits `<axis>@<group>` of `plan` that "
           "`gains` and `repair` take out of it to make their draft; empty "
           "takes none.">,
    Option<"repair", "repair", "std::string", "\"\"",
           "Run the plan search's `greedy` or `regret` repair on the draft "
           "of `plan` less `remove` at `binding`, with skip-best off, and "
           "report each digit it adds with its gain (and regret), why it "
           "stopped and the plan it gives; empty runs none. `pressure` "
           "(which needs a capacity) runs the pressure repair instead, aimed "
           "at (1 - `memory-margin`) of the capacity when `plan` overflows "
           "it, else at the capacity: the draft is relieved, filled by the "
           "greedy repair and relieved again if the fill broke the aim, "
           "and the remark lists each placement and add, then `fits` or "
           "`unfit` against the aim with the plan.">,
    Option<"walk", "walk", "bool", "false",
           "Run the binding walk on `plan` from `binding` (first-fit "
           "without one) and report its path, trials and end.">,
    Option<"unboundEvents", "unbound-events", "bool", "false",
           "Report the events of `plan` before it has a binding, with each "
           "communication step's shares by group.">,
    Option<"assignment", "assignment", "bool", "false",
           "Report the starting assignment of `plan` with its charges by "
           "group and mesh digit.">,
    Option<"hungarian", "hungarian", "std::string", "\"\"",
           "Solve the matrix `<r0c0>,<r0c1>,...;<r1c0>,...` (no more rows "
           "than columns, finite entries) by lns::hungarian and report its "
           "columns and total.">,
    Option<"memory", "memory", "bool", "false",
           "Report what one device holds at each point of `plan` "
           "(lns::MemoryAccount), with its overflow and violation under a "
           "capacity.">,
    Option<"memoryCapacity", "memory-capacity", "uint64_t", "0",
           "Bytes one device holds, in place of the physical mesh's "
           "device_memory_capacity, for `machine`, `memory` and `rollout`; "
           "0 keeps the mesh's.">,
    Option<"memoryCheck", "memory-check", "bool", "false",
           "With `memory`, compare the account with the parts of `plan` at "
           "`binding` (first-fit without one).">,
    Option<"relieve", "relieve", "bool", "false",
           "With `memory` and a capacity, relieve `plan` as the plan "
           "search's entry plans do and report each step.">,
    Option<"memoryMargin", "memory-margin", "double", "0.02",
           "With `relieve` or `repair=pressure`, relief aims at "
           "(1 - memory-margin) of the capacity. In [0, 1).">,
    Option<"vectorWidth", "vector-width", "uint64_t", "1024",
           "The machine's elements per pipelined block; untuned "
           "default. Must be positive.">,
    Option<"eventMemoryFactor", "event-memory-factor", "double", "2.0",
           "The machine's memory bytes per byte of a communication event's "
           "largest volume; untuned default. Must be "
           "finite and non-negative.">,
    Option<"unitPlans", "unit-plans", "std::string", "\"fixed\"",
           "How `events`, `rollout` and `heuristics` price derivation "
           "units: 'fixed' (their fixed plans) or 'sparse' (by the first "
           "answer of a sparse deriver of their own within "
           "distributed-search-strategies' default budget, each price "
           "checked afresh on its unit). 'sparse' goes only with `events`, "
           "`rollout` and `heuristics`.">
  ];
}

def PrintDerivationsPass
    : Pass<"distributed-print-derivations", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports each op's derivation key and its "
                "non-dominated strings as remarks.";
  let description = [{
    One remark per op that describe() describes: its propagation key, then
    each string of the key's set, best first, with the step its witness
    takes (`base`, or `<rule>(<choice>)`):

      derivations of <key>
        0: <string> by <step>

    A key already derived before the op asked for it, by an earlier op or
    pass in the context, is marked `(cached)` after the key, then
    `(truncated)` if its set lost strings to max-set-size (each eviction also
    warns, when the set is derived). The pass shares the context's derivation
    cache at the default max-set-size; any other value derives in a private
    engine over the cache's expander, where only repeats within the run are
    cached. The program is left unchanged.

    With `statistics=1`, a remark on the module counts the work the
    pass's derivations did: keys derived, set lookups with their cache hits
    and misses, rule steps, factor products with the strings they formed, and
    dominance tests. `statistics=2` adds the same counts for each key derived,
    in the order its set was completed.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect"
  ];
  let options = [
    Option<"maxSetSize", "max-set-size", "unsigned", "8",
           "The most strings kept per key and per elimination frontier; 0 "
           "keeps every non-dominated string">,
    Option<"statistics", "statistics", "unsigned", "0",
           "1 reports the work the pass's derivations did; 2 also reports it "
           "per key">,
  ];
}

def PrintStructurePass
    : Pass<"distributed-print-structure", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the lowering-search structure and event "
                "tables of each derivable op's key as remarks.";
  let description = [{
    Reports each op that describe() describes, and each grammar term, as a
    remark on the op. The remark gives the op's propagation key, its number of
    rule steps (applications), and for each application the structure selects
    (at most three per rule, all of a rule's when it has three or fewer), its
    step, its relayout occurrences (breaks) and its classes. A key without
    rule steps gets no such remark. A class lists its role tuple, one entry per
    occurrence of the step (`idle`, `batch`, or `<uses>:<signature kinds>`),
    and per key axis the runs of sub-digits it holds, each written
    `<extent>@<stride>` major-first.

    With `all-applications`, every application is listed with its classes, not
    only the selected ones. With `tables`, each reported op's key whose kind
    is a registered grammar kind also gets a remark with its event table: a
    row per input sub-digit (`<axis>:<extent>@<stride>`) and one for none, and
    a column per output sub-digit and one for none, each entry the fewest
    events or `x` when impossible. With `price-terms`, each reported op's key
    whose kind is a registered grammar kind other than relayout also gets a
    remark with the latency of its base term at the all-local assignment and
    with the first mesh digit holding a batch digit, and, for a twiddle, a role
    digit, priced from the key alone. With `chains`, each reported op's key
    with rule steps also gets a remark with its links and chains at the
    canonical opinion (see `chains` and `constrain` in
    distributed-print-explore).
    The program is left unchanged.
  }];
  let options = [
    Option<"allApplications", "all-applications", "bool", "false",
           "List every application with its classes, not only the selected">,
    Option<"tables", "tables", "bool", "false",
           "Also report each key's event table">,
    Option<"showChains", "chains", "bool", "false",
           "Also report the links and chains of each key's rule steps">,
    Option<"showConstraints", "constrain", "bool", "false",
           "With chains, also report each chain member's assignment from its "
           "anchors">,
    Option<"priceTerms", "price-terms", "bool", "false",
           "Also report the price of each registered key's base term (not "
           "relayout), with nothing held and with the first mesh digit "
           "holding a batch digit or, for a twiddle, a role digit (needs a "
           "unique physical mesh)">,
  ];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect"
  ];
}

def PrintExplorePass
    : Pass<"distributed-print-explore", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the lowering-search explore key of each "
                "derivation unit's operator as remarks.";
  let description = [{
    For each derivation unit, and each op carrying a `distributed.term_assignment`
    dictionary (the test harness form, see parseTermAssignment), reports the
    explore key its assignment gives the op's propagation key, as a remark on
    the op:

      explore key of <propagation key>
        mesh digit <n>: extent <e> in <sub-digit> out <sub-digit>
        legality: admitted | not admitted
        samples <count>
          sample <n>: axes [<physical axis of each mesh digit>]

    The assignment is first refined to a prime mesh. Mesh digits of extent 1 and
    mesh digits holding the op's batch are left out, and the rest are listed in
    canonical order (by extent, then the sub-digit held at the input, then at
    the output; `none` first). A sub-digit is `<axis>:<extent>@<stride>`.
    Legality is whether any derivation of the key admits the two layouts. The
    samples are the bindings of the mesh digits to the physical axes of the op's
    mesh that the search prices the key at. A mesh digit that holds a batch
    digit at one end and anything different at the other is an error. The
    program is left unchanged.

    The key is read under the prime opinion of its unit (see Opinion.h): the
    sub-digits its axes are cut into follow the unit kernel's slots, and are
    the canonical ones for an op outside a kernel. With `opinion` the remark
    also lists it, one line per key axis as its runs of primes major-first
    (`opinion axis 0: [17][2^6]`), after the mesh digits.

    With `chains`, the remark also lists, for each rule step of the key, its
    links and chains. A slice is `d<id>:<extent>` for a whole digit of the step
    and `d<id>[<extent>@<stride>]` for a factor of one:

      chains of <step>
        link <occurrence>: [<slices>] <-> [<slices>]
                              a piece of a dimension an occurrence pairs: the
                              input side's slices and the output side's
        chain [<slices>]      a connected component of factors over the links,
                              each digit refined by the cuts the links put on
                              it; a factor no link touches is a chain of its own
          link <occurrence>: [<factor>] <-> [<factor>]
                              the chain's links over factors, as the graph's
                              links split at the chain's cuts
          anchor <factor> in|out|in+out axis <n> [<sub-digits>]
                              a factor that is a run of the key axis's atoms,
                              and the sub-digits the opinion reads it as
          free [<slices>]     the chain's factors that no anchor holds
          assign <factor> unset|L|[<sub-digits>]
                              with `constrain`, one line per member: `unset`,
                              `L`, or the sub-digits of the key's axis it is
                              held as

    With `proposals`, a key whose ends are admitted and which has rule steps
    also gets the break candidates its charges propose, appended to the remark:

      applications            the key's applications in the charges' order,
                              `expand` for the first `explore-applications`
      slots of <application>  the application's slots: the input and output
                              sub-digit each is, and its class
      pool <n>                every candidate: application, relayout occurrence,
                              the slot each mesh digit holds at the relayout's
                              input (derived) and output (placed), and the
                              excess, the total events the mesh digits need
                              through the relayout
      volumes                 the volume classes the survivors are ranked at:
                              batch multipliers from the target's latency and
                              bandwidth (the key's tile, the payload where a
                              launch equals the volume time, 100 times that),
                              and `batch` as `(unit)` when it is above 1
      survivors <n> at excess <e>
                              the candidates at the least excess, ranked by
                              their surrogate: the mean, over the samples at
                              each volume class, of the relayout's price over
                              the least price among the survivors at that
                              sample (at least 1)
        ratio at batch <b>: ...
                              the same mean per volume class, and at the unit
                              batch when given (reported only)
      chosen <n>              the first `explore-layouts` survivors

    Applications are ordered by the element pricer's charge frontiers (the `all`
    policy, recursive) at `link-price`: fewest held sub-digits the application
    cannot hold first, then least overhead.

    With `frontier`, a key whose ends are admitted and whose kind is a grammar
    kind is also explored (kernels are priced by the term pricer, so the
    module needs a physical mesh with a cost backend), and its frontier is
    appended:

      frontier <n>            the plans kept, ascending by score
        plan <i>: <step>      `base`, or a rule step with its break
          relayout <r> in <slots> out <slots>
          child <occurrence> <kind> plan <j> batch <c>
                              the plan of the child key's frontier that this
                              occurrence uses, priced at <c> times the parent's
                              batch (the occurrence's local batch)
          summary: kernels <ns> collectives <m>
            collective: mesh digits [...] payload <bytes> bytes batch <c>
                              the payload is per batch element; <c> is the
                              collective's local batch, the product of the local
                              batches of the child occurrences it came through,
                              so it is priced at <c> times the requested batch
          U per sample: ...   the summary priced at each sample, in ns, at the
                              key's own tile (batch 1)
          U at binding [...]: the same at the `binding` option's axes
          U at batch <b>: ... the same at each other volume class, and at
                              `batch` when it is above 1
          score: ...          the mean over the key's samples (bindings at
                              each volume class) of the plan's price over the
                              least any plan of the key has there

    In the same run the proposals use the term pricer's all-local prices
    instead of the element pricer.

    `unit-query` reads the op as a derivation unit at its contract (see
    unitQuery) and explores its key, with or without `frontier`. It reports,
    before the frontier,

      unit query
        mesh digit map [...]  the contract's mesh digit of each of the key's
        binding [...]         the physical axis of each of the key's mesh digits
        volume batch <b>      the unit's batch elements per device
        lookup: plan <i> price <ns>
                              the frontier plan with the least U at that binding
                              and volume (lookup), and its U

    An op whose contract no derivation admits is an error, with no remark. With
    `frontier`, `binding` and a `batch` above 1, each plan also lists
    `U of binding [...] at batch <b>`: its U at the `binding` axes and volume
    `batch`.

    `check-u` also explores the key and fails unless every explored plan's
    summary prices as its parts do, at each sample of its key and each volume
    class (and at `batch`). The parts are the kernel, the relayout, and each
    child plan at the binding renamed to the child's mesh digits. It reports
    `check-u: checked`, or `check-u: nothing to check` when there is no plan to
    check.
  }];
  let options = [
    Option<"proposals", "proposals", "bool", "false",
           "Also report the break candidates of keys with rule steps">,
    Option<"exploreApplications", "explore-applications", "unsigned", "3",
           "How many applications, in charge order, are expanded">,
    Option<"exploreLayouts", "explore-layouts", "unsigned", "2",
           "How many candidates are chosen after the filter and ranking">,
    Option<"maskProposalName", "mask-proposal", "std::string",
           "\"class-patterns\"",
           "The policy that proposes which slots a relayout's output holds">,
    Option<"placementName", "placement", "std::string", "\"greedy\"",
           "The policy that places mesh digits on a mask's slots">,
    Option<"linkPrice", "link-price", "double", "2.0",
           "The price of one unit of communication in the charges that order "
           "applications">,
    Option<"frontier", "frontier", "bool", "false",
           "Also explore the key and report its frontier of plans">,
    Option<"frontierSize", "frontier-size", "unsigned", "4",
           "The most plans a frontier keeps">,
    Option<"unitQueryRequested", "unit-query", "bool", "false",
           "Also read the key as a unit's query (key, mesh digit map, "
           "binding, volume) and report the lookup's cheapest plan">,
    Option<"checkU", "check-u", "bool", "false",
           "Explore the key and fail unless U equals the parts' prices at "
           "every sample of every explored plan">,
    Option<"batch", "batch", "int64_t", "1",
           "The requesting unit's batch elements per device, from 1 to 2^32. "
           "Above 1, the survivors' ratios and the frontier's U are also "
           "reported at it, and check-u also checks it">,
    ListOption<"bindingAxes", "binding", "int64_t",
               "With `frontier`, also report U of each plan with the mesh "
               "digits on these physical axes (one per mesh digit)">,
    Option<"showOpinion", "opinion", "bool", "false",
           "Also report the key's prime opinion, one `opinion axis <n>: ...` "
           "line per key axis">,
    Option<"showChains", "chains", "bool", "false",
           "Also report each rule step's links and chains">,
    Option<"showConstraints", "constrain", "bool", "false",
           "With chains, also report each chain member's assignment from its "
           "anchors">,
  ];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect"
  ];
}

def PrintHloCollectivesPass
    : Pass<"distributed-print-hlo-collectives", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports each StableHLO collective decoded onto "
                "the mesh's digits and priced through the planner.";
  let description = [{
    Decodes every StableHLO communication op in the module on the unique
    physical mesh, as the exported-program scoring prices it
    (HloCollectiveDecoding.h), and reports one remark per op:

      <kind> groups <n> digits [(axis, stride, extent) ...][ irregular]
          bytes <b> latency <ns> steps [<kind> axis<a>.x<extent> <ns>, ...]

    With check-summaries, it checks the decoder against what the search's
    own lowering priced, on a lowered module before export: each permute
    carrying a `distributed.communication` summary must decode to the same
    price as its summary, and every other collective, which the lowering
    emits one plan step at a time, must decode to one regular step of its
    own kind on one physical axis. A disagreement is an error on the op;
    otherwise a remark on the module counts the ops checked. The program is
    left unchanged.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let options = [
    Option<"checkSummaries", "check-summaries", "bool", "false",
           "Check the decoder against the lowering's summaries and steps "
           "instead of printing each op">
  ];
}

def PrintExportedRegionsPass
    : Pass<"distributed-print-exported-regions", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the regions of a per-device program "
                "and their backend prices.";
  let description = [{
    Cuts the scoring entry (ExportedRegions.h: `entry`, else
    @main_per_device, else @main) into regions, in program order between
    collectives and their first receives, prices each through the
    CostBackend of the unique physical mesh, and reports a remark at each
    region's first op, in program order:

      region <i> ops <n> inputs <k> outputs <m> latency <ns>
          representative <r> multiplicity <c>

    then one on the module:

      regions <n> unique text <t> normalized <u> invocations <i>
          cache hits <h>

    The entry must be one block without calls. The program is left
    unchanged.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "func::FuncDialect", "stablehlo::StablehloDialect"
  ];
  let options = [
    Option<"entry", "entry", "std::string", "\"\"",
           "The function to cut; empty takes @main_per_device, else @main">,
    Option<"normalizeOffsets", "normalize-offsets", "bool", "true",
           "Share prices among regions equal up to the values the cost "
           "backend's prices don't depend on (CostBackend::"
           "normalizeForPricing; for the roofline, slice and pad offsets and "
           "constant values); false shares them only among equal texts">
  ];
}

def PrintPrimitiveFootprintsPass
    : Pass<"distributed-print-primitive-footprints", "::mlir::ModuleOp"> {
  let summary = "Test pass: prints the closed-form footprint of one primitive "
                "collective as a remark.";
  let options = [
    Option<"kind", "kind", "std::string", "\"\"",
           "One of all-reduce, reduce-scatter, all-gather, all-to-all, "
           "collective-permute, local-slice">,
    Option<"payloadBytes", "payload-bytes", "int64_t", "0",
           "Per-device payload before the step, in bytes">,
    ListOption<"extents", "extents", "int64_t",
               "Extent of each mesh atom the step runs over">,
    ListOption<"axes", "axes", "int64_t",
               "Physical mesh axis of each atom, parallel to extents">,
    ListOption<"bandwidths", "bandwidths", "double",
               "Bandwidth per mesh axis, in bytes/ns; uniform "
               "MeshCostParams::kDefaultBandwidth when omitted">,
    Option<"latency", "latency", "double", "1000.0",
           "Latency of one round on every axis, in nanoseconds">,
    ListOption<"changedFractions", "changed-fractions", "double",
               "Collective-permute only: fraction of devices whose digit "
               "changes, one per atom">,
  ];
  let description = [{
    Builds one PrimitiveStep with the closed-form footprint builders of
    CollectiveCost.h and reports its payloads, latency, per-axis volume and
    demand, and isolated duration as a remark on the module. It exists to
    check the cost formulas against hand-computed numbers.
  }];
}

def TestLnsSimulationPass
    : Pass<"distributed-test-lns-simulation", "::mlir::ModuleOp"> {
  let summary = "Test pass: times a synthetic timeline with the plan search's "
                "fluid simulation and reports the times as remarks.";
  let description = [{
    Reads a timeline from the module's `distributed.test_timeline` string
    attribute, runs lns::simulate on it, and reports, each as a remark on
    the module:

      time <t>
      <name>: start <s> finish <f>[ delay <d>]
      <name>: exposed <x>
      <name>: slices [<event>: <x> ...]
      critical [<name> ...]

    with a start line per activity in statement order (operators add their
    delay), an `exposed` line per event given some of an operator's delay, a
    `slices` line per operator whose delay went to events, splitting it by
    event, and the activities on the critical path in statement order. The
    optional `distributed.test_moments_per_activity` integer attribute sets
    the guard (default 2000).

    The timeline is statements separated by `;`:

      channel <name> <capacity>
      link <name> <capacity> [in-flight <n>]
      op <name> seconds <s> [uses <channel>:<bytes>,...] [after <name>,...]
      event <name> [latency <l>] uses <channel>:<bytes>,... [after <name>]

    Capacities are in bytes per ns, seconds and latencies in ns. A `channel`
    is shared by its users; a `link` serves events under the in-flight rule
    (LnsSimulation.h), at most `n` in flight (no limit without the clause),
    and operators can't use it. Operators run in statement order; `after`
    names earlier activities: what an operator waits on, or an event's one
    supplier. A malformed timeline, or a simulation the guard stops, is an
    error on the module. The program is left unchanged.
  }];
}

def PrintChargesPass
    : Pass<"distributed-print-charges", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the charge frontier of each derivable "
                "op's key as remarks.";
  let description = [{
    Attaches a remark to each op, or grammar term, whose key has derivation
    rules. The remark gives the key and its charge frontier, built at `depth`
    with the frontier policy `policy` and priced by the element pricer (a key's
    element count, a relayout included). Sub-digits are written
    `in/<axis>:<extent>@<stride>` or `out/...` by the side of the key they are
    on.

    - `supported` and `unsupported` list the sub-digits some candidate can
      hold, and the ones none can.
    - Each `level J,K` line is a count of held sub-digits at the inputs and at
      the outputs. It gives the least score over every candidate (the least
      overhead of holding that many supported sub-digits) and the seats at the
      level, the candidates the frontier keeps there, by index.
    - `candidates` also lists each candidate: the step it applies, its support,
      and its items (`compute` and `communication`, each an amount over a set of
      sub-digits, paid once if any of them is held), and its `coefficient`s: per
      sub-digit, the volume and number of the relayouts it takes part in, which
      the items do not use.
    - `blame` also lists, for each candidate, the overhead of holding each
      sub-digit alone (`unsupported` if it cannot be held) and of holding each
      pair of supported sub-digits.
    - `estimates` also lists, for each held sub-digit, its estimate (how many
      held sub-digits the best candidate cannot hold, then its overhead) and
      the key's applications in ascending estimate order.
    - `check-legality` fails unless a sub-digit of extent 2 is supported by
      some candidate exactly when `Legality::admits` the key held at that
      sub-digit alone, at the input or at the output.

    The program is left unchanged.
  }];
  let options = [
    Option<"depth", "depth", "std::string", "\"recursive\"",
           "How far below a key's applications candidates recurse: "
           "recursive or root">,
    Option<"policy", "policy", "std::string", "\"soft-cover\"",
           "The frontier policy that seats candidates: soft-cover, strict or "
           "all">,
    Option<"frontierSize", "frontier-size", "unsigned", "8",
           "The seats per level for the policies that bound them">,
    Option<"linkPrice", "link-price", "double", "1.0",
           "The price of one unit of communication">,
    Option<"maxItems", "max-items", "unsigned", "16",
           "The most compute items, and communication items, a candidate keeps "
           "before merging them">,
    Option<"tolerance", "tolerance", "double", "0.25",
           "The pool tolerance and seating softness, as a fraction of a key's "
           "all-local price">,
    Option<"checkGreedy", "check-greedy", "bool", "false",
           "Fail unless every candidate's greedy scores and pools equal "
           "exhaustive enumeration, on every key the cache builds (children "
           "included) with at most 10 held-able sub-digits per side">,
    Option<"candidates", "candidates", "bool", "false",
           "List each candidate with its support and items">,
    Option<"blame", "blame", "bool", "false",
           "List the overhead of holding each sub-digit and each pair of "
           "supported sub-digits, per candidate">,
    Option<"estimates", "estimates", "bool", "false",
           "List the estimate and application order at each held sub-digit">,
    Option<"checkLegality", "check-legality", "bool", "false",
           "Fail unless the supported sub-digits are those the key's "
           "legality admits held alone">,
    Option<"unitOpinion", "opinion", "bool", "false",
           "Read each derivation unit's body op under the prime opinion its "
           "kernel's slots give its axes (other ops keep the canonical one), "
           "and report it as `opinion axis <n>: ...` lines">,
  ];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect"
  ];
}

def PrintSegmentPlansPass
    : Pass<"distributed-print-segment-plans", "::mlir::ModuleOp"> {
  let summary = "Debug pass: describes a derivation's segment graph and a "
                "segment plan's holdings, and prices the plan, reported as a "
                "remark.";
  let description = [{
    The operator is the body op of the module's one derivation unit
    (distributed.DistributedKernel marked distributed.derivation_unit), at its
    contract, or, without a unit, the module's one operator of a registered
    grammar kind, at a contract that holds nothing (SegmentPlan.h). Its
    derivation (`derivation`, as distributed-print-general-plans reads it, or
    the one `plan` names) is materialized and read as segments. One remark:

      segment graph: derivation <derivation>
        mask digits [<m> ...] frozen [<m> ...]
        segment <s>: terms [<t> ...] tensors [<n> ...] stars <count>
          star [d<id> ...]
        handoff term <t>: segment <s> -> segment <s>
        end input <p> = tensor <n>: segment <s> contract [<cell> ...]
        end output <p> = tensor <n>: segment <s> contract [<cell> ...]
        tie [<t> ...]
        lineage [d<id> ...]

    Terms and tensor nodes are numbered as distributed-print-general-plans
    numbers them. A `star` line lists a star that joins several plan digits,
    one entry per tensor of its segment (`-` where it has none); an end's
    `contract` lists, per mask digit, the contract digit it holds there as
    `<dimension>.<digit>`, or `-`; `lineage` lists each lineage class of
    several digits.

    With `plan` (`<derivation>|<layout>;...`, formatSegmentPlan's form), the
    remark goes on:

      segment plan: <text>
        layout <s>: [star <k>, -, ...]
        tensor <n> holds [d<id> - ...]
        end input <p>: contract <placement> tensor <placement>

    with each tensor's held plan digit per mask digit, and each end's two
    sides. `impose-ties` adds tie classes (`;`-separated, each term indices
    joined by `,`) beside the rules', to exercise ties across a relayout.

    With `mode=price` (default `describe`), the plan is also priced exactly
    through an atom ledger (lns::SegmentPricer), and the remark goes on:

      segment price: total <ns> terms <ns> ends <ns>
        end input <p> cost <ns>
        term <t> <kind> cost <ns>
        end output <p> cost <ns>
        peak: replication <r> bytes <b>
        first-time atoms: terms <n> relayout forms <n> relayout sizes <n>
        estimate before <ns> after <ns>
        estimate violations <n>
        tables at the plan <ns>
        min-sum <ns> enumeration <ns>
        again: total <ns> first-time atoms <n>

    `terms` sums the derivation's terms (handoff relayouts included) and
    `ends` the unit's end relayouts. Then:
    - `first-time atoms` counts the fresh ledger's misses during the first
      estimate and the pricing, including the all-local prices the estimate
      reads;
    - `estimate before` and `after` are the ledger-aware closed form before
      and after pricing (after, every atom is known, so it is the price);
    - `estimate violations` counts first-time atoms whose exact price came
      out below their estimate (beyond pricesAgree), where the estimate was
      not a lower bound;
    - `tables at the plan` reads min-sum tables (SegmentPricer::tables) at
      the plan's own labels; a read differing from the estimate after is an
      error;
    - `min-sum` minimizes min-sum tables by variable elimination
      (lns::minSum), and `enumeration` by visiting every labeling, over
      domains holding, per segment, nothing, the plan's layout, and the plan's
      layout with any one held mask digit cleared; a difference between the
      two, or a minimum that the tables don't give at its own labels, is an
      error. At 50,000 labelings or more it prints `min-sum skipped`;
    - `again` prices the plan a second time.

    `max-bytes` (at least 1) and `max-replicated` bound every tensor node
    (lns::PathBudget). `tile-doublings` instead sets the byte bound to
    lns::tileBudget's, printed before the price as `budget: max bytes <b>`. A plan over the budget, or
    with a term that doesn't admit its assignment, prints `segment price:
    refused: <reason>`. `atom-key` (`on`, `off` or `check`) sets every
    reduction of the ledger's keys (lns::AtomKeyOptions); under `check` a
    difference between a canonical and a positional price is an error. These
    four options go only with `mode=price`.

    Malformed options are errors and fail the pass. The IR is left unchanged.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect", "mlir::stablehlo::StablehloDialect",
    "mlir::sdy::SdyDialect"
  ];
  let options = [
    Option<"derivation", "derivation", "std::string", "\"base\"",
           "The derivation's steps in pre-order, separated by `,`">,
    Option<"plan", "plan", "std::string", "\"\"",
           "A segment plan: `<derivation>|<layout>;...`, each layout its "
           "entries joined by `,`, each a plan digit or `-`">,
    Option<"imposeTies", "impose-ties", "std::string", "\"\"",
           "Tie classes beside the rules': classes separated by `;`, each "
           "term indices separated by `,`">,
    Option<"mode", "mode", "std::string", "\"describe\"",
           "`describe`, or `price` to also price the plan">,
    Option<"maxBytes", "max-bytes", "int64_t", "0",
           "Refuse a plan holding more bytes of a tensor per device (unset: "
           "no limit)">,
    Option<"maxReplicated", "max-replicated", "unsigned", "0",
           "Refuse a plan leaving more mask digits unheld on a tensor "
           "(unset: no limit)">,
    Option<"tileDoublings", "tile-doublings", "int", "0",
           "Set the byte budget to the unit's unreplicated tile times 2^this, "
           "floored at its contract's tiles (lns::tileBudget; not with "
           "`max-bytes`)">,
    Option<"atomKey", "atom-key", "std::string", "\"on\"",
           "The ledger's key reductions: `on`, `off` or `check`">,
  ];
}

def PrintSparseDerivationPass
    : Pass<"distributed-print-sparse-derivation", "::mlir::ModuleOp"> {
  let summary = "Debug pass: searches each derivation unit's plan by sparse "
                "derivation and checks the answer, reporting a remark per "
                "unit.";
  let description = [{
    The units are the module's derivation units
    (distributed.DistributedKernel marked distributed.derivation_unit), each
    at its contract, in module order; without units, the module's one
    operator of a registered grammar kind, at a contract that holds nothing.
    One deriver serves every unit, so units share its atom ledger, skeletons
    and answers.

    With `stage=first`, each unit's first answer is searched
    (SparseDeriver::firstAnswer) and printed:

      sparse derivation: unit <u> mask key [<cells>]
        budget: max bytes <b>
        skeleton <k>: <derivation>
        tried skeleton <k> default <ns> descended <ns>
        answer: <segment plan> price <ns> skeleton <k> source first
        work: plans priced <n> term lowerings <n> relayout forms <n>
          relayout sizes <n> table entries <n> min-sum calls <n>
          guard trips <n> fallbacks <n> exact stops <n> estimate violations <n>
          min-sum checks <n> seeds refused <n> witnesses untranslated <n>
        re-price agrees

    - `mask key` is the canonical key answers are memoized under; a unit
      whose key an earlier unit had prints `memoized` in place of the
      skeleton and tried lines.
    - `budget` is printed under `tile-doublings` (lns::tileBudget).
    - `skeleton` lines list the unit shape's skeletons in rank order, and
      `tried` the ones descended, with their default plan's price (`none`
      when it has no default plan within the budget) and the price descend
      reached.
    - `answer` is the cheapest, in formatSegmentPlan's form, or `answer:
      refused` when no plan fits the budget.
    - `work` is the deriver's work for this unit alone.

    Every answer is checked, and a failure is an error:
    - it is re-priced from its text on a fresh ledger and skeleton, which
      must agree with its price and not refuse it (`re-price agrees`);
    - every descended price is at most its default plan's;
    - with `check=true`, every min-sum below 50,000 labelings is compared
      with enumeration.

    With `stage=epoch`, every unit's first answer enters one archive
    (lns::SparseArchive), which is frozen; one epoch then improves every
    unit's entry against it. Per unit:

      sparse derivation: unit <u> mask key [<cells>]
        before: <segment plan> price <ns> source <s> epoch <e>
        after: <segment plan> price <ns> source <s> epoch <e>
        candidates: skeleton <n>/<k> neighbour <n>/<k> move <n>/<k>
          library <n>/<k> offer <n>/<k> random <n>/<k>
        neighbours found <n> transplants discarded <n>
        work: ...
        re-price agrees

    and once for the module:

      sparse derivation: archive entries <n> epochs <n>
        epoch: entries cheaper <n> offers kept <n>
        reads from the snapshot checked

    - `before` and `after` are the unit's entry before and after the epoch,
      or `refused`; a unit whose key an earlier unit had prints `same key as
      unit <u>` in their place, and is still re-priced.
    - `candidates` gives per source the candidates priced (n) and those that
      improved (k): cheaper than the unit's best so far, which starts at its
      entry before the epoch. Offers are counted at the unit offering them,
      and k counts those kept. `transplants discarded` counts the snapshot
      entries whose plan is illegal at the unit's mask and budget.
    - `work` is the deriver's work for the unit's part of the epoch.

    With `stage=heavy`, the epoch is followed by the heavy arm
    (lns::heavyEpochOptions) over the frozen epoch results; each unit prints
    `first`, `epoch` and `heavy` entries in place of `before` and `after`,
    and its counts are the heavy arm's. The heavy arm starts from the
    epoch's entries, so it is a reference never above the epoch.

    Every archive is checked, and a failure is an error:
    - no epoch makes an entry dearer or drops one, and every entry ends at
      most as dear as the cheapest plan offered for it during the epoch;
    - every entry re-prices from its text on a fresh ledger and skeleton to
      its stored price (`re-price agrees`);
    - with `trace=true`, every neighbour and library plan an epoch read is
      the plan the frozen snapshot holds under the key it was read from.

    Malformed options are errors and fail the pass. The IR is left unchanged.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect", "mlir::stablehlo::StablehloDialect",
    "mlir::sdy::SdyDialect"
  ];
  let options = [
    Option<"stage", "stage", "std::string", "\"first\"",
           "What to search: `first` (the first answer), `epoch` (one "
           "archive epoch) or `heavy` (an epoch, then the heavy arm)">,
    Option<"traceReads", "trace", "bool", "false",
           "Check that every plan an epoch reads is the frozen snapshot's">,
    Option<"check", "check", "bool", "false",
           "Compare every small min-sum with enumeration">,
    Option<"maxBytes", "max-bytes", "int64_t", "0",
           "Byte budget per device on every tensor node (unset: no limit)">,
    Option<"maxReplicated", "max-replicated", "unsigned", "0",
           "Mask digits a tensor node may leave unheld (unset: no limit)">,
    Option<"tileDoublings", "tile-doublings", "int", "0",
           "Set the byte budget to the unit's unreplicated tile times 2^this "
           "(lns::tileBudget; not with `max-bytes`)">,
    Option<"maxTable", "max-table", "uint64_t", "4000000",
           "Entries of the largest intermediate min-sum table">,
    Option<"atomKey", "atom-key", "std::string", "\"on\"",
           "The ledger's key reductions: `on`, `off` or `check`">,
  ];
}

#endif // ENZYME_AD_JAX_DISTRIBUTED_PASSES
