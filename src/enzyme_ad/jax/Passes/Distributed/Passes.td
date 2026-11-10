#ifndef ENZYME_AD_JAX_DISTRIBUTED_PASSES
#define ENZYME_AD_JAX_DISTRIBUTED_PASSES

include "mlir/Pass/PassBase.td"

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
    Option<"deriveOperators", "derive-operators", "bool", "false",
           "Take each operator's string from its derivation frontier instead "
           "of its base case, for kinds that have rewrite rules. Records "
           "distributed.derive_operators on the module, which the axis "
           "analyses of materialize-distributed-collectives and "
           "cluster-distributed-kernels read; distributed-drop-sharding-choice "
           "removes it after them. Operators that derive (a dft) can become "
           "sharded, and nothing after the analysis lowers them yet">,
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
    breaks against. Axis metadata written in a converted body (an anchor's
    factors) moves to module scope.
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
  let summary = "Exports a finalized distributed schedule as StableHLO with a "
                "global, shard_map-style entry.";
  let dependentDialects = [
    "mlir::func::FuncDialect", "stablehlo::StablehloDialect"
  ];
  let description = [{
    Runs after distributed-search-lowering-pipeline="finalize-schedule=true"
    and produces a module that XLA compiles with SPMD partitioning and runs
    on global inputs:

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

    Scripts may run it on unfinalized IR, so anything it can't translate (an
    unlowered collective, a cast away from a function boundary, a body that
    disagrees with its declared shardings, an unreduced entry result, any
    other distributed, axis or sdy op) is a diagnostic.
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
    (an axis.product) that tensor dimensions select by index. A slot whose
    factors mix sharded and local kinds cannot be reordered relative to
    other slots without cutting through it, so this pass replaces each such
    slot by one slot per maximal run of same-kind factors and rewrites every
    reference (the kernel's own shardings and the sharding attributes on body
    ops) to the run of new slots. The replacement products are new values;
    the original axis.product is never modified, since other users may share
    it. Fully local and empty slots are kept.

    Later passes (canonicalize-sharded-factor-order) only reorder slot
    indices and never create slots, which requires this pass to have run
    after every factor's kind is decided.
  }];
}

def CanonicalizeShardedFactorOrderPass
    : Pass<"canonicalize-sharded-factor-order", "::mlir::ModuleOp"> {
  let summary = "Rewrites tensors so sharded factors are always major and "
                "local factors always minor on every dimension.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "sdy::SdyDialect", "stablehlo::StablehloDialect"
  ];
  let description = [{
    A tensor dimension composed of several independent factors (e.g. from a
    reshape merging previously-separate axes) can end up with a Sharded
    factor sandwiched between Local ones -- a pattern Shardy's
    DimensionShardingAttr cannot represent (it requires all sharded (sub-)axes
    to form a major-most prefix, with everything else an implicit minor-most
    remainder). This pass establishes that invariant everywhere: every op
    consumes and produces tensors with all sharded factors bubbled to the
    major position of their axis, on every dimension.

    Elementwise and associative-reduction ops need no rewrite: untouched
    dimensions inherit their input's canonical order for free, determined
    generically via Shardy's own per-op sharding rule rather than by
    hardcoding op identity. A distributed kernel's own block arguments and
    yielded results, and the cast ops bookending collectives
    (distributed.CastGlobalToLocal/CastLocalToGlobal), are true fixed points
    with no producer or consumer to defer the fix to, so they are rewritten
    directly: a clean split at the dimension's current boundary, a transpose
    into canonical order, and a merge back to the original shape. This is a
    cheap, local, per-device operation (the transpose only reorders which
    dimension index a factor occupies; it never changes which device holds
    which data), not a cross-device communication cost.
    distributed.Collective itself is never rewritten directly: its mesh
    operands are flat, mesh-space groupings rather than one-per-tensor-
    dimension, so it has no positional structure this pass can act on --
    whatever correctness is needed around a collective lives entirely in its
    bookending casts.

    LowerKernelsPass and InlineDeviceLocalAxesPass depend on this invariant
    already holding: they assume every DeviceLocalAxis is contiguous and
    minor-most on its dimension, and this pass is what is expected to
    establish that before they run.

    Current status: a reshape (or other op with a dimension mapped to more
    than one factor) whose operand or result is one of the fixed points above
    is handled as part of that fixed point's own rewrite. One fed by an
    arbitrary intermediate value elsewhere in a kernel body is not yet
    handled -- doing so correctly requires tracking that value's actual
    current factor order forward from the nearest already-fixed point,
    rather than trusting any op's own once-computed sharding attributes,
    which go stale as soon as an upstream fixed point is rewritten. Such ops
    are reported with a remark identifying them, and the pass fails, so the
    gap is visible rather than silently producing wrong results. Rewrite
    support is added incrementally as specific op patterns are actually hit,
    rather than guessed upfront.
  }];
}

def LowerKernelsPass : Pass<"distributed-lower-kernels", "::mlir::ModuleOp"> {
  let summary = "Applies sharding to distributed kernels to translate from global to sharded form.";
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect", "sdy::SdyDialect",
    "mlir::func::FuncDialect"
  ];
  let options = [ 
    Option<"lowerLogicalAxes", "lower-logical-axes", "bool", "false", "Whether to lower sharding over logical axes. If false, logical axes will be left un-sharded. Default: false">,
    Option<"dumpShardyModules", "dump-shardy-modules", "bool", "false", "Print Shardy modules created for each distributed kernel">,
    Option<"dumpLoweredModules", "dump-lowered-modules", "bool", "false", "Print the per-kernel module after sharding has been localized (global-to-local conversion and Shardy lowering complete), for debugging">,
    Option<"verifyShardyLowering", "verify-shardy-lowering", "bool", "false", "Run the MLIR verifier between the internal Shardy lowering passes. Off by default: with maximal logical parallelism (one device id per tensor element), verification can be extremely slow. Default: false">,
  ];
  let description = [{
    Translates distributed kernels to their sharded form. By default, only shards over sharding factors on physical axes. Axes that have
    been sharded over are removed from the kernel's axis mapping. Axis factors succesfully sharded over are removed from
    the kernel's axis mapping.
  }];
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
    Option<"verifyShardyLowering", "verify-shardy-lowering", "bool", "false", "Run the MLIR verifier between the internal Shardy lowering passes (see distributed-lower-kernels). Default: false">,
    Option<"dumpShardyModules", "dump-shardy-modules", "bool", "false", "Print the Shardy module created for each distributed kernel">,
    Option<"dumpLoweredModules", "dump-lowered-modules", "bool", "false", "Print each kernel's module after Shardy lowering, for debugging">,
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
      digit, an op with no sharding rule, or a base-case op that is nested in a
      region or declares unreduced axes;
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
    - a base-case operator (dft, or a strided reshape) whose assignment its
      base case does not admit.

    Phase 0 classifies each kernel body op. A strided op that is
    relabel-invariant (see the classification in PerDeviceLowering.cpp) is left
    to Shardy, which lowers each dimension over its physical factors. An op with
    a registered base case (dft), a strided reshape, a strided non-splat
    constant, or an iota strided along its own dimension is lowered by that base
    case. Contiguous constants and other iotas stay with Shardy.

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
    - an edge collective is rebuilt as one atomic collective moving its input
      layout to its output layout, or disappears when nothing moves. A
      reduction over a device-local factor needs no collective: the producing
      kernel's op already reduced the whole dimension.

    The passes after it in distributed-search-lowering-pipeline, from
    drop-kernel-body-sharding-attrs on, run on its output.
  }];
}

def DropKernelBodyShardingAttrsPass
    : Pass<"drop-kernel-body-sharding-attrs", "::mlir::ModuleOp"> {
  let summary = "Drops the per-op distributed.argument_shardings/"
                "output_shardings attributes inside every kernel body once "
                "distributed-lower-kernels has consumed them.";
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
  let description = [{
    A DistributedKernelOp's body ops carry distributed.argument_shardings/
    output_shardings attributes indexing into that kernel's own
    partitioning_axes list (see DistributedKernelOp's doc comment).
    distributed-lower-kernels is their last real consumer; once it has run,
    they're stale bookkeeping that nothing downstream reads, and they become
    outright dangling (indices into a slot list a later pass, e.g.
    merge-adjacent-trivial-kernels, may shrink or empty) if left in place.
    This pass unconditionally removes them from every op nested in a kernel
    body, expected to run any time after distributed-lower-kernels.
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
    anything to run on. distributed-lower-kernels is the last real consumer
    of these attributes; once it's done they're stale.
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
    time after distributed-lower-kernels, which is what establishes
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
    InlineDeviceLocalAxesPass). Once distributed-lower-kernels has run, that
    metadata has already been fully consumed and no further growth will
    occur, so every AnchorPartitioning op can simply be dropped in favor of
    its own input, and any Cast op whose input/output types happen to
    already be equal can be folded the same way. This pass is expected to
    run late in the pipeline (after distributed-lower-kernels), never
    earlier -- running it before InlineDeviceLocalAxesPass would incorrectly
    discard bindings that pass still needs.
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
    i.e. distributed-lower-kernels has already divided every partitioning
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
    distributed-lower-kernels replaces a kernel's interior with locally-
    lowered ops but leaves the distributed.DistributedKernel wrapper op
    itself in place. This pass closes that gap: it splices each kernel
    body's operations into its parent block in the kernel's place, remaps
    block arguments to the kernel's own operands, replaces uses of the
    kernel's results with the values yielded by its terminator, and erases
    the now-empty kernel op.

    Runs after distributed-lower-kernels has fully localized every kernel
    body, for every candidate reaching schedule-graph-building (not only the
    search's eventual winner): ScheduleGraphAnalysis needs the dissolved,
    bare-op shape this pass produces to see real ops with real SSA
    dependencies in place of an opaque distributed.DistributedKernel wrapper
    (see ScheduleGraph.h), whether it's building the winner's finalized
    schedule or scoring a still-disposable clone.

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
    own. This pass turns a chosen chain into a real StableHLO op chain, each
    step's op tagged with a "distributed.primitive_cost" attribute carrying
    that step's cost fields so a downstream scheduler can read a step's
    predicted cost straight off the IR instead of recomputing it via a second
    planCollective call. See CollectivePrimitiveBuilders.h
    for the exact op chain and attribute shape.

    Runs for every candidate reaching schedule-graph-building (not only the
    search's eventual winner), mirroring distributed-inline-kernels:
    ScheduleGraphAnalysis costs a materialized StableHLO op chain, not
    an abstract distributed.Collective/Await pair, so every candidate needs
    this pass's output before it can be scored the same way the eventual
    winner is. Mesh/device cost parameters come from the unique physical
    mesh's optional metadata, else abstract defaults (MeshCostMetadata.h),
    matching every other consumer of planCollective. Replanning a collective
    independently per invocation, with no state shared across candidates,
    is what makes running this pass on every disposable scoring clone safe.
    An unplannable collective fails the pass with a diagnostic rather than
    being skipped, since a candidate that lowered this far is expected to
    have every collective plannable.
  }];
}

def ReorderSchedulePass
    : Pass<"distributed-reorder-schedule", "::mlir::ModuleOp"> {
  let summary = "Physically reorders each block's operations to match the "
                "admission order the event-DAG simulator predicts.";
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect", "stablehlo::StablehloDialect"
  ];
  let description = [{
    Requires the module to already be fully materialized by
    distributed-inline-kernels and distributed-lower-collectives: it re-runs
    ScheduleGraph.h's event-DAG builder and ScheduleSimulator.h's timeline
    simulator over the real ops those passes produced, then reorders each
    block so its event-bearing ops appear in simulated admission order (the
    order events leave `ready` and start, not the order they finish).

    Sorting by admission order is topologically valid by construction: the
    simulator only admits an event once every predecessor has finished, so a
    predecessor is always admitted no later than its successors. Ops with no
    ScheduleEvent of their own (axis-algebra/mesh metadata, terminators)
    travel with the preceding event-bearing op instead of being reordered
    independently. A distributed.DistributedCall's callee
    body is reordered too, recursively, via its own fresh simulation.

    Meant to run once, winner-only, on the single search candidate the
    search ultimately picks.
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
    stablehlo.partition_id can end up inside a kernel body as a side effect
    of Shardy's own local lowering (distributed-lower-kernels), not as
    something this dialect introduces; see that pass for where it comes
    from. Left in place, it would tie the kernel's standalone module
    (buildKernelBodyModule), which describes one device's computation in
    isolation, to which device runs it.

    For every kernel with one or more occurrences directly in its body (there
    may be several, always deterministic and identical), this pass builds one
    stablehlo.partition_id in the kernel's parent scope, appends it as a new
    trailing operand with a matching block argument and (dimensionless, since
    the op is a rank-0 scalar) argument_shardings entry, rewrites every
    in-body occurrence to that block argument, and erases the now-dead
    op(s). A kernel with no such op is left untouched.

    Expected to run after distributed-lower-kernels (where the op is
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
    By the time this pass runs, distributed-lower-kernels has already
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
    what ScheduleGraph prices kernel ops from. A device_target with no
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

def InlineDeviceLocalAxesPass
    : Pass<"inline-device-local-axes", "::mlir::ModuleOp"> {
  let summary = "Inline distributed.DeviceLocalAxis markers into concrete local structure.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    Materializes distributed.DeviceLocalAxis markers (axis-algebra factors the
    search process, SearchStrategies.cpp, decided to serialize entirely
    within a device rather than shard across the mesh) into concrete local
    structure: growing the local side of casts and a kernel's own external
    result types by the corresponding real tensor extent, and dropping the
    now-redundant factors from a collective's own mesh/reduction/mapping
    bookkeeping. See InlineDeviceLocalAxes.cpp's own doc comment for the full
    per-op breakdown.
  }];
}

def DistributedSearchStrategiesPass : Pass<"distributed-search-strategies", "::mlir::ModuleOp"> {
  let summary = "Searches for distribution strategies mapping logical axes to physical execution";
  // Every dialect any pass in buildDistributedSearchLoweringPipeline
  // (SearchStrategies.cpp's cloneAndApplyDecisions runs it in a nested
  // PassManager for the dumps and check-parts) could ever need must be loaded
  // here, not left to that nested run's own dependent-dialect preloading:
  // this pass's runOnOperation() is already inside the outer PassManager's
  // multi-threaded execution context by the time it starts, and MLIR
  // disallows loading a not-yet-loaded dialect at that point (it either
  // hard-errors or deadlocks contending on the same thread pool).
  let dependentDialects = [
    "enzyme::distributed::DistributedDialect", "enzyme::axis::AxisDialect",
    "sdy::SdyDialect", "stablehlo::StablehloDialect", "mlir::func::FuncDialect"
  ];
  let options = [
    Option<"dumpCandidates", "dump-candidates", "bool", "false", "Print each scored search candidate, for debugging: the IR with its decisions applied and the parts it was priced from (each kernel's and edge collective's price). Default: false">,
    Option<"dumpKernelModulesTo", "dump-kernel-modules-to", "std::string", "\"\"", "If non-empty, write each kernel the search lowers to price it, as a standalone module of its per-device body, under this directory. A kernel already priced for another candidate is not lowered again, so it is written once. Useful for measuring how many distinct kernel shapes a real search actually visits. Default: \"\"">,
    Option<"dumpFinalized", "dump-finalized", "bool", "false", "Print the cloned, partially-rewritten IR for each finalized search candidate, for debugging. Default: false">,
    Option<"dumpBest", "dump-best", "bool", "false", "Print the cloned, partially-rewritten IR for the best search candidate, for debugging. Default: false">,
    Option<"disableVerifier", "disable-verifier", "bool", "true", "Disable the MLIR verifier when binding decisions onto, and running the internal lowering pipeline on, candidate clones (the dumps and check-parts), for runtime reasons. Default: true">,
    Option<"beamSize", "beam-size", "int", "100", "Maximum number of candidates retained per generation of the beam search. Default: 100">,
    Option<"logProgress", "log-progress", "bool", "false", "Log the deepest and shallowest axis-decision depth reached across the beam at each generation turnover, out of the total axis count. Useful for tracking how far a long-running search has gotten. Default: false">,
    Option<"failOnBadCandidate", "fail-on-bad-candidate", "bool", "true", "Fail this pass outright the first time any scored candidate fails (one of its kernels can't be lowered for pricing, one of its collectives can't be planned, or its parts can't be read), printing the cause and the candidate's uid (its parts are available through dump-candidates or --set-distributed-logging=root=<dir>). Setting this to false is a debugging opt-out: a failing candidate is instead scored -infinity and the search routes around it, with the failure count reported once at the end. Default: true">,
    Option<"searchStrategy", "search-strategy", "std::string", "\"mcts\"", "Which search to run: 'beam', 'random', 'mcts' or 'twostage'. search-samples is the evaluation budget for the last three. Default: mcts">,
    Option<"searchSamples", "search-samples", "unsigned", "1000", "Evaluation budget for search-strategy=random, mcts and twostage. For mcts this is an iteration budget: an iteration that revisits an already-scored node reuses its score instead of evaluating again, so the number of real pricings (Main/info.json's num_candidates_scored) can come in under this value. Default: 1000">,
    Option<"searchSeed", "search-seed", "unsigned", "0", "Random seed for stochastic strategies, so a run is reproducible from its command line. Default: 0">,
    Option<"uctC", "uct-c", "double", "0.707", "MCTS exploration constant, applied to rewards normalised to [0,1]. Larger values explore more; 0 is pure exploitation. Default: 0.707">,
    Option<"uctBackup", "uct-backup", "std::string", "\"mean\"", "MCTS value backup: 'mean' for standard UCT, or 'max' for single-player MCTS. Default: mean">,
    Option<"mctsGreedyCompleteAfter", "mcts-greedy-complete-after", "int", "-1", "For search-strategy=mcts: number of uniformly random steps a rollout takes from the selected node before the remaining decisions are completed greedily (largest available chunk per axis, in the search's axis order). -1 keeps rollouts fully random until finalized; 0 makes every rollout fully greedy from the selected node. Values below -1 are rejected. Default: -1">,
    Option<"maxDecisionExtent", "max-decision-extent", "int", "8", "Upper bound on the chunk one decision takes from a free physical factor. The chunk is built from the prime factors of gcd(remaining extent, factor extent): start at the smallest prime (always taken, even if larger than this bound) and keep multiplying in the next prime while the product stays <= this bound. With 8: 8 -> 8, 16 -> 8, 12 -> 4, 9 -> 3, 11 -> 11, 30 -> 6. One child per free factor, so no branching on chunk size. Must be >= 2; 2 takes one factor of 2 (or the smallest prime) at a time, which equals the old primes-only behavior for power-of-2 extents. The greedy completer uses the same rule. Default: 8">,
    Option<"surrogateTrain", "surrogate-train", "unsigned", "256", "How much of the evaluation budget to spend fitting the surrogate, for search-strategy=twostage and for surrogate-prior. Default: 256">,
    Option<"surrogatePool", "surrogate-pool", "unsigned", "0", "For search-strategy=twostage: how many candidates to rank with the surrogate before exactly evaluating the best K. Ranking needs no IR lowering, so the pool should exceed K. 0 means 10x K. Default: 0">,
    Option<"surrogatePrior", "surrogate-prior", "double", "0.0", "Weight of a surrogate prior on MCTS's UCB score, PUCT-style. 0 leaves MCTS unchanged. Default: 0.0">,
    Option<"surrogateDump", "surrogate-dump", "std::string", "\"\"", "Write the fitted surrogate weights and their training data to this path, so the fit can be checked against another solver. Default: empty">,
    Option<"surrogateTarget", "surrogate-target", "std::string", "\"log\"", "What the surrogate regresses on: 'log', which keeps every prediction positive, or 'linear'. Default: log">,
    Option<"checkParts", "check-parts", "std::string", "\"\"", "Debug check of the leaf pricing: for the first N priced candidates ('all' for every one; empty for none), compares the parts read from the search leaf (each kernel's slots and assignment, each edge collective's layouts and normal form) with the same parts read from the candidate's IR with its decisions applied. The two readings price through the same cache, so prices are not checked independently. A difference fails the search, or with fail-on-bad-candidate off is warned about, counted as a failed candidate and scores -inf. The check also lowers the candidate by the final pipeline and remarks the leaf's sums of kernel and collective prices against the sums of the lowered events (kernels before rounding to nanoseconds), with their deltas. That is not a check, since the lowering can legitimately change the program the leaf prices: FuseCollectives (which can merge chains), MergeAdjacentTrivialKernels and a boundary chain sunk into its consumer (which can duplicate it). Default: empty">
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
    Option<"kOrder", "k-order", "int64_t", "-1",
           "With chain: run the heuristic step orderer, expanding only the "
           "top N candidates of the lowest size tier at each state (N = 1 is "
           "greedy); negative leaves the orderer off (exact search)">,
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
    alternatives, which a cost-minimizing search never selects.
    disable-relay-variants restricts mesh-coupled components to the
    half-split so the baseline can be compared with the cheaper variants.
    disable-peel-variants restricts a (Reduced, Replicate) atom to the flat
    all-reduce so that baseline can be compared with the peel.
    k-order, k-variant and max-states supply a PlanBudget to the decomposer;
    giving any of them (a nonnegative value) switches the heuristic step
    orderer on, with the unset ones unlimited. Without any, the search is
    the exact one.
  }];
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
    `kernel cost <nanoseconds> slots <canonical slots>`, where the canonical
    slots are the part of the kernel's slots that its lowering depends on (see
    canonicalSlots in KernelCostQuery.h). A kernel that can't be lowered is an
    error carrying the lowering's own diagnostics, and fails the pass.

    The IR must be bound (every factor physical or device-local) and not yet
    lowered. It is left unchanged. Kernels share the context's CostCache, so a
    kernel with the same canonical key as an earlier one is a cache hit, which
    -mlir-pass-statistics counts.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect", "mlir::stablehlo::StablehloDialect",
    "mlir::sdy::SdyDialect"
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

    The pass registers the kinds `test_scale` (no parts), `test_negate`
    (hand-written parts) and `test_unlowered` (no lowering) for exercising the
    harness. The built-in kinds that have a base case (`dft`, `twiddle`,
    `relayout`) are lowered by it; the others have no lowering. The
    PhysicalMesh is erased from the output unless the lowering left other
    distributed ops, such as the collectives of a relayout, which
    `lower-collectives` lowers to StableHLO.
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
           "before check-parts compares them">,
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
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect"
  ];
  let options = [
    Option<"maxSetSize", "max-set-size", "unsigned", "8",
           "The most strings kept per key and per elimination frontier; 0 "
           "keeps every non-dominated string">,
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

def PrintScheduleGraphPass
    : Pass<"distributed-print-schedule-graph", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the event DAG of a lowered candidate "
                "module (ScheduleGraph.h) as remarks.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    Builds the event DAG (ScheduleGraph.h): one node per op inside every
    distributed.DistributedKernel body, lasting its distributed.latency
    (CostBackend.h), and one node per primitive step of every atomic distributed.Collective's
    decomposed chain (CollectiveDecomposer.h), connected by SSA def-use edges
    (kernel and collective-chain boundaries bridged by value aliasing, not
    rewriting). Each node gets a remark with its kind, duration and
    predecessor node indices; the module gets a summary remark. Collective
    cost parameters come from the unique physical mesh's optional metadata,
    else abstract defaults (MeshCostMetadata.h). An unplannable collective
    makes the whole graph infeasible, reported as a single remark instead of
    per-node ones.
  }];
}

def PrintScheduleCostPass
    : Pass<"distributed-print-schedule-cost", "::mlir::ModuleOp"> {
  let summary = "Debug pass: reports the simulated makespan and critical "
                "path of a lowered candidate module (ScheduleSimulator.h) "
                "as remarks.";
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect"
  ];
  let description = [{
    Builds the event DAG (ScheduleGraph.h) and runs the discrete-event,
    max-min fair-share timeline simulator (ScheduleSimulator.h) over it: one
    remark per top-level node reports its index, kind and simulated
    start/finish time, and one summary remark on the module reports the
    predicted makespan and the DAG's own critical path (source to sink node
    indices, ignoring resource contention; see ScheduleSimulator.h). Mesh
    cost parameters come from the unique physical mesh's optional metadata,
    else abstract defaults (MeshCostMetadata.h), matching ScheduleGraph.h's
    own collective costs. An unplannable collective (or any
    other cause of ScheduleGraph infeasibility) is reported as a single
    remark instead of a makespan.
  }];
}

#endif // ENZYME_AD_JAX_DISTRIBUTED_PASSES
