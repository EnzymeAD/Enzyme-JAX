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

    A taken tag, like every imported op but a rotate (below), becomes a
    Term with the kind's dimensions first and batch after, between
    transposes and reshapes that drop and restore the batch dimensions of
    extent 1. A reverse scan is a scan between two reverses.

    Every imported op's data is read through the layout ops in front of it,
    as long as they keep the kind's dimensions: a stablehlo.transpose, a
    stablehlo.broadcast_in_dim that keeps its operand's element count (it
    only permutes and inserts dimensions of extent 1), and the complex of
    the real and imaginary parts of one value. The batch dimensions keep the
    order they have in what is read. When the op's result has a single
    stablehlo.transpose user, the term's output is restored into that
    transpose's layout and replaces it. Layout ops left unused are erased.
    So a frontend's transposes into an op's interface order and back leave
    no glue of their own. A declined tag is warned about, naming the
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
      - an enzymexla.linalg.tridiagonal_solve of statically shaped float or
        complex float tensors as a tridiagonal: B's dimension rank - 2 is
        the system dimension, its last the right-hand-side columns, and the
        rest batch. The term solves without pivoting, as the op's loop
        lowering does, where LAPACK's gtsv would pivot: it agrees with a
        pivoting solve on diagonally dominant and symmetric positive
        definite systems, and may fail on others. A used `info` becomes
        whether the solution is finite over each system's rows and columns,
        computed after the term; an unused one is dropped.
      - an enzymexla.rotate of a statically shaped, nonempty tensor as a
        rotate along its dimension, by an amount from 1 to N - 1 for that
        dimension's extent N. Unlike the other kinds, the rotated dimension
        keeps its place, so the term needs no transposes around it. An
        amount of 0 is left to the op's folder.
      - the same rotate spelled as a concatenate of two slices of one
        tensor x, as jnp.roll by a static shift writes it: x[k:N] and then
        x[0:k] along the concatenated dimension, 1 <= k < N, every other
        dimension whole and every stride 1, a rotate of x by k. The slices
        are erased unless something else uses them. Other concatenates of
        slices, such as a rotation of part of x, are left to enzymexla's
        recognize_rotate pattern, run before the pass
        (enzyme-hlo-generate-td="patterns=recognize_rotate",
        transform-interpreter, enzyme-hlo-remove-transform).
    An op that resembles a kind but fails a condition is warned about,
    naming the condition, and left as it is: any other stablehlo.sort, a
    chlo.scan of several inputs or whose body adds its input and carry, and
    a reduce_window with an add body whose window spans a whole dimension
    padded along it, a tridiagonal_solve of dynamic shapes, other element
    types or no systems, an enzymexla.rotate of dynamic shape or no
    elements, a dimension it doesn't have or an amount out of range, and a
    slice pair rotating a tensor of no elements. Other ops stay silent:
    cumprod's, cummax's and cummin's scans and reduce_windows, and a full
    window without padding, which is a reduction such as a global pool.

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
           "it at the edge. Without it, an op digit that must stay whole (a "
           "dynamic_update_slice's updated dimension, an rng_bit_generator's "
           "output) localizes every dimension it meets. Records "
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
    Option<"decimationThreshold", "decimation-threshold", "unsigned",
           "::mlir::enzyme::distributed::kDefaultDecimationThreshold",
           "The most rule choices an operator's key may keep before the "
           "derivation tree it roots is derived at a coarser stride, keeping "
           "a spread of each rule's choices (see "
           "distributed-print-derivations); 0 never decimates. Recorded on "
           "the module as distributed.decimation_threshold, which every "
           "later pass that derives reads (the axis analyses, the search, "
           "manifest-units), so they derive each root at the same stride. A "
           "module that already has the attribute keeps it unless this "
           "option is given">,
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
           "topological sort of each call segment with its kernels "
           "appended, which tends to group them by communication depth) or "
           "'source' (each kernel at its first member's position, then the "
           "block ordered by the section list schedule, keeping that order "
           "where dependencies allow). Default: waves">,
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

    The calls of a body split it into call segments, and a kernel never
    takes ops of two segments, so it runs between the calls around its
    members.

    An operator whose chosen string differs from its base string (see
    derive-operators) is clustered alone, and its kernel carries the unit
    attribute `distributed.derivation_unit`. The attribute is the only trace
    of the derivation that outlives distributed-drop-sharding-choice.

    A `stablehlo.optimization_barrier` is clustered alone too. Its operands
    are independent tensors, so its kernel's `distributed.slot_conflicts`
    relates only the slots of one tensor, and axes of different operands may
    share a mesh factor.

    So is a program op whose base case communicates over its terminal factors
    (a gather's indexed table dimension, a scatter's index batch dimension),
    together with the reshapes and transposes around it, as a communicating
    term is: its kernel is lowered as a term kernel. Its slot conflicts too
    relate only the slots of one tensor, so a gather's table rows and its
    edges may share a mesh factor, its base case gathering the table or the
    indices there.

    `kernel-order` chooses the order of the kernels in each function body.
    Under `waves` each kernel is created at the end of its call segment and
    MLIR's topological sort orders each segment, the calls staying in place.
    Under `source` each kernel and its input casts are created at its first
    member's position, and the list schedule of SectionSchedule.h orders the
    body's kernels and calls by that position where dependencies allow, each
    other op placed as early as its operands allow. Any other value is an error.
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
                "term other than a relayout, one edge collective per "
                "relayout and one per end relayout that moves something.";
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
      kernel, its result to the unit's output view. The unit's price for
      the term is this kernel's price, glue included
      (KernelCostQuery::priceUnitTerm);
    - each relayout becomes one edge collective between the kernels around
      it, or nothing when its two layouts agree;
    - each end relayout that moves something (a free slice included) becomes
      an edge between the unit's own declaration and the first kernel's
      argument (enter) or the last kernel's result (leave).

    Plan sources:
    - fixed: choosePlan in UnitPlan.h. Its derivation starts
      and ends at the contract, so it has no end edges. When the search
      priced the unit, the plan must be the one it cached (asserted).
    - sparse (the default): each unit's segment plan as KernelCostQuery
      prices it in solve mode within unit-budget-doublings, read from the
      unit level of the cost cache. After a plan search in the same context
      with the same unit-budget-doublings, the search has kept its answer's
      plans there, so the unit lowers the plan the search priced
      (units-cached). Otherwise the unit lowers a first answer, cached by an
      earlier solve-mode pricing or derived here (units-solved), which can
      differ from a plan a search in another process priced; a remark at the
      unit says so when a search in this context kept plans under other
      keys, which suggests the unit's key changed after the search. The plan is lowered as a given segment plan
      is; under record-unit-entries, a price, term or assignment of the plan
      priced again here that differs from its entry's is an error at the
      unit's body op. A unit that
      can't be priced is an error at the unit carrying the pricing's errors,
      and so is one whose budget is below its tile (unit-budget-doublings
      below 0).
    - segment-plan (debug): every unit is lowered from the given segment plan
      (`<derivation>|<layout>;...`, as distributed-print-segment-plans reads
      `plan`), placed on the unit's own skeleton (placeSegmentPlan in
      SegmentPlan.h), and no cache entry is read. Any derivation lowers,
      terms with several inputs and tensors with several readers included,
      except one with a relayout the manifest can't lower yet
      (getRelayoutRejection in UnitPlan.h; no registered rule makes one): that
      is an error at the unit's body op, and so is a plan that doesn't fit
      the unit. The given plan replaces the plan source, so unit-plans isn't
      read.
      `impose-ties` (test only) builds the skeleton with the same extra tie
      classes as distributed-print-segment-plans, so a plan it prints under
      them reads the same stars here.

    Manifested kernels and edges carry distributed.derivation_term =
    array<i64: unit, term>: a change edge's term is its relayout's,
    input end k's edge's the number of terms plus k, and output end r's the
    number of terms plus the number of operands plus r. Runs on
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
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect", "mlir::stablehlo::StablehloDialect",
    "mlir::sdy::SdyDialect"
  ];
  let options = [
    Option<"unitPlans", "unit-plans", "std::string", "\"sparse\"", "Where the units' plans come from: 'fixed' (choosePlan) or 'sparse' (each unit's segment plan: the plan search's answer when it ran in this context, else the unit's first answer). Default: sparse">,
    Option<"unitBudgetDoublings", "unit-budget-doublings", "int", "1", "Under unit-plans=sparse: a unit's byte budget is its unreplicated tile times 2^r, floored and widened as in distributed-search-strategies; below 0 every unit refuses, an error. Within -62 to 62. Default: 1">,
    Option<"segmentPlan", "segment-plan", "std::string", "\"\"", "Debug: lower every unit from this segment plan, in formatSegmentPlan's form (e.g. 'block,base,base,base,base|7,13;9,15'), instead of its plan source, so unit-plans isn't read. Default: empty (off)">,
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
              "Transposes in the runs of term kernels' terms emitted without their glue, as a unit's terms' own cuts record them">,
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
      a mesh digit, an iota held along its own dimension, or a slice reducing
      over a held dimension) that is nested in a region (a contiguous reshape
      may be), or whose result declares an unreduced axis that no operand
      declares: a base case carries a partial value through but doesn't create
      one, except a slice over the mesh axes it reduces over;
    - an op of a term kernel that declares unreduced axes;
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
    - a base-case operator (dft, a reshape that holds a mesh digit, a gather
      or a scatter) whose assignment its base case does not admit.

    Phase 0 classifies each kernel body op:
    - a strided op that is relabel-invariant (see the classification in
      PerDeviceLowering.cpp) is left to Shardy, which lowers each dimension
      over its physical factors;
    - an op with a registered base case (dft), a reshape or non-splat constant
      that holds a mesh digit, an iota held along its own dimension, and a
      slice whose result is partial are lowered by that base case;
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
    - a term kernel (one distributed.Term, or one gather or scatter whose
      base case communicates over its terminal factors, and its reshape and
      transpose glue) becomes its term's pieces, cut at the term's collectives and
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
    cut of that term alone, without its kernel's glue
    (CostCache::UnitEntry::Term::cut), in the priced entry its unit was
    manifested from, before merging and fusion can change it:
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

def SinkCollectiveGluePass
    : Pass<"distributed-sink-collective-glue", "::mlir::ModuleOp"> {
  let summary = "Moves the glue on lowered collectives' results to just "
                "before its first consumer.";
  let description = [{
    Runs at the end of distributed-search-lowering-pipeline, after
    distributed-lower-collectives. In each block, an op is result-side glue
    when it only rearranges data (a reshape, transpose, bitcast, slice,
    dynamic slice or concatenate, not inlined kernel compute, which carries
    distributed.latency) and reads the result of a StableHLO communication op
    or of other such glue in the block; its other operands, such as a
    slice's indices, are defined before it. Each is moved to just before its
    first user in the block, so an executor that runs the program in order
    waits for a collective where its result is first used, as the plan
    search's rollout times it, rather than right after the collective. A
    chain of glue keeps its order. Glue on a collective's operand, and
    everything else, stays where it is.
  }];
}

def CheckOrderPass : Pass<"distributed-check-order", "::mlir::ModuleOp"> {
  let summary = "Checks that the kernels and collectives the plan search "
                "numbered still come in its order.";
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
  let description = [{
    Runs in distributed-search-lowering-pipeline with check-order, before
    distributed-inline-kernels dissolves the kernels. In each distributed
    function body, the ops carrying distributed.order (written by
    distributed-search-strategies' tag-order) must come in rising order; each
    one out of place is an error on it and fails the pass. A relaid
    collective and a merged kernel keep the tag of what they replace; other
    ops a pass made anew (fused collectives, a unit's terms, chunk copies)
    carry none and are not checked. A remark per body gives the tagged ops
    checked.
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
  let options = [
    Option<"oneCall", "one-call", "bool", "true",
           "Emit each window of a chain that one library collective performs "
           "over the product group of several mesh atoms as that one "
           "StableHLO collective (CollectiveCalls.h): a run of all-reduces "
           "and whole peels is one all_reduce. Off: one collective per step, "
           "except that a run of local slices is one dynamic_slice either "
           "way">,
    Option<"checkCalls", "check-calls", "bool", "false",
           "Debug check: decode each merged call's op as the exported-program "
           "scorer does and remark the steps the search priced for its window "
           "beside the steps the decoder plans for the op">,
  ];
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
    Option<"logProgress", "log-progress", "bool", "false", "Log one line of the search's counters once it ends, then its convergence trace: a line per change of the best plan (the start plan, a move's child or a restart plan) with the time the search ranks it by, its overflow under a capacity or memory-check, whether it is significant to early-stop, its relative gain over the previous best when both are feasible with equal overflow, and the moves, rollouts, plans and restarts until then. When finalists are judged, a last finish line gives the answer as judged: it may repeat the last best's uid and carries the whole budget's effort, so a reader of the effort at the last improvement skips it. Under early-stop on or check, a floor line gives where the floor (early-stop-min-seconds) was released, in moves and rollouts. A last end line gives what ended the search's moves (rollouts, moves or early-stop) and the moves, rollouts and CPU seconds then; its CPU seconds vary between runs of one seed. Whenever a logging root is set, whether or not log-progress is, Main/info.json holds the same trace as lns.best_trace, whose entries also give the CPU and elapsed seconds, the keys the sparse archives hold under unit-plans=sparse and the peak resident memory where the platform reports it, the best plan of each episode between restarts as lns.episodes, and the end as lns.end. Default: false">,
    Option<"memoryCapacity", "memory-capacity", "uint64_t", "0", "Bytes one device holds, in place of the physical mesh's device_memory_capacity; 0 keeps the mesh's. Under a capacity each plan's record carries its overflow: the bytes past the capacity at the fullest point of its memory account (main's arguments throughout, each kernel's results until their last reader, the output of each edge that moves data from the first point after the edge to its last use), and plans that overflow less rank first, then by time. log-progress then logs a memory line, and Main/info.json gains lns.memory. Default: 0">,
    Option<"rolloutOrder", "rollout-order", "std::string", "\"greedy\"", "The order a plan's events are rolled out in, which sets the time the search ranks it by. greedy: their greedy schedule (LnsSchedule.h), so every binding rolled out is ranked by its schedule: a kernel waiting on communication lets a ready kernel among the next 16 run first, a collective chain with slack is held while a more urgent chain needs its links, and holds that delay the device are shortened over up to four model passes, the fastest kept. The walk still rates bindings by the model of their list order, and only the bindings rolled out are scheduled. greedy-walk: as greedy, and the walk rates bindings by the model of their schedule. list: as the program lists them, with no rollout scheduled. Under greedy and greedy-walk, a memory capacity keeps kernel moves within the memory account's budget, and a call instance's kernels are not moved across its border. Chunk runs are planned on the events in rollout order, and no held chain is chunked; their split and join bytes are still checked against the memory account's points in program order. Main/info.json's lns.schedule counts what the schedules did, with lns.cpu_seconds.schedule. Default: greedy">,
    Option<"scheduleWinner", "schedule-winner", "bool", "true", "Write the answer's greedy schedule into its IR, whatever rollout-order is: each function body's kernels in the schedule's order, each collective as early as its operands allow, and a collective the schedule held after the kernel it is issued after. A callee called more than once takes its first call's order, or keeps its own when its calls hold collectives differently. Under rollout-order=list, an answer whose chunk runs are written keeps list order, the order its runs were planned in. Under greedy and greedy-walk it is required when chunks is not off, since the runs are planned on the schedule's order, which only schedule-winner writes; a callee that keeps its own order still has its runs written onto list order. Default: true">,
    Option<"tagOrder", "tag-order", "bool", "false", "With schedule-winner, number each written body's kernels and collectives (on their awaits) in their new order (distributed.order), for the search lowering pipeline's check-order. Default: false">,
    Option<"memoryScreen", "memory-screen", "std::string", "\"dominance\"", "Which children a search under a memory capacity rolls out. dominance: not a child whose memory account overflows more than the current plan's record, which would lose to it whatever its time; it is answered by a stand-in that loses every comparison, and checked again if met again. The search makes the same moves as with off for as long as both run, each screened child saving its rollouts, so under a finite search-rollouts it makes more moves. Check-parts and the bad-candidate error see only the plans rolled out, so they can meet different plans than with off. off: every child. Ignored without a capacity. log-progress's memory line and Main/info.json's lns.memory count the plans screened, those screened again when met again, and those rolled out after screening. Default: dominance">,
    Option<"memoryEntry", "memory-entry", "std::string", "\"fit\"", "How a search under a memory capacity picks its start and restart plans. fit: the start plan is nothing sharded if its memory account fits, else, as every restart's plan, an entry plan: random plans, each relieved toward (1 - memory-margin) of the capacity by placing digits (one axis, or two axes an edge relates, into a group, evicting the group's members in conflict with them) that lower the summed excess the most; the first that fits the capacity, else one walked down by entry-kicks (with entry-kicks=0, the one of least excess). It draws entry-draws plans, or one after an entry plan that missed the capacity, until an entry plan fits again. off: as without a capacity. Ignored without a capacity. log-progress's memory line and Main/info.json's lns.memory count the entry plans that fit and don't, their draws, relief steps and evictions, and log-progress gives the start plan. Default: fit">,
    Option<"entryDraws", "entry-draws", "unsigned", "4", "The most random plans an entry plan draws (memory-entry=fit). Must be positive. Untuned. Default: 4">,
    Option<"entryKicks", "entry-kicks", "unsigned", "8", "The most barred repairs that walk down an entry plan none of whose draws fits (memory-entry=fit), on the memory account alone, with no rollout: the draw of least overflow, then least excess, is destroyed in part (one whole group with chance entry-group-share, else a random sample of digits), relieved without seating the axes the destroy took, relieved again with no bar if it still misses the target, and replaced by the result when it overflows no more (so the walk may cross plateaus of equal overflow), until it fits. After an entry plan the walk leaves unfit, the next walks take half as many kicks, down to one, until an entry plan fits again. 0: no walk, and the draw of least excess is kept. log-progress's memory line and Main/info.json's lns.memory count the kicks and the entry plans they brought to fit. Untuned. Default: 8">,
    Option<"entryGroupShare", "entry-group-share", "double", "0.75", "The chance a kick of the entry walk (entry-kicks), or with pressure-walk-destroys a pressure repair's destroy, takes one whole group rather than a random sample of digits. In [0, 1]. Untuned. Default: 0.75">,
    Option<"pressureWalkDestroys", "pressure-walk-destroys", "bool", "false", "Whether a move that draws the pressure repair (memory-repair) destroys as the entry walk does (entry-group-share), rather than among lns-destroys; those destroys are counted as color-group and random. Ignored without a capacity or with memory-repair=off. Default: false">,
    Option<"memoryMargin", "memory-margin", "double", "0.02", "Relief aims at (1 - memory-margin) of the capacity, so that the plans it makes fit with room; a plan is still ranked by its overflow against the capacity itself. In [0, 1). Ignored without a capacity. Untuned. Default: 0.02">,
    Option<"memoryRepair", "memory-repair", "std::string", "\"pressure\"", "Whether a search under a memory capacity draws the pressure repair, which places the destroyed plan's wanted digits, relieves it (as entry plans are relieved) without seating the axes the destroy took digits from, fills it by the greedy repair and relieves it again, with no bar, if the aim is still unmet. pressure: while the current plan is feasible and its memory account overflows the capacity, a move draws it, aimed at (1 - memory-margin) of the capacity, with a chance that starts at 1, halves (down to 1/8) after each child whose account overflows no less than its parent's, whether or not the child is feasible or screened, and returns to 1 once the current plan overflows less or the search restarts; the other moves draw among the repairs as without a capacity. While the current plan fits but its account's peak is above the target, a move draws it with chance pressure-band-share, aimed at the capacity. Otherwise the moves are as without a capacity, drawing no other random number. off: never. Ignored without a capacity. log-progress's memory line and Main/info.json's lns.memory count the pressure repairs, their relief steps and evictions, their children whose account fits, those that overflow less than their parent and those that are their parent again, and the moves made from a feasible plan over the capacity and, with a positive share, in the band. Default: pressure">,
    Option<"pressureBandShare", "pressure-band-share", "double", "0", "The chance a move from a plan that fits the capacity but whose memory account peaks above (1 - memory-margin) of it draws the pressure repair (memory-repair=pressure). In [0, 1]. Untuned. Default: 0">,
    Option<"memoryCheck", "memory-check", "bool", "false", "Debug check of the memory account: on every evaluated plan, at its record binding, compares each kernel step's operand and result tiles and each edge's copy with the plan's parts, a difference failing the search. Builds the account without a capacity too. Default: false">,
    Option<"searchRollouts", "search-rollouts", "unsigned", "2000", "The budget, in rollouts: a new plan's start binding takes one and its binding walk one per trial binding; a plan met before costs none; the last move and its restart may spend past it. Must be positive. Untuned. Default: 2000">,
    Option<"bindingWalk", "binding-walk", "bool", "true", "Walk each new plan's binding from its start binding (binding-start) on the critical-path model, rolling out each descent's end, and points halfway back when it loses. Each step of a descent rates single moves that may speed up the model's critical path, at most binding-walk-moves of them, by the model at the moved binding, and takes the best. The best binding rolled out is kept. false rolls each plan out once, at its start binding. Default: true">,
    Option<"bindingWalkMoves", "binding-walk-moves", "unsigned", "3", "The most moves a step of the binding walk rates by the critical-path model, pricing the trial bindings it has not met before. When more pass its filter, the step rates those of least surrogate time: the model re-run on the step's own events with every collective over a moved group re-timed on its new link, which prices nothing and so cannot see a step the decomposer re-plans, or a unit re-derived, at the moved binding. A step that rates no improving move ends the descent, so a smaller cap can end a walk sooner and cheaper, short of the binding's local optimum. 0 rates every move that passes. Main/info.json's lns.walk_ratings counts the bindings the walks price. Untuned. Default: 3">,
    Option<"bindingStart", "binding-start", "std::string", "\"assignment\"", "The binding a new plan is first rolled out under and its walk starts from. assignment: the linear assignment of the plan's groups to mesh digits, each group charged, on each mesh digit of its prime, the time its share of the plan's communication takes on that digit's link, the events read at the median link; first-fit where every mesh digit of each group's prime has the same link, or where the plan's parts or events can't be read at the median link. first-fit: the first free mesh digits. Main/info.json's lns.assignment counts the plans solved, skipped and fallen back, and the solved ones moved off first-fit. lns.median_part_cache counts its median reads' hits and misses. Default: assignment">,
    Option<"partCache", "part-cache", "std::string", "\"on\"", "How a plan's parts are read. Each kernel's and edge's core (what its price and events read) is cached for the search; full parts (slots, assignments, layouts) are read only for the candidate log, check-parts, memory-check and the answer, under the mesh digits bound to the logical axes the op reads, and checked against their cores. on: an ordinary kernel's core is cached under which of its digits share a mesh digit and their primes, which is what its price reads; derivation units, term kernels and edges under the mesh digits bound to their logical axes. positional: every core under the mesh digits bound to the logical axes its op reads. off: every plan's parts are read fresh. check: as on, and every cache hit is also read fresh and compared, a difference failing the search. Main/info.json's lns.part_cache counts the hits and misses, in all and for kernels and edges apart, and the detail reads. Default: on">,
    Option<"searchMoves", "search-moves", "unsigned", "5000", "The cap on moves (one destroy and one repair each), since a search circling among plans met before spends no rollouts. Untuned. Default: 5000">,
    Option<"destroyFraction", "destroy-fraction", "double", "0.3", "A move unshards between 1 and this share of the current plan's sharded digits. In (0, 1]. Untuned. Default: 0.3">,
    Option<"patience", "patience", "unsigned", "100", "Moves without a new best (of the scope patience-scope names) before the search restarts from a random plan, or under a memory capacity with patience-on-overflow, without a new best or a fall of the episode's least overflow. Default: 100">,
    Option<"patienceScope", "patience-scope", "std::string", "\"overall\"", "Whose best a new best must beat to restart the patience count. overall: the whole search's, so that an episode that improves on its restart plan without beating the best of earlier episodes is still counted from the search's last new best or its restart, whichever is later. episode: the episode's own, so that an episode ends only once it has stalled. Main/info.json's lns.episodes gives each episode's best_moves, the moves made when its best was found. Default: overall">,
    Option<"patienceOnOverflow", "patience-on-overflow", "bool", "true", "Under a memory capacity, whether a move that lowers the least memory account overflow of the plans the episode under way has accepted also restarts the patience count, so that an episode still lowering its overflow is not cut short for failing to beat the best of earlier episodes. Only feasible plans count, and it applies whether or not some plan already fits. false: only a new best restarts it. Default: true">,
    Option<"earlyStop", "early-stop", "std::string", "\"on\"", "Whether the search ends before its budget once its significant bests stop arriving. A new best is significant when its time falls by at least early-stop-epsilon, relatively, from the last significant best's, or its feasibility or overflow differs; the start plan is. With t the rollouts spent when the last significant best was found, the search stops once the rollouts since reach max(early-stop-min-stall, early-stop-factor x t) and at least early-stop-restarts restarts have begun since, once its floor (early-stop-min-seconds or early-stop-min-rollouts) is released. Since a move whose child was met before, or was screened (memory-screen), spends no rollout, it also stops once the moves since its last rollout reach early-stop-idle-moves and at least early-stop-restarts restarts have begun since that rollout. Under a memory capacity, early-stop-overflow-hold may hold the stop off. Every new best is still kept as the answer. on: the search stops at the first of the two. off: it runs its whole budget. check: it runs its whole budget, and records where and by which rule it would have stopped and what it found after. Under on and check, log-progress logs the stop and Main/info.json's lns.early_stop gives it, with the rules' parameters. Default: on">,
    Option<"earlyStopEpsilon", "early-stop-epsilon", "double", "0.005", "The least relative fall in time from the last significant best that makes a new best significant (early-stop). In [0, 1). Untuned. Default: 0.005">,
    Option<"earlyStopRestarts", "early-stop-restarts", "unsigned", "2", "The restarts that must begin after the last significant best, or for early-stop-idle-moves after the last rollout, before the search stops early (early-stop). Untuned. Default: 2">,
    Option<"earlyStopMinStall", "early-stop-min-stall", "int64_t", "60", "The least rollouts since the last significant best before the search stops early (early-stop); below 0, twice patience. Default: 60">,
    Option<"earlyStopFactor", "early-stop-factor", "double", "1", "The rollouts since the last significant best must also reach this multiple of the rollouts spent when it was found before the search stops early (early-stop). Finite and non-negative. Untuned. Default: 1">,
    Option<"earlyStopIdleMoves", "early-stop-idle-moves", "int64_t", "-1", "The least moves since the last rollout before the search stops early for having rolled out no plan (early-stop); below 0, twice patience. Untuned. Default: -1">,
    Option<"earlyStopOverflowHold", "early-stop-overflow-hold", "bool", "false", "Under a memory capacity, whether the early stop (early-stop) is held off while the best plan's memory account overflows and the episode under way has lowered the least overflow of its accepted feasible plans within the last patience moves, however far above the best's. log-progress's memory line and Main/info.json's lns.memory count the moves at which a rule held but was held off. false: the stop is taken when a rule holds. Default: false">,
    Option<"earlyStopMinSeconds", "early-stop-min-seconds", "double", "30", "The floor on the early stop's stall rule: it can't end the search before the search has run this many seconds of CPU (its process CPU since it began, less logging, as Main/info.json's lns.best_trace counts it), so that a fast search that stalls early still gets a fair chance. The idle-moves rule, the backstop for an exhausted plan space, isn't held, nor are search-rollouts and search-moves, which end the search whatever the floor. CPU seconds depend on the machine, the build and, less than wall time does, the machine's load, so where the floor is released varies from run to run. The clock is read only before the first move at each rollout count, so the rollouts at the release, given as early-stop-min-rollouts, replay the run exactly. log-progress's floor line and Main/info.json's lns.early_stop.floor_release give the release. 0: no floor. Finite and non-negative. Default: 30">,
    Option<"earlyStopMinRollouts", "early-stop-min-rollouts", "int64_t", "-1", "A floor in rollouts in place of early-stop-min-seconds: the stall rule can't end the search before it has spent this many rollouts. The rollouts at which a run's floor was released (log-progress's floor line) replay that run exactly; for a run whose floor was never released, search-rollouts does. Below 0: none, early-stop-min-seconds applies. Default: -1">,
    Option<"lnsDestroys", "lns-destroys", "std::string", "\"random,blamed,opportunity,color-group,operator-neighborhood\"", "The destroys a move draws among, uniformly, as a comma list. random: a uniform sample of the current plan's sharded digits. blamed: a sample biased toward digits of low net score: the compute a digit saves on the critical path less the delay its communication causes critical kernels; an infeasible current plan, which has no scores, gets random's sample. opportunity: for an unsharded digit with no legal group, the members of one group of its prime that conflict with it (the group whose conflicting members' net scores sum least), removed so that the repair first places the digit there; the digit is drawn biased toward high estimated gain less the net scores given up; it is available only when some digit is blocked with such a group, and an infeasible current plan gets random's sample; its opportunity costs count in Main/info.json's lns.estimates. color-group: every digit of a uniformly drawn group. operator-neighborhood: every sharded digit a uniformly drawn kernel's slots read. fix: a Kempe exchange between two groups of one prime that the critical-path model expects to gain from under the inherited binding, taken apart so that the repair first places each moved digit where the exchange sends it; it is available only when some exchange gains more than 1e-9 of the current plan's model time, and its exchanges are ranked only when it is drawn. An unavailable draw is counted (lns.destroys.<kind>.unavailable) and another destroy drawn, spending no move. An unknown, empty or repeated name is an error, and so is a list of destroys that can be unavailable (opportunity, fix) only. Main/info.json's lns.destroys counts each kind's uses. Default: every destroy but fix">,
    Option<"lnsRepairs", "lns-repairs", "std::string", "\"greedy,regret\"", "The repairs a move draws among, uniformly, as a comma list. random: a uniform number of uniformly drawn digits added at uniformly drawn legal groups. greedy: the digit and group of highest estimated gain, one at a time while it is positive, now and then (5%) the second best instead, when it also gains. regret: one at a time, among the digits whose best estimated gain is positive, the one whose best group gains most over its second best, into its best group. The estimates count kernel time saved on the current plan's critical steps and communication added on every step, each event timed alone; Main/info.json's lns.estimates counts the gains and cpu_seconds.estimates their CPU. An unknown, empty or repeated name is an error. Main/info.json's lns.repairs counts each kind's uses. Default: greedy,regret">,
    Option<"gainLinks", "gain-links", "std::string", "\"hinted\"", "How the gain estimates of the greedy and regret repairs, the opportunity destroy and memory relief time the communication a digit adds (lns::GainLinks). A communicating term kernel or kind term counts its runs as kernel time and its collectives and communication ops as communication, under every mode but median. hinted: each share on its group's link in the parent (the median link for a new group). median: as hinted, but a communicating term's whole price counts as kernel time, priced at the median link. optimistic: each share on the fastest mesh digit's link. random: each share on a uniformly drawn mesh digit's link, drawn per share and estimate from a stream seeded by search-seed. Main/info.json's lns.estimates.links names the mode. Default: hinted">,
    Option<"searchSeed", "search-seed", "unsigned", "0", "Random seed of the search, so a run is reproducible from its command line. Default: 0">,
    Option<"unitPlans", "unit-plans", "std::string", "\"sparse\"", "Where a derivation unit's plan, and so its price, comes from: 'fixed' (the first string of its operator that dominates its contract, priced term by term) or 'sparse' (each unit priced by a sparse deriver over segment plans within unit-budget-doublings, read from an archive of first answers per mask, one at the mesh's own links and one at the median link; a plan is infeasible only where a unit refuses it, with a budget below its tile or a contract segment plans can't express; an operator with no derivation unit is a bad candidate, and any other failure to price a unit (the deriver's, a budget that never fits, an archived price its terms disagree with) fails the search as a fault of the pricing, at either link; the best plan is the answer; the repairs' gain estimates read units through the median archive; lns.units counts each archive's answers and their widenings per read of a unit (part-cache=check re-reads included, and a unit read again widens again), its keys and its deriver's work, lns.cpu_seconds.units.sparse their CPU, and lns.winner_units gives each unit of the answer with its plan text; the answer's unit plans are kept in the cost cache, where distributed-manifest-units with unit-plans=sparse and the same unit-budget-doublings reads them in the same context). Under sparse, dump-best lowers the winner's units as the search priced them. Default: sparse">,
    Option<"checkUnitPrices", "check-unit-prices", "bool", "false", "Debug check under unit-plans=sparse: each unit the search prices at the mesh's own links is compared with its plan text priced afresh with positional atom keys, and a difference fails the search. Default: false">,
    Option<"atomKey", "atom-key", "std::string", "\"on\"", "unit-plans=sparse: how the sparse derivers' atom ledgers key the terms and relayouts they price (lns::AtomKeyOptions): 'on' shares one price per canonical key, 'off' keys atoms by position, and 'check' also prices every atom a canonical key answered by its positional key and fails the search on any difference. 'check' changes only the search's time; 'off' can also change which first answers the derivers find (it keys the archives' answers and the estimates the derivers choose layouts by), and so the result. Default: on">,
    Option<"unitBudgetDoublings", "unit-budget-doublings", "int", "1", "unit-plans=sparse: a unit's byte budget per device is its unreplicated tile times 2^r, a stand-in for a device's capacity, floored at what the unit is handed and widened until its deriver has a plan (Main/info.json's lns.units.widened counts the doublings); below 0 every unit refuses and the plan is infeasible. Within -62 to 62. Untuned. Default: 1">,
    Option<"forcePartKeyFault", "force-part-key-fault", "std::string", "\"\"", "Debug only, for tests of how a part-cache difference fails the search: 'kernel' or 'edge' leaves the key axis of highest index out of the key of every kernel's or every edge's core, so that a hit may be stale. It needs a comparison of cores with fresh reads, else it is an error: part-cache=check, which compares every hit, or part-cache=on or positional with a candidate log (set-distributed-logging), memory-check or check-parts, whose detail reads compare each record's cores. 'carries' keys the chunk carries the search caches (chunks=search) by the op alone, so that a carry from another placement is reused; it needs part-cache=check, which compares every cached carry with a fresh read, and chunks=search, else it is an error. Default: none">,
    Option<"forcePricingFault", "force-pricing-fault", "std::string", "\"\"", "Debug only, for tests of how a pricing fault fails the search. Under unit-plans=sparse: forces every comparison of one pricing check to disagree, as if the pricing were wrong: 'atom-key' (the derivers' atom ledgers, with atom-key=check also given) or 'sparse-reprice' (a unit's archived plan priced again against its archived price). A suffix '@start', '@candidate' or '@estimate' confines it to the start bindings' assignments, the candidates' parts or the gain estimates; a comparison made and memoized in an earlier phase is not made again, so a confined check reaches only the comparisons first made in its phase. A check that can never fire is an error: its plans or mode not given, or a phase the search's other options leave without unit prices ('@start' under binding-start=first-fit, '@estimate' without an opportunity destroy, a greedy or regret repair). Any fault fails the search. Default: empty (none)">,
    Option<"chunks", "chunks", "std::string", "\"search\"", "Chunk runs at the stalls of a plan's rollout, where the device waits on a collective: the work beside it is split into chunks along a digit every item carries, so the collective's chunks overlap the work's. off: none. search: each plan's record binding is estimated once its binding walk ends, by the critical-path model with and without the runs proposed at its stalls (T_est = T_sim - (M(no runs) - M(runs))), and the plan ranks by that estimate; the walk compares bindings by their simulated times alone. winner: plans rank by their simulated times, and only the finalists propose runs. Under search and winner, the finalists (chunk-finalists) are judged once the search ends: runs proposed at every stall of the plan's rollout, pruned, then simulated in up to three rounds, each re-proposing at the stalls left, seeded with the round's runs; the answer is the finalist of least judged time, its runs written as distributed.chunk items when the mesh's overlap is emit or absent (not under backend, whose program emits no chunk). A stall is served only when its recoverable time exceeds what the cheapest run there could cost. Nothing is chunked on a mesh whose overlap is none. Under rollout-order=greedy or greedy-walk, chunks other than off needs schedule-winner. Where runs are proposed the memory account is built, for the bytes splits and joins hold. A run's items stay in one call instance. Main/info.json's lns.chunks counts the chunk price queries, their cache hits and the stalls found insignificant, with the chunk-price study under lns.chunks.prices, the stalls the estimates served by where their collective sits (in a sparse unit's end, elsewhere in a unit, or outside units) under lns.chunks.units, and the judged answer's stalls before and after its runs under lns.chunks.winner, each with the stalls' waits on resources (the time a stalled chain was queued for a link) by the kind of the collective it was queued behind, under wait_on_resources; lns.cpu_seconds.chunks gives chunking's CPU by part. Default: search, since runs recover time on plans whose rollouts stall; chunking takes about a quarter to a half of the search's CPU on large models.">,
    Option<"chunkFinalists", "chunk-finalists", "unsigned", "4", "The best plans by record judged with chunk runs at the end of the search, besides the best estimated plan and the best plan by simulated time when they aren't among them. Must be positive. Untuned. Default: 4">,
    Option<"runReach", "run-reach", "unsigned", "8", "The most kernel items a chunk run's candidate takes on one side of its collective, a safety bound on the walk. Must be positive. Default: 8">,
    Option<"chunkEstimate", "chunk-estimate", "std::string", "\"model\"", "How chunk runs are estimated under chunks=search. model: the stall screen, then the model. check: every significant stall, with no coverage screen, and every estimate judged as finalists are, its gaps to the first round's and the judged time logged in Main/info.json's lns.chunks.check; plans still rank by the estimate. Default: model">,
    Option<"chunkRefine", "chunk-refine", "std::string", "\"always\"", "Which plans chunks=search estimates with chunk runs. always: every plan's record binding, and plans rank by that estimate. credited: each plan's record binding is first credited (lns::creditedRollout: T_opt, the plain rollout less what its stalls' credits save the critical-path model) and estimated only when T_opt would beat the best estimated plan's time, a heuristic as T_opt is not a strict lower bound; an estimated plan ranks by its estimate, any other by T_opt, and the best estimated plan is always a finalist. Main/info.json's lns.chunks.refine counts the plans credited, those estimated (triggered) and the rest (skipped), and lns.cpu_seconds.chunks.credit the crediting's CPU. check: as credited, so the search takes credited's path, but every plan is also estimated, its estimate kept aside where credited would skip it; its extra estimates' CPU is lns.cpu_seconds.chunks.check, outside the total, though the prices they cache serve later plans, so the total compares with credited's only roughly; a query error in any estimate fails the search, as under always. Under credited or check with logging, Main/info.json's lns.chunks.credit reports the gap (T_opt - T_est) / T_est over the plans estimated (median, p95, largest, the count with T_est below T_opt, split by whether the reader cap (a reader ending no earlier than its inputs) took part of a credit, and for T_opt with each credit scaled by 1 - rho), rho beside the memory passes' threshold, the credit the leads didn't save, the reader cap's apart from the rest, the side walks' unlinked stops and shared kernels, the summed E of stalls on held chains, the answer's time and the best plan by T_opt alone, by the search's ranking and under check by T_est alone; under check also the skipped plans whose estimate beat the best refined one's when met and the best skipped estimate; each candidate log gains credited_time and refined. Any mode but always needs chunks=search. Default: always">,
    Option<"chunkSplitJoin", "chunk-split-join", "std::string", "\"pass\"", "How a chunk run's splits (the slices of a tile read chunk by chunk) and joins (the concatenate of an item's chunks read whole) are priced, in the run planner, the stall screen, the model's drop rule and the judged rounds alike. pass: every split and join takes one memory pass, 2 * bytes / M with M the memory channel's bandwidth, as the emitted program's slices and concatenates are copies to the scorer. free: no device time, which assumes the splits and joins fuse away, something the scorer does not model; it shows how much of a plan's chunking that cost decides. Either way a split or join counts its tile's bytes in the memory-held check. Default: pass">,
    Option<"memoryPasses", "memory-passes", "unsigned", "12", "The most times the chunked model is taken when its memory passes run (on a machine whose links can fill its memory channel, memory-rho). Must be positive. Untuned. Default: 12">,
    Option<"memoryRho", "memory-rho", "double", "0.15", "The least rho, the share of the memory channel one link's transfer takes, at which the chunked model runs memory passes. Finite and non-negative. Untuned. Default: 0.15">,
    Option<"memoryDamping", "memory-damping", "double", "0.75", "The share of a memory pass's own memory shares mixed with the shares of the pass before it. In (0, 1]. Untuned. Default: 0.75">,
    Option<"stallCoverage", "stall-coverage", "double", "0.005", "The stall screen: stalls whose collective is off the rollout's critical path are skipped, and the rest served largest first until those left sum below this share of the simulated time; there is no cap on how many are served. In [0, 1). Untuned. Default: 0.005">,
    Option<"checkParts", "check-parts", "std::string", "\"\"", "Debug check of the search's pricing: for the first N plans evaluated with a feasible record ('all' for every one; empty for none), at each one's record binding, compares the parts the plan was priced from (each kernel's slots and assignment, each edge collective's layouts and normal form) with the same parts read from the plan's IR with its decisions applied and its units manifested. The two readings price through the same cache, so prices are not checked independently. A unit's term kernel must also cost the term's price, which is that kernel's with its glue, within 1e-6 relative (lns::pricesAgree), since under atom keys that price may come from another placement's kernel. A difference fails the search. Units are manifested as the winner's lowering manifests them (unit-plans, unit-budget-doublings); under unit-plans=sparse each checked plan's unit plans are kept in the cost cache for this, as the answer's are, and a unit's relayouts are compared by whether they move something and their cost, not their layouts. A plan whose units the manifest doesn't lower yet (it reports 'not yet implemented', as for a relayout it can't lower) can't be checked: it draws a warning and stays a candidate. The readings comparison is the hard check; the check also lowers the plan up to and including kernel inlining, sums its kernels' distributed.latency and its collectives' planCollective durations, and remarks the leaf's sums against them with their deltas. The sum delta is only remarked, since the lowering can legitimately change the program the leaf prices: FuseCollectives (which can merge chains), MergeAdjacentTrivialKernels and a boundary chain sunk into its consumer (which can duplicate it). Default: empty">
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

def MergeIdenticalCollectivesPass
    : Pass<"distributed-merge-identical-collectives", "::mlir::ModuleOp"> {
  let summary = "Merges a distributed.Collective into an identical earlier one "
                "in the same block.";
  let dependentDialects = ["enzyme::distributed::DistributedDialect"];
  let description = [{
    Two distributed.Collective ops are identical when they read the same
    input_object value, produce the same output_type, have equivalent
    reduction bodies, and their meshes, reduction groups and mapping describe
    the same factors; discardable attributes are ignored. Each such pair
    moves the same data, so the later one is erased and the readers of its
    distributed.Await read the earlier collective's instead. Two base cases
    that communicate one value (two gathers that all-gather the same table)
    emit such pairs, as do two relayouts of one value to one layout. Once
    lowered, each collective gets its own channel id, and XLA does not merge
    collectives with different channel ids, so the pair has to be merged
    here.

    The axis metadata the collectives read is compared by structure: two
    values of pure metadata ops (axis.factor, axis.product, axis.map,
    distributed.GetPhysicalMeshAxes) are the same when their ops agree and
    their operands are the same, whether or not CSE merged them. A
    declarative one (distributed.LogicalMeshAxes) declares a distinct axis
    each time, so it is the same only as itself.

    Only collectives in one block merge, so the earlier one's result is
    available wherever the later one's was. A collective inside a loop body,
    a call's callee or another region never merges with one outside it. Only
    tensor inputs merge: a memref input may be written between the two. The
    collective's awaits merge to whichever of the two comes first, which
    dominates every reader of the other.

    Input tensors are compared by SSA value, so pure ops computing them
    (casts) should have been CSE'd first.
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
      2. A stablehlo.while of a constant trip count (an induction variable
         compared against a constant) is unrolled, so each trip is priced,
         collectives in the body included. A checkpoint segment loop, or one
         holding such a loop, stays rolled.
      3. CSE, then canonicalization with region simplification off.
      4. What it can't price is diagnosed as an error: a stablehlo.while
         left rolled, stablehlo.case and stablehlo.if (unless a case's index
         is a lookup of partition_id in constants, below), a call left after
         inlining, a collective kind without a normal form, and non-static
         shapes.

    A program that branches on the device, as a merged pipeline program runs
    each submesh's stage in a stablehlo.case indexed by a constant table read
    at partition_id, is priced per device class (ExportedDeviceClasses.h):
    the devices taking the same branches form a class, priced as the program
    with those branches inlined. Each class is timed on its own stream; a
    collective that several classes take part in starts once the last of
    them issues it, so a stage waits for the stages it receives from and the
    pipeline's bubble is priced. The headline is the class finishing last,
    the memory that of the class with the highest peak, and the report lists
    each class. graph and modules need a program of one class.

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
        alone, with nothing overlapped, so it bounds the makespan of a
        program of one device class (the time a class waits for other
        classes is not in it). A collective's time alone includes its
        traffic through the memory channel, which its planned price leaves
        out;
      - compute by op class, and collectives grouped by kind, digits and
        bytes with their serial and exposed time (the part that delays
        compute);
      - the top regions by time times multiplicity, and the backend's
        invocations and cache hits;
      - peak memory per device over the regions in program order, with and
        without donating the arguments the program declares donated
        (tf.aliasing_output), against the mesh's device_memory_capacity.
        Whether a peak fits is reported and never enforced;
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
    unique physical mesh's in-house cost backend arguments (cost_backend_args,
    RooflineBackend.h), else its device_flops and device_mem_bandwidth, else
    abstract defaults; the options override all of them. See ComputeCost.h for
    the model.

    With optimistic=true, each kernel instead gets one remark with the
    optimistic estimate: its ops' flops, the bytes it moves through memory
    under perfect fusion (OptimisticEstimate.h), and its price under the
    arguments' ceilings and launch (optimisticKernelPrice). A top-level
    func.func @kernel, the form dump-kernel-modules-to writes, is reported as
    a kernel too.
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
           "mesh's device_mem_bandwidth">,
    Option<"optimistic", "optimistic", "bool", "false",
           "Report each kernel's optimistic estimate in place of the per-op "
           "costs">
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
    `kernel cost <nanoseconds> slots <canonical slots>` (with ` plan fixed`
    or ` plan sparse <plan>` after the slots for a derivation unit, the
    sparse plan in formatSegmentPlan's form), where the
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
    Its remark's slots are the chunk's, the factor a mesh digit. With
    `extents = array<i64: ...>` as well, the chunk count is their product,
    and the chunk takes the digits that count reaches on output 0's tile from
    factor `f` on, each whole but the last (chunkDigitsFrom), each a slot
    factor: the chunk axis is cut into one mesh digit per digit taken.
  }];
  let dependentDialects = [
    "enzyme::axis::AxisDialect", "enzyme::distributed::DistributedDialect",
    "mlir::func::FuncDialect", "mlir::stablehlo::StablehloDialect",
    "mlir::sdy::SdyDialect"
  ];
  let options = [
    Option<"unitPlans", "unit-plans", "std::string", "\"sparse\"", "Where a derivation unit's plan comes from: 'fixed' or 'sparse' (see distributed-search-strategies). Under 'sparse' each unit is priced by the first answer of a sparse deriver of its own at the mesh's own links, within unit-budget-doublings; the remark names its segment plan. Default: sparse">,
    Option<"checkUnitPrices", "check-unit-prices", "bool", "false", "Under unit-plans=sparse, check each unit's price against its segment plan priced afresh, a difference failing the unit's pricing. Default: false">,
    Option<"unitBudgetDoublings", "unit-budget-doublings", "int", "1", "Under unit-plans=sparse: a unit's byte budget is its unreplicated tile times 2^r, floored and widened as in distributed-search-strategies; below 0 every unit refuses. Within -62 to 62. Default: 1">,
    Option<"dumpKernelModulesTo", "dump-kernel-modules-to", "std::string", "\"\"", "If non-empty, write each kernel module lowered on a cache miss, simplified, as a new file under this directory (see KernelCostQuery). Default: \"\"">,
    Option<"forcePricingFault", "force-pricing-fault", "std::string", "\"\"", "Debug only, for tests that a pricing fault is never cached as a unit's rejection. Under unit-plans=sparse, 'sparse-reprice' forces every unit's archived plan, priced again, to disagree with its archived price (as in distributed-search-strategies). Default: empty (none)">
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
    as one chunk `j` of `k`, the product of the attribute's `extents`, along
    the digits `k` reaches from the major end the attribute names on each
    tensor (chunkDigitsFrom), along each of which the term must be
    independent (termChunkRejection). Only the product of `extents` is read:
    the tile fixes the cut. The chunk is lowered on a copy of the mesh with a
    chunk axis cut into one mesh digit per digit taken (see ChunkAxis.h), the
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
    plan's lines follow a `plan <i>` line, in order. A relayout is priced by
    the collective between its layouts (relayoutForm), planned and priced at
    the mesh's cost parameters (priceForm); any other term alone by
    priceKindTerm, through its lowering: a local lowering is one kernel module
    annotated by the cost backend, and a lowering that communicates is cut at
    its collectives, each priced by priceForm and each local run between them
    a kernel module. A unit's price adds each term's kernel's glue
    (KernelCostQuery::priceUnitTerm), which a general plan, having no
    contract, doesn't have.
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
        mesh digit <m>: physical axis <a> stride <s> prime <q> swap class <c> term mesh index <t>

    where the term mesh index is the digit's index in refineToPrimeMesh's
    mesh, which also holds a digit for each extent-1 physical axis. A digit
    of a switch axis has its axis as its swap class, and a digit of a ring or
    line axis a class of its own, numbered past the axes.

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
        link <a>: bandwidth <B/ns> B/ns round latency <ns> ns in flight <n|unbounded>[ topology ring|line]
        memory: bandwidth <B/ns> B/ns event factor <f>
        device: flops <per ns> per ns launch latency <ns> ns vector width <n> capacity <bytes>|none
        mesh digit <m>: link <a> level <a> shared [][ lone step: bandwidth <B/ns> B/ns round latency <ns> ns]
        median link: bandwidth <B/ns> B/ns round latency <ns> ns

    with a link line per physical axis, giving the most collectives in flight
    on it and, on a ring or line axis, its topology, and a mesh digit line per
    mesh digit. A mesh digit on a ring or line axis also gives its lone-step
    link (lns::loneStepLink), the link estimates time a group alone on it
    with; on a switch axis that is the axis's link. The median link is over
    the mesh digits' lone-step links. The capacity is `memory-capacity`, else
    the mesh's device_memory_capacity.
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
    (lns::assignCarries), each `<name>x<extent>`, or
    `<read>><written>x<extent>` when the event names the digit differently
    on the tensor it reads and the one it writes. A name is
    `<a>@<stride>` for a digit of logical axis <a> at that stride within it,
    `s<s>.d<d>` for digit <d> of a tensor inside the unit of step <s>, or
    `s<s>.b<p>.<dim>@<stride>` for a digit of that unit's boundary tensor
    <p> (inputs, then outputs) that no logical axis of its binding names.
    Kernels and edges carry digits under any plan source; a unit's terms
    carry what their plan's pricing recorded, under a fixed plan or a sparse
    plan that is a chain, and not a communicating term's pieces.
    Times are nanoseconds. A remark `events match the sum of parts`
    follows when the two sums differ by at most half a nanosecond per
    communication event (the rounding of each step's price) plus 1e-9 of the
    larger sum's magnitude (floating-point summation), else a warning gives
    both. A
    plan with a rejected kernel or unit or an unplannable collective gives
    the remark `events infeasible: <reason>` instead.

    With `chunk-prices` (which needs `events`), one more remark gives the
    price of one chunk of each requested event along a digit it carries, at
    the largest count K the digit allows: the largest product of a prefix of
    its extent's prime factors, smallest first, within the default max-chunks
    of 8 (lns::chunkCounts: 6 at 6, 12 at 4; lns::ChunkPricer::perChunk):

      chunk prices
        event <i> <digit>: kernel K <K> query <ns> | query rejected: <reason> | refused at K: <reason> | not queried
        event <i> <digit>: collective K <K> chunk <ns> ns [<step>; ...] whole <ns> ns [<step>; ...]
        event <i> <digit>: kernel|collective no count

    A kernel event's chunk is the cost query lowered at the chunk's
    placement, the digit's major part of extent K on a chunk axis: an
    ordinary kernel's chunk mesh, or a unit term's kernel with its glue as
    the manifest builds it. `refused at K` is a unit term whose kind's base
    case admits the whole digit but not its major part, which then carries
    nothing for planning. Under `chunk-overlap=backend` nothing is queried.
    A communication event's chunk is its collective re-planned at the
    chunk's payload, at the link parameters the whole was priced at, beside
    the whole collective, each step `<kind> in <bytes> out <bytes> <ns> ns`;
    a unit's relayouts and a sparse plan's ends are read from the unit's
    plan laid out again. Asking for a digit the event doesn't carry is an
    error. A plan whose events are infeasible gets no chunk prices.

    Two more remarks follow: the chord in 1/k that chunk runs are planned
    at (lns::PricedChunkPrices, lns::chordPrice) for each requested kernel
    event whose digit allows a count, and the chunk-price study's counters
    (lns::ChunkStudy) over those chords' queries:

      chunk chords
        event <i> <digit>: c1 <ns> K <K> cK <ns> w <width> c(<k>) <ns> ...
        event <i> <digit>: c1 <ns> K <K> unpriced
      chunk study pairs <n> legal counts [<counts>:<pairs> ...] cached <n> widths <n> negative <n> refused at K <n> layouts <n>

    `c1` is the event's whole price and `cK` one chunk's at K, as queried,
    or c1 / K under `chunk-overlap=backend`; `w` is K cK / c1 - 1, which may
    be negative, or `none` when c1 is 0; `unpriced` when the query is
    rejected or refused. Each allowed count k gets its chord price c(k). The study counts the
    distinct (event, digit) pairs queried, by how many counts their digit
    allows; queries whose module the cost cache held; widths, and the
    negative ones; chunks refused at K; and units laid out again.

    With `memory` (which needs a legal `plan`, else it is an error), one more
    remark on the module gives what one device holds under the plan
    (lns::MemoryAccount), at each point of the program order: each kernel
    step, then `end`.

      memory: capacity <bytes>|none
        point <i> step <s>|end: held <bytes> [buffers <bytes>] copies [<edge step>:<bytes> ...]
        overflow <bytes> violation <bytes>

    Held counts:
    - main's arguments, at every point;
    - each kernel result, from its step to the last point reading it
      (directly or through edges; `end` reads main's results);
    - the copies listed: the output of each edge that moves data under the
      plan, from the first point after the edge through its last use. A
      kernel or `end` reading it uses it at that point. An edge reading it
      uses it through the first point after that edge if that edge moves
      data, else through that edge's own last use;
    - at a kernel step, `buffers`: the most that the values its body makes
      and reads itself hold at one body op, each from its op through its last
      reader in the body (printed only when the body has such values).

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

    With `schedule-rollout` (which needs `rollout`), the bound plan's events
    are also scheduled (lns::schedule, LnsSchedule.h: kernels moved into
    waits, collectives held for gaps, with urgency feedback), the list is
    timed again in that order, and one more remark gives:

      schedule rollout <ns> ns -> <ns> ns (<percent>%), model <ns> ns -> <ns> ns
        passes [<ns> held <n> biting <n> bites <ns>, ...] chosen <i>
        moved <n> of <kernels>, largest move <n>, pairs broken <n> of <n>
        holds [<event> after <op>|supplier: <ns> ...]
        held bytes peak list <bytes> scheduled <bytes> account <bytes>
        cpu schedule <us> us rollout <us> us

    where:
    - the first line gives the rollout's and the model's times of the list
      order and of the scheduled order;
    - `passes` gives per model pass its time, the chains it held, and the
      chains whose holds bit with the idle time traced to them; `chosen` is
      the pass whose decisions are the schedule;
    - `moved` is how far the kernel order departs from list order
      (lns::orderMoves);
    - `holds` gives each chain held in the chosen pass by its head, the kernel
      event it was issued after (or `supplier`) and how long;
    - `held bytes` is the most bytes one device holds while a kernel event
      runs, beyond main's arguments, in each order (lns::heldPeak, each
      event's tile from the memory account, lns::eventMemory), beside the
      account's own peak at the plan;
    - `cpu` is one schedule and one rollout of the list, each the least of
      five runs.

    Kernels are not moved between call instances, and under a capacity a
    kernel is moved only within the memory budget (each event's tile from the
    memory account; the machine's capacity, from the option or else the mesh,
    less the bytes the account's least point holds). `schedule-window`,
    `schedule-fill-threshold` and `schedule-feedback-passes` set the
    schedule's options.

    With `schedule-write`, the schedule is also written into the IR once every
    report has read the program, as distributed-search-strategies'
    schedule-winner writes its answer's, with the kernels and collectives
    numbered as tag-order numbers them. It can't be combined with
    chunks-write, whose runs are planned on list order.

    With `chunks` (which needs `rollout`), the rollout is estimated with chunk
    runs at its stalls as distributed-search-strategies' chunks=search
    estimates a plan's record binding, at its default options
    (lns::estimateRollout), and one more remark gives what that did:

      chunks
        event <i>: carries [<digit> ...]
        stall <op> on <event>: E <e> dependencies <d>[ resources <r> behind <event> (<kind>)[ hold edges <n>][ capped]] recoverable <e'>[ co-stall <event>] <outcome>
        candidate at <op>: <shape>[ fan-in] <digit> k <k> budget <b> items [<event> ...][ g <g>]...
        at <op>: run <r> kept | merged into run <r> | no run
        run <r> <digit>: [<event>:<count>[(<digit>)] ...] kept | dropped | not kept
        T_sim <t> T_est <t>

    Events are by index, and only those that carry a digit are listed, each
    digit as `carries` prints it. Stalls are in event order, each with its
    wait split as distributed-test-chunk-runs prints it and the stall
    screen's outcome (`served`, `off critical` or `below coverage`);
    candidates and outcomes are of the stalls served, in the order they are
    served, as distributed-test-chunk-runs prints them. A run
    is `dropped` when the model finds it unrealized, and `not kept` when the
    estimate with the runs is not below T_sim. Times print to six significant
    digits. A mesh whose `overlap` is `none` gives the remark
    `chunks: overlap none` instead; under `backend` a chunk's kernel time is
    the whole's share, with nothing queried.

    With `chunks-judge` (which needs `chunks`), the runs the estimate kept are
    judged as the plan search judges its finalists (lns::judgeRollout: pruned,
    then simulated in rounds), and one more line ends the remark:

        judged <t> rounds <n> pruned [<run> ...]

    with the judged time (T_sim when no round beat it), the rounds simulated
    and the kept runs pruned, numbered in the order they were kept.

    With `chunks-write` (which needs `chunks`), the bound plan's decisions are
    applied to the module and its runs written as `distributed.chunk` items
    (lns::chunkWrites), as the plan search writes its winner: the judged runs
    under `chunks-judge`, else those the estimate kept. Nothing is written
    under `backend`. This is the one case in which the pass changes the
    program.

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
    walk's price calls. Each step rates at most `walk-moves` moves, as the
    search's `binding-walk-moves`. Parts are read and rolled out as `rollout`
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
    Option<"chunkOverlap", "chunk-overlap", "std::string", "\"emit\"",
           "How a chunk's kernel time is read for `chunk-prices`' chords: "
           "`emit` queries the chunk the program would emit, `backend` takes "
           "the whole's share, as a backend that streams by itself "
           "(overlap=backend) is modelled, and queries nothing.">,
    Option<"dumpKernelModulesTo", "dump-kernel-modules-to", "std::string",
           "\"\"",
           "If non-empty, write each kernel module lowered on a cache miss, "
           "simplified, as a new file under this directory (see "
           "KernelCostQuery).">,
    Option<"rollout", "rollout", "bool", "false",
           "Report the time of the bound plan of `plan` and `binding` when "
           "one device runs its events, beside its sum of parts and its "
           "critical-path model.">,
    Option<"scheduleRollout", "schedule-rollout", "bool", "false",
           "With `rollout`, also schedule the bound plan's events and report "
           "the schedule and its times.">,
    Option<"scheduleWrite", "schedule-write", "bool", "false",
           "With `schedule-rollout`, also write the schedule into the IR as "
           "distributed-search-strategies' schedule-winner writes its "
           "answer's, numbering the kernels and collectives as tag-order "
           "does.">,
    Option<"scheduleWindow", "schedule-window", "unsigned", "16",
           "With `schedule-rollout`, how many list positions past a waiting "
           "kernel a kernel run in its place may come from.">,
    Option<"scheduleFillThreshold", "schedule-fill-threshold", "double", "0",
           "With `schedule-rollout`, the least share of a kernel's time that "
           "the wait it fills must last; 0 for none.">,
    Option<"scheduleFeedbackPasses", "schedule-feedback-passes", "unsigned",
           "3",
           "With `schedule-rollout`, the most model passes after the "
           "first.">,
    Option<"chunks", "chunks", "bool", "false",
           "With `rollout`, also estimate the rollout with chunk runs at its "
           "stalls, as the plan search's chunks=search does, and report "
           "them.">,
    Option<"chunksWrite", "chunks-write", "bool", "false",
           "With `chunks`, also apply the bound plan's decisions and write its "
           "runs as distributed.chunk items, as the plan search writes its "
           "winner.">,
    Option<"chunksJudge", "chunks-judge", "bool", "false",
           "With `chunks`, also judge the runs the estimate kept, as the plan "
           "search judges its finalists, and report the judged time and the "
           "runs pruned.">,
    Option<"chunkSplitJoin", "chunk-split-join", "std::string", "\"pass\"",
           "With `chunks`, how a run's splits and joins are priced, as the "
           "plan search's chunk-split-join: `pass` or `free`.">,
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
    Option<"gainLinks", "gain-links", "std::string", "\"hinted\"",
           "How `gains`, `repair` and `relief` time communication, as the "
           "search's `gain-links`: median, hinted, optimistic or random "
           "(drawn from a fixed seed).">,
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
           "it, else at the capacity: the draft is relieved without seating "
           "the axes `remove` took (listed as `barred`), filled by the "
           "greedy repair and relieved again, with no bar, if the aim is "
           "still unmet, and the remark lists each placement and add, then "
           "`fits` or `unfit` against the aim with the plan.">,
    Option<"walk", "walk", "bool", "false",
           "Run the binding walk on `plan` from `binding` (first-fit "
           "without one) and report its path, trials and end.">,
    Option<"walkMoves", "walk-moves", "unsigned", "3",
           "The most moves a step of `walk` rates, as the search's "
           "binding-walk-moves; 0 rates every move that passes the walk's "
           "filter.">,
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
    Option<"unitPlans", "unit-plans", "std::string", "\"sparse\"",
           "How every print prices derivation units: 'fixed' (their "
           "fixed plans) or 'sparse' (by the first answer of a sparse "
           "deriver of their own within distributed-search-strategies' "
           "default budget, at the mesh's own links or the median link as "
           "the print reads the program, each price at the mesh's own "
           "links checked afresh on its unit). Default: sparse">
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

    Each op's key is the root of a derivation tree decimated at
    `decimation-threshold`. When the option is omitted, the threshold is the
    module's distributed.decimation_threshold, which is what every other pass
    reads (convert-main-to-distributed-function records it; a module without
    it is not decimated). When the key has more rule choices than the
    threshold, the whole tree is derived at the finest stride that keeps at
    most that many at the root, or, when no stride keeps that few, at the
    first stride that keeps only the choices every stride keeps. The header of such a key adds its stride and the number of choices
    kept out of its total:

      derivations of <key> (stride <p>: <kept> of <total> choices)

    With `choices=1`, each remark goes on to list the key's kept rule choices
    in their order, each with its rule, its ordinal in the rule's own order
    (as a plan's text names it, at every stride) and its decimation level:

        choice <rule>:<ordinal> level <level> <choice>

    With `statistics=1`, a remark on the module counts the work the
    pass's derivations did: keys derived, set lookups with their cache hits
    and misses, rule steps, factor products with the strings they formed, and
    dominance tests. `statistics=2` adds the same counts for each key derived,
    in the order its set was completed, with ` at stride <p>` after a key
    derived at a stride other than 1.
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
    Option<"listChoices", "choices", "bool", "false",
           "List each key's kept rule choices with their ordinals and "
           "decimation levels">,
    Option<"decimationThreshold", "decimation-threshold", "unsigned",
           "::mlir::enzyme::distributed::kDefaultDecimationThreshold",
           "The most rule choices an op's key may keep before its derivation "
           "tree is derived at a coarser stride; 0 never decimates. When "
           "omitted, the module's distributed.decimation_threshold is used, "
           "or 0 if the module has none">,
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
           "collective-permute, swap (a permute exchanging the digits of "
           "equal-extent atoms, as the collective decomposer prices it), "
           "local-slice">,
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
    ListOption<"strides", "strides", "int64_t",
               "Stride of each atom within its axis, parallel to extents; 1 "
               "for every atom when omitted">,
    ListOption<"axisExtents", "axis-extents", "int64_t",
               "Extent of each mesh axis; when omitted, the largest stride "
               "times extent over the axis's atoms">,
    ListOption<"topologies", "topologies", "std::string",
               "Topology of each mesh axis: switch, ring or line; switch "
               "when omitted">,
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
      <name>: behind <event>
      critical [<name> ...]

    with a start line per activity in statement order (operators add their
    delay), an `exposed` line per event given some of an operator's delay, a
    `slices` line per operator whose delay went to events, splitting it by
    event, a `behind` line per event that waited for a link, naming the event
    it last waited behind, and the activities on the critical path in
    statement order. The optional `distributed.test_moments_per_activity`
    integer attribute sets the guard (default 2000).

    The timeline is statements separated by `;`:

      channel <name> <capacity>
      link <name> <capacity> [in-flight <n>]
      op <name> seconds <s> [uses <channel>:<bytes>,...] [after <name>,...]
      event <name> [latency <l>] uses <channel>:<bytes>,... [after <name>]
          [issue <name>]

    Capacities are in bytes per ns, seconds and latencies in ns. A `channel`
    is shared by its users; a `link` serves events under the in-flight rule
    (LnsSimulation.h), at most `n` in flight (no limit without the clause),
    and operators can't use it. Operators run in statement order; `after`
    names earlier activities: what an operator waits on, or an event's one
    supplier. `issue` names an earlier operator, the event's issue point: it
    is released once both its supplier and that operator have finished. A
    malformed timeline, or a simulation the guard stops, is an
    error on the module. The program is left unchanged.
  }];
}

def TestChunkRunsPass
    : Pass<"distributed-test-chunk-runs", "::mlir::ModuleOp"> {
  let summary = "Test pass: plans chunk runs at the stalls of a synthetic "
                "event list and reports them as remarks.";
  let description = [{
    Reads an event list, a machine and per-event chunk prices from the
    module's `distributed.test_chunk_runs` string attribute, times the list
    with the plan search's rollout, reads its stalls (lns::findStalls) and
    plans runs at them (lns::planRuns, ChunkRuns.h) with fixed prices. Reports,
    each as a remark on the module:

      chunk runs @<module name>                      (for a named module)
      time <t>
      stall <op> on <event>: E <e> dependencies <d>[ resources <r> behind
          <event> (<kind>)[ hold edges <n>][ capped]][ co-stall <event>]
      candidate at <op>: <shape>[ fan-in] <digit> k <k> budget <b>
          items [<event> ...][ g <g>][ unpriced]
          [ refused by memory][ reach][ window capped]
      at <op>: run <r> kept | merged into run <r> | no run
      run <r> <digit>: [<event>:<count>[(<digit>)] ...]
      queries <n>

    with stalls in event order, each stall's candidates and outcome in the
    order stalls are served, a run's item with the digit it uses where that
    isn't the run's (the stalled collective's), and `queries` the distinct
    (event, digit) pairs asked for a chunk price. A stall's wait splits into
    its wait on dependencies, while its chain is under way, and, when a step
    of its chain waited for a link, its wait on resources behind the holder:
    the collective the hold walk (lns::findStalls) reaches in at most
    `hold-edges` edges, with its kind as lns::describeHolderKind names it.
    A candidate whose window spans more than `window-events` list events is
    not scored: it has no `g` and is marked `window capped`.
    With `expand`, it also expands the runs (lns::expand), times the expanded
    list and reports:

      expanded time <t>
      expanded [<event> | <event>#<j> | split(<event>)#<j> | join(<event>) ...]
      expanded behind <event> <holder>                (per event that waited)

    where `<holder>` is the event of the original list that `<event>`, as
    expanded, last waited behind for a link (lns::collapseTimes).

    With `model`, the runs are those of lns::chunkedRollout (ChunkModel.h),
    and it also reports, when runs were proposed:

      model rho <rho> memory passes on|off
      model without <M0> with <M1> passes [<time> ...]
      model passes read <n> without [<time> ...] with [<time> ...]
      plain model without <P0> with <P1>
      dropped run <r>                                 (per run dropped)
      estimate <T_est> | estimate keeps no runs
      plain estimate <T_sim - (P0 - P1)>
      expanded <S1> error <%> plain error <%> model gap <M1 - S1>

    `passes` lists each pass's time of M1. The two models' passes are taken
    in step, and `passes read` gives the pass both are read at, with each
    model's pass times (M0 may hold more, taken before runs were dropped).
    `plain` is the model without memory passes. M1, P1 and S1 are taken with
    the runs not dropped, S1 by
    the rollout of their expanded list; the errors are the estimates' against
    S1 in percent, and the gap is in whole ns.

    The list is statements separated by `;`:

      launch <ns>
      overlap <none|emit|backend>
      memory <bandwidth> [factor <f>] [capacity <bytes>]
      link <name> <bandwidth> [in-flight <n>]
      op <name> seconds <s> [after <event>,...] [bytes <b>] [chunk <c>]
          [out <bytes>] [held <bytes>] [section <n>] [carries <digit>,...]
          [refused <digit>,...]
      event <name> uses <link>:<bytes>,... latency <l> [after <event>]
          [issue <op>] [out <bytes>] [held <bytes>] [carries <digit>,...]

    Bandwidths are bytes per ns, times ns. `launch` is required: the
    machine's launch latency, the stall threshold. `overlap` is the mesh's
    (default none): under `emit` a chunked collective's chunks are
    collectives of their own, each released after the one before it and
    paying its whole latency; otherwise they are pieces of one, whose
    latencies the in-flight rule overlaps. `memory` defaults to an
    unbounded channel, no memory traffic for events (`factor`, the event
    memory factor, 0) and no capacity. Each `link` is a physical axis's link
    under the in-flight rule, at most `n` in flight (no limit without the
    clause). An `op` is a kernel event: `bytes` its touched bytes, `chunk` its
    price per chunk at the largest count its digit allows (default its
    seconds over that count), `refused` the carried digits whose chunk at
    that count its base case refuses (so it doesn't carry them for a run),
    `section` its section (default 0). An op or event's `step`, accepted with
    `issue`, is ignored here. An `event`
    is one collective step. `after` names earlier events: an op's inputs, or
    an event's one supplier. `issue` names an earlier op, the event's issue
    point (lns::CommEvent::issueAfter), as a schedule's held chain has: it is
    released once both have finished, and a stall on its chain is not served.
    `out` is the bytes of the event's tile (default 0), which a split or join
    of it copies when `split-join` charges it and the memory-held check
    counts; `held` the bytes held at its point, checked against `capacity`.
    A digit is `<name>x<extent>`, or
    `<read>><written>x<extent>` for one the event reads and writes under
    different names, a name being `<axis>@<stride>`, axes named freely; a
    run continues from one event into another that reads it where the
    first's written name is the second's read name. A malformed list, a
    rollout the guard stops, `max-chunks` below 2, `run-reach` or
    `hold-edges` of 0, a `stall-coverage` outside [0, 1), `judge` without
    `model` or an unknown `split-join` is an error on the module. The program
    is left unchanged.

    With `screen`, the stalls are screened before planning
    (lns::screenStalls: those off the critical path skipped, the rest taken
    largest E' first until those left sum below `stall-coverage` of the time,
    and each taken served when its E' exceeds what the cheapest run there
    could cost, lns::leastRunCost), and after the stalls, per stall in event
    order:

      screen <op>: served | insignificant | off critical | below coverage

    Only the stalls served are planned. Without `screen` every stall is, except
    that under `model` the insignificant ones are not.

    With `judge` (which needs `model`), the estimate's runs are judged by
    simulating them in rounds (lns::judge, ChunkModel.h), and it reports:

      judge pruned <digit>: [<event>:<count> ...]     (per run pruned)
      round <r> time <t>                              (per round simulated)
      round <r> run <j> <digit>: [<event>:<count> ...]
      judged <t> runs <n>
      judged largest stall <e>                        (when a round won)

    `judged` is the fastest round's time, or the rollout's when no round beat
    it, with that round's run count, and the largest stall found on the
    events at that round's collapsed times.

    With `credits`, the stalls' credits (lns::stallCredits, of every stall
    found) follow the stalls, per credited chain and then their counters:

      credit <op> on <event>: <digit> k <K> prefix [<event> ...] <work>
          suffix [<event> ...] <work> exposure <E'> latency <L> credit <c>
      credit counters unlinked <n> work <w> shared <n> credit <c>

    With `model` too, the time the credits give the plain rollout
    (lns::creditedRollout, T_opt) follows, with the two plain models it is
    read from, or `none` when no chain has a credit and no model is taken:

      credit models without <M_0> with <M_credit> | credit models none
      credited time <T_opt>
  }];
  let options = [
    Option<"maxChunks", "max-chunks", "unsigned", "8",
           "The most chunks any event is emitted in">,
    Option<"runReach", "run-reach", "unsigned", "8",
           "The most kernel items a candidate takes on one side of its "
           "collective">,
    Option<"expand", "expand", "bool", "false",
           "Also expand the runs, and time and list the expanded events">,
    Option<"holdEdges", "hold-edges", "unsigned", "4",
           "The most hold edges the printed stalls' hold walk takes">,
    Option<"windowEvents", "window-events", "unsigned", "256",
           "The most list events a candidate's window may span to be "
           "scored">,
    Option<"momentsPerActivity", "moments-per-activity", "unsigned", "2000",
           "The rollouts' guard: moments per activity before a rollout "
           "fails">,
    Option<"model", "model", "bool", "false",
           "Plan through lns::chunkedRollout and report its estimate against "
           "the expanded runs' rollout">,
    Option<"memoryPasses", "memory-passes", "unsigned", "12",
           "With `model`, the most times the model is taken when the memory "
           "passes run">,
    Option<"memoryRho", "memory-rho", "double", "0.15",
           "With `model`, the least rho at which the memory passes run">,
    Option<"screen", "screen", "bool", "false",
           "Screen the stalls before planning (lns::screenStalls), as the "
           "plan search does">,
    Option<"stallCoverage", "stall-coverage", "double", "0.005",
           "With `screen`, the share of the time below which the stalls "
           "left are not served; in [0, 1)">,
    Option<"judge", "judge", "bool", "false",
           "With `model`, also judge the estimate's runs by simulating them "
           "in rounds (lns::judge)">,
    Option<"credits", "credits", "bool", "false",
           "Also report each stalled chain's credit (lns::stallCredits), "
           "and with `model` the credited time (lns::creditedRollout)">,
    Option<"splitJoin", "split-join", "std::string", "\"pass\"",
           "How a run's splits and joins are priced "
           "(lns::SplitJoinCharge): `pass`, one memory pass each, or `free`, "
           "no device time">,
  ];
}

def TestLnsSchedulePass
    : Pass<"distributed-test-lns-schedule", "::mlir::ModuleOp"> {
  let summary = "Test pass: times a synthetic event list with the plan "
                "search's critical-path model and rollout, schedules it, and "
                "reports the times and the schedule as remarks.";
  let description = [{
    Reads an event list and a machine from the module's
    `distributed.test_events` string attribute, in
    distributed-test-chunk-runs' grammar, where an event may also take

      issue <op>

    and an op or event may also take `step <n>`, the step it is part of (by
    default one of its own): ops sharing a step stand for one kernel op with
    several events, as a unit's terms do, and an event of that step for its
    own communication. `issue` names an earlier op, an event's
    issue point (lns::CommEvent::issueAfter): the
    event is released once both its supplier and that op have finished.
    Times the list with lns::criticalPathModel and lns::rollout and reports,
    each as a remark on the module:

      events @<module name>                          (for a named module)
      model <time> rollout <time>
      model critical [<event> ...] rollout critical [<event> ...]
      <event>: model <start> <finish> rollout <start> <finish>

    with each timing's critical path in list order, and a line per event in
    list order. A communication event starts when it is admitted.

    With `schedule`, it also schedules the list (lns::schedule,
    LnsSchedule.h) and reports:

      pass <i> model <time> held <n> allowances [<event>: <ns> ...]
          bites [<event>: <ns> ...]
      pass <i> hold <event>[ after <op>]: <ns>
      chosen pass <i> order [<op> ...]
      hold <event>[ after <op>]: <ns>
      moves <moved> largest <distance> pairs broken <broken> of <pairs>
      scheduled model <time> rollout <time>
      held peak list <bytes> scheduled <bytes>

    with a `pass` line per model pass, its hold allowances and bites by chain
    head, and a `pass ... hold` line per chain it held; the pass whose
    decisions are the schedule (the fastest by the model, the later of those
    tied) and its kernel order; a `hold` line per chain held in that pass,
    with the op it was issued after unless that is its supplier, and how long
    it was held; how far the order departs from list order (lns::orderMoves);
    the times of the list in scheduled order (lns::scheduledList); and the
    peak bytes held in list and scheduled order (lns::heldPeak). Each event's
    tile is its `out`, and the schedule keeps within the budget its tiles and
    `memory`'s capacity set. A schedule that differs between two runs on the
    list is an error.

    A malformed list or a rollout the guard stops is an error on the module.
    The program is left unchanged.
  }];
  let options = [
    Option<"schedule", "schedule", "bool", "false",
           "Also schedule the list and report the schedule">,
    Option<"window", "window", "unsigned", "16",
           "With `schedule`, how many list positions past a waiting kernel "
           "a kernel run in its place may come from">,
    Option<"fillThreshold", "fill-threshold", "double", "0",
           "With `schedule`, the least share of a kernel's time that the "
           "wait it fills must last; 0 for none">,
    Option<"feedbackPasses", "feedback-passes", "unsigned", "3",
           "With `schedule`, the most model passes after the first">,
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
        fan-out tensor <n>: terms [<t> ...] disagree on [d<id> ...]

    Terms and tensor nodes are numbered as distributed-print-general-plans
    numbers them. A `star` line lists a star that joins several plan digits,
    one entry per tensor of its segment (`-` where it has none); an end's
    `contract` lists, per mask digit, the contract digit it holds there as
    `<dimension>.<digit>`, or `-`; `lineage` lists each lineage class of
    several digits. A `fan-out` line names a tensor node read by several
    terms other than relayouts whose base cases disagree on some of its
    digits: one reader can hold the digit's dimension, another reads it
    whole. The node has one holding, so where a rule wants its readers to
    differ it puts a relayout on the stricter read; the line shows a fan-out
    with no such break.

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
          contracts unkeyed <n> moves refused <n>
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

def DistributedRankArgumentPass
    : Pass<"distributed-rank-argument", "::mlir::ModuleOp"> {
  let summary = "Replaces an export's partition_id with a rank argument.";
  let dependentDialects = [
    "mlir::func::FuncDialect", "stablehlo::StablehloDialect"
  ];
  let description = [{
    Runs on the output of distributed-to-stablehlo, for backends that reject
    stablehlo.partition_id and stablehlo.replica_id. Each device's rank comes
    in as data instead:

    - The public @main takes a trailing tensor<Nxui32>, N being
      mhlo.num_partitions, with mhlo.sharding "{devices=[N]<=[N]}". It enters
      @main_per_device through custom_call @Sharding and
      @SPMDFullToShardShape, as every other argument does.
    - @main_per_device takes it as a trailing tensor<1xui32> and reshapes it
      once to the scalar that replaces every partition_id it reaches. Both
      arguments carry the unit attribute distributed.device_rank; an
      executor feeds iota(N), so device i gets [i].
    - Each callee that reads the rank, directly, in a nested region or
      through its own callees, takes the scalar as a trailing argument, and
      each func.call of it passes the scalar on.
    - replica_id becomes the constant 0.

    A module without partition_id gets no argument, so the pass is
    idempotent. Input it can't take is a diagnostic: no @main_per_device
    called once from @main (a bare per-device @main is not supported), no
    positive mhlo.num_partitions, more than one replica, a function reading
    the rank that @main_per_device doesn't reach through func.call or that
    something other than such a func.call references, or a partition_id
    beside an existing rank argument.
  }];
}

def LowerFftToDotPass
    : Pass<"distributed-lower-fft-to-dot", "::mlir::ModuleOp"> {
  let summary = "Lowers stablehlo.fft to real dot_generals against constant "
                "DFT matrices.";
  let dependentDialects = ["mlir::stablehlo::StablehloDialect"];
  let options = [
    Option<"blockSize", "block-size", "int64_t", "128",
           "The longest 1-D transform done as one dense stage, whose "
           "matrices are at most block-size squared; longer ones are split "
           "four-step with N1 at most this. Default: 128">,
    Option<"split", "split", "std::string", "\"largest-first\"",
           "How a length above block-size is split into N1 * N2: "
           "'largest-first' (N1 the largest divisor at most block-size) or "
           "'balanced' (N1 the divisor nearest the L-th root of N among those "
           "keeping the fewest levels L). Default: largest-first">,
  ];
  let description = [{
    For backends without an FFT or complex types (Trainium), run on the
    device-local program after partitioning. Every stablehlo.fft in the
    module, inside a function or not (FFT, IFFT, RFFT, IRFFT, over 1 to 3
    dimensions, with any batch), becomes one 1-D transform per transformed
    dimension:
    - at most block-size: real dot_generals of the (real, imaginary) halves
      against host-computed cosine and sine matrices, 2 for a real input and
      4 for a complex one, every other dimension free;
    - above: four-step Cooley-Tukey, a dense stage, a twiddle multiply and a
      recursive stage, then a transpose and reshape into frequency order.
    The result is wrapped back in stablehlo.complex (IRFFT: the real half).
    Every fft is checked before any is rewritten. One the lowering cannot
    take is an error and the module is left unchanged: a dynamic shape, an
    element type other than f32 or f64, FFT or IFFT operand dimensions that
    differ from fft_length, a zero length, or a length with a prime factor
    above block-size.
  }];
}

def LegalizeCollectiveGroupsPass
    : Pass<"distributed-legalize-collective-groups", "::mlir::ModuleOp"> {
  let summary = "Rewrites an exported program's collectives whose groups the "
                "mesh's runtime does not run into chains it runs.";
  let dependentDialects = ["mlir::stablehlo::StablehloDialect"];
  let options = [
    Option<"summary", "summary", "bool", "false",
           "Report a remark on the module counting the collectives rewritten "
           "and left, collective_permutes included, and the number of "
           "collective_permutes seen">,
  ];
  let description = [{
    For runtimes that run only some collective groups (trn2's NeuronLink
    torus), run on a per-device StableHLO program from any partitioner. It
    reads the module's unique distributed.PhysicalMesh; one without
    collective_groups runs every group, and the program is left unchanged.

    Every all_gather, all_reduce, reduce_scatter and all_to_all is decoded
    onto the mesh's digits as the exported-program scorer decodes it
    (HloCollectiveDecoding.h). One whose groups the rule rejects
    (admitsGroup, CollectiveCost.h) becomes one collective per digit of its
    group, each the footprint of that digit, so a digit the rule rejects on
    its own is carried by the ring enclosing it as the search's lowering
    carries it (CollectivePrimitiveBuilders.h). The chain delivers what the
    op delivered: all_gather gathers the minor digit first, reduce_scatter
    scatters the major digit first, and all_to_all exchanges each digit
    between dimensions split out of its split and concat dimensions.
    Variadic ops are rewritten per operand. New collectives get channel
    handles above every handle in the module.

    An op whose every group the rule admits is left unchanged. A rejected
    op is left unchanged, with a warning saying why, when its groups are not
    all products of the same digits covering every device once, listed in
    one order of those digits (any order for all_reduce), when a digit lies
    on no ring the rule runs, or when a reduction carried by its ring has no
    identity.

    Under linked_permutes, a collective_permute is run when its pairs close
    into cycles and each joins devices the rule links (admitsPermuteMove).
    Another one whose pairs permute the digits of every device's id is
    rewritten into one step per cycle of digits, parallel cycles of prime
    digits merged: a cycle the rule runs stays a collective_permute, and any
    other becomes the exchanges swapFootprint realizes it as, all_to_alls
    over one digit each through a scratch split of the payload. One whose
    pairs shift every device by one along a sequence of digits, wrapping
    around (a halo exchange over the digits holding a dimension), is
    rewritten into one permute per run of those digits, minor run first, each
    run the longest whose own shift the rule runs: after the first, each
    moves on only what carried out of the runs before it, and a select on the
    device's digits keeps the last run's value that reached it. A rejected
    permute whose pairs don't close into cycles, as a pipeline's sends
    between stages don't, miss a device, neither permute nor shift digits,
    whose exchange lies on no ring the rule runs, or whose shift over a single
    digit is no single link, is left unchanged with a warning.
  }];
}

def SplitRuntimeOffsetAccessesPass
    : Pass<"distributed-split-runtime-offset-accesses", "::mlir::ModuleOp"> {
  let summary = "Splits runtime-offset accesses whose static offsets pass a "
                "target's limit into accesses under it.";
  let dependentDialects = ["mlir::stablehlo::StablehloDialect"];
  let options = [
    Option<"staticOffsetLimit", "static-offset-limit", "int64_t", "0",
           "The largest static offset span, in bytes, the target encodes for "
           "a runtime-offset access; 0, the default, for no limit">,
    Option<"summary", "summary", "bool", "false",
           "Report a remark on the module counting the accesses split and "
           "left over the limit">,
  ];
  let description = [{
    For targets that encode the static part of a runtime-offset access's
    address in a narrow field (neuronx-cc refuses one past 4 GiB), run on a
    per-device StableHLO program from any partitioner. Without a limit the
    program is left unchanged.

    The static offset span of a dynamic_slice, dynamic_update_slice, gather
    or scatter is the bytes, from the start of the tensor it reads or writes,
    up to the last element it reaches with every runtime start at 0. One
    over the limit is cut along one dimension into the fewest, equal pieces
    whose spans are under it:
    - a dimension a dynamic_slice or dynamic_update_slice starts at a runtime
      position: each piece moves the start, clamped first, by its place, and
      the tensor is not cut;
    - a dimension whose start is known (a constant, a dimension the access
      covers whole, or one a gather or scatter does not index): the tensor is
      sliced into the pieces, each accessed at start 0, and the results (for
      dynamic_update_slice and scatter, with the positions outside the access
      kept) are concatenated.
    A cut that keeps the tensor whole is taken first. A gather or scatter is
    not cut along a dimension it indexes or batches over. An access no one
    dimension can be cut to fit is left unchanged, with a warning.
  }];
}

#endif // ENZYME_AD_JAX_DISTRIBUTED_PASSES
