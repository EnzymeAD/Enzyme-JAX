#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_PER_DEVICE_LOWERING_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_PER_DEVICE_LOWERING_H

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/TermLowering.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ShardyKernelLowering.h"

#include <map>

namespace mlir::enzyme::distributed {

// Reports an error on `op` and returns false if a tensor it takes or yields is
// not ranked, since the per-device lowering types tensors by their dimensions.
// Partitioning axes operands are skipped, and a call also checks its callee's
// results.
bool checkRankedTensors(Operation *op);

// The body of the one reduction group of `collective` that reduces over
// physical digits, which a per-device collective carries; the factors of its
// groups are read through `resolve`. Reports an error on `collective` and
// returns null if there are several such groups or the body isn't one that
// stablehlo::classifyReduceBlockKind recognizes. The collective must reduce
// over some physical digit.
Region *getCarriedReductionBody(DistributedCollectiveOp collective,
                                SlotResolver resolve = readSlotFactors);

// Builds a local kernel before `builder`'s insertion point, reading `operands`
// and returning `resultTypes`, with an empty body block whose arguments have
// the operands' types. A local kernel has no slots and declares no
// partitioning, so the rest of the pipeline treats it as trivially local.
// `tag` is the manifest's term tag (kDerivationTermAttrName), or null.
DistributedKernelOp buildLocalKernel(OpBuilder &builder, Location loc,
                                     ValueRange operands, TypeRange resultTypes,
                                     Attribute tag);

// The base case of an ordinary registered grammar kind that `op` is an
// instance of (dft), or null.
const GrammarKindEntry *getRegisteredBaseCase(Operation *op);

// Whether `kernel` is a term kernel: its body is one distributed.Term and the
// reshapes and transposes that convert views around it (ManifestUnits'
// buildTermKernel). The per-device lowering cuts such a kernel at the term's
// collectives, as pricing does, instead of running Shardy on it.
bool isTermKernel(DistributedKernelOp kernel);

// A value of a term kernel's lowering that a glue kernel, the term or the
// kernel's results read.
struct TermKernelValue {
  enum class Kind {
    // A kernel argument, by its number.
    Argument,
    // A result of the glue kernel before the term.
    GlueBefore,
    // A result of the term.
    TermResult,
    // A result of the glue kernel after the term.
    GlueAfter,
  };
  Kind kind;
  unsigned index;
};

// The glue of a term kernel (the reshapes and transposes around its term)
// that the per-device lowering emits as local kernels of their own, and where
// each value the lowering's pieces read comes from.
struct UnfoldedTermGlue {
  // Per side, the glue kernel's body as a module holding @kernel, which takes
  // the device's tiles the glue reads and returns those the rest of the kernel
  // reads; null when the side's glue all folds, or it has none. Before the
  // term, it holds only the chains that don't fold.
  OwningOpRef<ModuleOp> before, after;
  // Per argument of each glue kernel, what it reads.
  SmallVector<TermKernelValue> beforeReads, afterReads;
  // Per term operand, what the term reads there: a kernel argument or a
  // result of the glue kernel before it. A folded chain is read where it
  // starts, a kernel argument, by the term's first run.
  struct TermOperand {
    TermKernelValue source;
    bool folded;
  };
  SmallVector<TermOperand> termOperands;
  // Per term operand whose folded chain a later piece or a term output
  // reads, the result of the term's first run that exports the chain's
  // output, numbered after the run's own results (getFoldedGlueOutputs).
  std::map<unsigned, unsigned> foldedOutputs;
  // Per kernel result, its value. Glue after the term that folds into its last
  // run yields the term's result.
  SmallVector<TermKernelValue> results;
};

// The glue of term kernel `kernel` at `reading`, on `mesh`, that doesn't fold
// into the term's run next to it, and where the lowering's pieces read their
// values. Pricing charges each glue kernel as a run of its own, since a term's
// cut prices only folded glue, as free (KernelCostQuery::priceTermKernel).
// `cut` is the kernel's term cut without glue (cutAtCollectives), whose
// pieces decide which chains fold. Fails, with errors emitted, on whatever
// the lowering's reading of the kernel's ops (readTermKernelOp) refuses.
FailureOr<UnfoldedTermGlue> buildUnfoldedTermGlue(DistributedKernelOp kernel,
                                                  const KernelReading &reading,
                                                  PhysicalMeshOp mesh,
                                                  const TermPieces &cut);

// Lowers one kernel as distributed-per-device-lowering does: reads its
// assignment and classifies its body ops, then rewrites it to the per-device
// types of its operands and results, with base-case ops lowered directly and
// the rest through Shardy. `kernel` must already have its slots refined
// (refineKernel).
//
// Only the kernel, its slots and the mesh are read, so the result is the one
// the pass produces for the same kernel in a module. The checks the pass makes
// on edges to neighbouring casts, anchors and calls pass vacuously for a
// kernel whose operands are function arguments and whose results are only
// returned.
//
// The exception is a term kernel: the pass cuts it into several kernels and
// collectives, while here it stays one kernel with its term lowered in a
// manual computation, which fails for a base case that communicates
// (KernelCostQuery prices such a kernel through its term's cut instead).
//
// Reports errors on the kernel's ops and returns failure when something can't
// be lowered.
LogicalResult lowerKernelPerDevice(DistributedKernelOp kernel,
                                   const ShardyKernelLoweringOptions &options);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_PER_DEVICE_LOWERING_H
