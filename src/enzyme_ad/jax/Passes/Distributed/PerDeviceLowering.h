#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_PER_DEVICE_LOWERING_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_PER_DEVICE_LOWERING_H

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/TermLowering.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ShardyKernelLowering.h"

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

// Whether `op` is the term of a term kernel when it is the kernel's one op
// besides glue: a distributed.Term, or a program op whose lowering-only base
// case has terminal factors (hasTerminalFactors), over which it may
// communicate.
bool isKernelTerm(Operation *op);

// Whether `kernel` is a term kernel: its body is one term (isKernelTerm) and
// the reshapes and transposes that convert views around it (ManifestUnits'
// buildTermKernel, or clustering's glue). The per-device lowering cuts such a
// kernel at the term's collectives, as pricing does, instead of running Shardy
// on it.
bool isTermKernel(DistributedKernelOp kernel);

// The term of `kernel`, a term kernel.
Operation *getKernelTerm(DistributedKernelOp kernel);

// The base case that lowers `term`, the term of a term kernel: its kind's
// entry, or null for a kind without a base case.
const GrammarKindEntry *getKernelTermEntry(Operation *term);

// The grammar kind `op` is a term of, or for a program op its op name: the
// kind a term's pieces are recorded under.
std::string getKindName(Operation *op);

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

// A communicating term kernel's pieces as the per-device lowering emits them:
// the glue kernels around the term, which hold the glue (the reshapes and
// transposes around the term) that doesn't fold into the term's runs, and the
// term's cut with the glue that does fold inside its runs. Also records where
// each value the pieces read comes from.
struct TermKernelPieces {
  // The term's cut as the lowering emits it: a term input whose glue chain
  // folds is read where the chain starts by the first run, which exports the
  // chain's output to later readers, and glue after the term that folds
  // makes the last run produce the term's result through it.
  TermPieces termCut;
  // Per side, the glue kernel's body as a module holding @kernel, which takes
  // the device's tiles the glue reads and returns those the rest of the kernel
  // reads; null when the side's glue all folds, or it has none. Before the
  // term, it holds only the chains that don't fold.
  OwningOpRef<ModuleOp> before, after;
  // Per argument of each glue kernel, what it reads.
  SmallVector<TermKernelValue> beforeReads, afterReads;
  // Per term input of `termCut`, what it reads: a kernel argument, where a
  // folded chain starts, or a result of the glue kernel before the term.
  SmallVector<TermKernelValue> termOperands;
  // Per kernel result, its value. Glue after the term that folds into its last
  // run yields the term's result.
  SmallVector<TermKernelValue> results;
};

// The pieces of term kernel `kernel` at `reading`, on `mesh`, as the
// lowering emits them, so that pricing prices exactly the emitted runs and
// glue kernels (KernelCostQuery::priceTermKernel). `cut` is the kernel's term
// cut without glue (cutAtCollectives), whose pieces decide which chains fold.
// Fails, with errors emitted, on whatever the lowering's reading of the
// kernel's ops (readTermKernelOp) refuses, or when a base case fails.
FailureOr<TermKernelPieces> buildTermKernelPieces(DistributedKernelOp kernel,
                                                  const KernelReading &reading,
                                                  PhysicalMeshOp mesh,
                                                  TermPieces cut);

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
