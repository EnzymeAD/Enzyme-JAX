// The built-in grammar kinds. Each kind has a file holding its signature,
// checks and recognizer, and its base case where it has one; a kind's rules
// may have a file of their own (DftRules.cpp). Builtin.cpp registers them all.

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_GRAMMARKINDS_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_GRAMMARKINDS_H

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"

#include "llvm/ADT/BitVector.h"

namespace mlir::enzyme::distributed {

// Registers the kinds, recognizers and rules the distributed compiler itself
// defines.
void registerBuiltinGrammarEntries(GrammarRegistry &registry);

// Registers the `dft` kind, the recognizer of complex FFT and IFFT ops as
// `dft`, and the rules on it (Dft.cpp).
void registerDftKind(GrammarRegistry &registry);

// Registers the rules on `dft`; the kind must be registered (DftRules.cpp).
void registerDftRules(GrammarRegistry &registry);

// Registers the `twiddle` kind (Twiddle.cpp).
void registerTwiddleKind(GrammarRegistry &registry);

// Registers the `relayout` kind (Relayout.cpp).
void registerRelayoutKind(GrammarRegistry &registry);

// The normal form of the collective a relayout of a tensor from layout `input`
// to layout `output` costs on `termMesh`, or nullopt when the layouts are
// identical and nothing moves. It needs no term op: it builds the collective
// in scratch IR (see partsOfScratchEmission) at `loc` and normalizes it, so a
// caller with two layouts gets the same collective that relayout's `lower`
// emits (Relayout.cpp).
// Fails, with an error at `loc`, if the layouts' cuts don't nest into common
// atoms, or if the emitted collective can't be normalized.
FailureOr<std::optional<NormalizedCollective>>
collectiveFromLayouts(PhysicalMeshOp mesh, const TermMesh &termMesh,
                      const TensorAssignment &input,
                      const TensorAssignment &output, Type elementType,
                      Location loc);

// Emits, at `builder`'s insertion point, the one atomic collective that moves
// `localInput` from layout `input` to layout `output` on `termMesh`, and
// returns its result, of type `outputType`. Fails, with an error at `loc`, if
// the layouts' cuts don't nest into common atoms.
//
// The collective is built over common atoms, so it is priced as one normalized
// collective.
FailureOr<Value>
buildRelayoutCollective(OpBuilder &builder, Location loc, PhysicalMeshOp mesh,
                        const TermMesh &termMesh, const TensorAssignment &input,
                        const TensorAssignment &output, Value localInput,
                        RankedTensorType outputType);

// The operator axes that occur on both an input and an output of `roles`
// (Common.cpp).
llvm::BitVector getBothSidedAxes(OperatorAxesAttr roles);

// The roles and params of a base case's op.
struct RolesAndParams {
  OperatorAxesAttr roles;
  DictionaryAttr params;
};

// The roles and params of `op`, a GrammarTermOp or a program op that
// recognize() describes (Common.cpp).
RolesAndParams getRolesAndParams(Operation *op);

// Whether `params` marks the inverse of a dft or twiddle (Common.cpp).
bool isInverse(DictionaryAttr params);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_GRAMMARKINDS_GRAMMARKINDS_H
