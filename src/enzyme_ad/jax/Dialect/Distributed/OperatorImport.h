// The vocabulary the grammar kinds read imported operators in: what a frontend
// tag or a matched HLO op becomes as a term, the decline that carries why it
// isn't one, and the checks the kinds' readers share. The kinds' tag readers
// and matchers (GrammarKindEntry::readTag, matchOperation) produce these, and
// distributed-import-operators builds the terms.

#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OPERATOR_IMPORT_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OPERATOR_IMPORT_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"

#include <optional>
#include <string>

namespace mlir::enzyme::distributed {

// A term input laid out along the data: its dimension i lies along the
// data's dimension dataDimensions[i], with the same extent. The term gives
// it the data's axes on those dimensions, in the data's order.
struct AlignedInput {
  Value value;
  SmallVector<int64_t> dataDimensions;
};

// A result of the replaced op that is nonzero for each element of the
// output's dimensions other than `reducedDimensions` where the output holds
// a value that isn't finite along those. The term has no such output; the
// import computes it from the term's output when the result is used.
struct NonFiniteStatus {
  unsigned result;
  SmallVector<int64_t> reducedDimensions;
};

// A term to build in place of an op: `kind` applied to `data`, whose
// dimensions `ownDimensions` are the kind's own, in the kind's order, and
// whose other dimensions are batch. Its inputs are the data, then the
// `aligned` inputs. A stencil also has its `kernel`, which is already laid
// out as the kind spells it. The term's output replaces the op's result 0.
struct TermRequest {
  StringRef kind;
  Value data;
  Value kernel;
  SmallVector<int64_t> ownDimensions;
  DictionaryAttr params;
  // For a kind whose one own dimension is a param (rotate), that param's
  // name. The term then keeps the data's dimension order rather than putting
  // the own dimension first, and the param is set to the own dimension's
  // place in the term. Empty for the other kinds.
  StringRef ownDimensionParam;
  // A scan from the back: the term's data and output are reversed along the
  // scanned dimension.
  bool reverse = false;
  SmallVector<AlignedInput> aligned;
  std::optional<NonFiniteStatus> status;
  // The ops besides the matched one that spell the operator, between it and
  // its data (a rotate's slice pair). Each is erased once the term leaves it
  // unused, and kept for its other users otherwise.
  SmallVector<Operation *> spellingOps;
};

// Whether an op is taken as a term, or declined with the condition it fails.
// Every condition a term's verifier would check is checked while reading, so
// a taken request always builds a term that verifies.
struct Reading {
  std::optional<TermRequest> request;
  std::string declineReason;
};

Reading take(TermRequest request);

Reading decline(const Twine &reason);

// Why `op` doesn't have `numOperands` operands and one result, statically
// shaped tensors of one element type, or none.
std::optional<std::string> checkTensors(Operation *op, int64_t numOperands);

// Why `dimensions`, named by attribute `name`, aren't distinct dimensions of
// a tensor of `rank`, or none.
std::optional<std::string> checkDimensions(ArrayRef<int64_t> dimensions,
                                           int64_t rank, StringRef name);

// Why `result` doesn't have `data`'s shape, which every kind keeps, or none.
// `ownDimensions` are the kind's dimensions; the others are batch.
std::optional<std::string> checkSameShape(RankedTensorType data,
                                          RankedTensorType result,
                                          ArrayRef<int64_t> ownDimensions);

// `type` as the IR prints it, for decline reasons.
std::string printType(Type type);

// Reads a tag's composite_attributes, keeping the first problem found.
struct TagAttributes {
  DictionaryAttr attributes;
  std::optional<std::string> problem;

  void fail(const Twine &reason);

  // Fails on any attribute not in `known`.
  void rejectOthers(StringRef kind, ArrayRef<StringRef> known);

  Attribute lookup(StringRef name, bool required);

  std::optional<int64_t> readInteger(StringRef name, bool required);

  bool readBool(StringRef name);

  std::optional<StringRef> readString(StringRef name);

  // A list of integers, as an array of integers (a Python list or tuple, as
  // jax.lax.composite writes it) or a dense integer array (a NumPy array).
  std::optional<SmallVector<int64_t>> readIntegers(StringRef name);
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OPERATOR_IMPORT_H
