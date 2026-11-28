#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_CLASSES_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_CLASSES_H

// Which digits a term can be chunked along (ChunkAxis.h).
//
// A chunk is independent of the others: chunk `j` of a term is computed from
// chunk `j` of its inputs alone. A scan along the digit, a window across it or
// a reduction over it breaks that, and so does communicating over it, so a
// chunk digit is one no mesh digit holds, on which the term is free:
// - for most kinds, a digit whose operator axes are all Free or pure batch,
//   or a digit of a batch dimension past the kind's own;
// - for a kind whose input and output elements coincide along paired
//   dimensions (a relayout, which is a collective), a digit that stays local
//   at the same range of a paired dimension on both sides, whatever its axes'
//   sharding types, since the collective then pairs that tile digit with
//   itself.
// The chunk holds the same digit of its class on every tensor that carries
// it, and every tensor that has that digit carries it.

#include "src/enzyme_ad/jax/Dialect/Distributed/ChunkAxis.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/OpAssignments.h"

#include <optional>
#include <string>

namespace mlir::enzyme::distributed::lns {

// Why `chunk` is not an independent chunk of the term of `entry` with `roles`
// and `params` at `assignment`, or none when it is. `chunk` has one entry per
// tensor of the assignment, each naming a digit of its tensor or none.
std::optional<std::string> termChunkRejection(const GrammarKindEntry &entry,
                                              OperatorAxesAttr roles,
                                              DictionaryAttr params,
                                              const TermAssignment &assignment,
                                              const TermChunk &chunk);

// Why the chunk `onChunkAxis` holds (readingOnChunkAxis of `reading`, the
// kernel's own reading) is not an independent chunk of the kernel, or none
// when it is. The rule above applies to every body op that carries the chunk,
// described by recognize(): a term's kind, or a Shardy rule, under which a
// chunk on a reduction factor, or on a factor an op needs whole (an
// order-dependent op: a slice, reverse or sort along it), is refused. An op
// that a lowering-only base case lowers at the chunk's placement (an iota
// along the chunked dimension) is free along it: that base case reads the
// position from the decoded coordinates.
std::optional<std::string>
kernelChunkRejection(const KernelReading &reading,
                     const KernelReading &onChunkAxis);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_CHUNK_CLASSES_H
