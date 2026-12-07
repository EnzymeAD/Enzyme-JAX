#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_COLLECTIVEIDENTITY_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_COLLECTIVEIDENTITY_H

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"

#include <utility>

namespace mlir::enzyme::distributed {

// Decides when two collectives are identical, so that one can stand for both
// (distributed-merge-identical-collectives): they read the same input value,
// agree in their properties, result types and reduction bodies (discardable
// attributes and locations aside), and their other operands, the meshes,
// reduction groups and mapping, describe the same factors.
//
// Those operands are axis metadata, which the pipeline builds afresh at each
// rewrite site and which CSE does not always merge (metadata at module level
// sits in a graph region). Two values of pure metadata ops (MetadataTrait and
// Pure) are the same when their ops agree and their operands are the same in
// turn. A declarative metadata op, such as a logical mesh axis declaration, is
// not pure: each one declares a distinct axis, so its value is only ever the
// same as itself. So is any other value, a tensor above all.
//
// Remembers the metadata values it has compared, so one instance serves a
// whole walk: metadata ops it has seen must keep their operands. Tensor
// operands may be rewired, since they are compared by identity.
class CollectiveIdentity {
public:
  // Equal for identical collectives.
  llvm::hash_code hash(DistributedCollectiveOp collective);
  bool equal(DistributedCollectiveOp lhs, DistributedCollectiveOp rhs);

  // Treats `value` as `representative` from now on, as a value the lowering
  // will replace by it: the await of a collective that merges into an
  // earlier one, so that collectives reading the two awaits match too.
  void alias(Value value, Value representative) {
    aliases[value] = representative;
  }

private:
  Value getRepresentative(Value value) const;
  llvm::hash_code hashValue(Value value);
  bool sameValue(Value lhs, Value rhs);

  llvm::DenseMap<Value, Value> aliases;
  llvm::DenseMap<Value, llvm::hash_code> hashes;
  llvm::DenseMap<std::pair<Value, Value>, bool> sameValues;
};

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_COLLECTIVEIDENTITY_H
