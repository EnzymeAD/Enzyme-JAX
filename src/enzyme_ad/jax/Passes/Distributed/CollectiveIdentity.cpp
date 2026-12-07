#include "src/enzyme_ad/jax/Passes/Distributed/CollectiveIdentity.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Traits.h"

#include "mlir/IR/OperationSupport.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir::enzyme::distributed {

namespace {

constexpr OperationEquivalence::Flags kCollectiveFlags =
    OperationEquivalence::IgnoreLocations |
    OperationEquivalence::IgnoreDiscardableAttrs;

// The op defining `value` when it is pure axis metadata, which is compared by
// structure; null for any other value, which is only the same as itself.
Operation *getPureMetadataOp(Value value) {
  Operation *op = value.getDefiningOp();
  if (op && op->hasTrait<OpTrait::enzyme::axis::MetadataTrait>() &&
      isMemoryEffectFree(op))
    return op;
  return nullptr;
}

} // namespace

llvm::hash_code CollectiveIdentity::hash(DistributedCollectiveOp collective) {
  return OperationEquivalence::computeHash(
      collective, [&](Value value) { return hashValue(value); },
      OperationEquivalence::ignoreHashValue, kCollectiveFlags);
}

bool CollectiveIdentity::equal(DistributedCollectiveOp lhs,
                               DistributedCollectiveOp rhs) {
  // The reduction bodies' block arguments and results, which the region
  // comparison marks as it goes.
  llvm::DenseMap<Value, Value> marked;
  return OperationEquivalence::isEquivalentTo(
      lhs, rhs,
      [&](Value left, Value right) {
        return success(marked.lookup(left) == right || sameValue(left, right));
      },
      [&](Value left, Value right) { marked[left] = right; }, kCollectiveFlags);
}

Value CollectiveIdentity::getRepresentative(Value value) const {
  while (Value representative = aliases.lookup(value))
    value = representative;
  return value;
}

// Pure axis metadata is acyclic, so neither recursion below needs to guard
// against meeting a value again before it is done.
llvm::hash_code CollectiveIdentity::hashValue(Value value) {
  value = getRepresentative(value);
  if (auto found = hashes.find(value); found != hashes.end())
    return found->second;
  Operation *op = getPureMetadataOp(value);
  llvm::hash_code hash =
      op ? llvm::hash_combine(
               OperationEquivalence::computeHash(
                   op, [&](Value operand) { return hashValue(operand); },
                   OperationEquivalence::ignoreHashValue,
                   OperationEquivalence::IgnoreLocations),
               cast<OpResult>(value).getResultNumber())
         : hash_value(value);
  hashes[value] = hash;
  return hash;
}

bool CollectiveIdentity::sameValue(Value lhs, Value rhs) {
  lhs = getRepresentative(lhs);
  rhs = getRepresentative(rhs);
  if (lhs == rhs)
    return true;
  Operation *lhsOp = getPureMetadataOp(lhs);
  Operation *rhsOp = getPureMetadataOp(rhs);
  if (!lhsOp || !rhsOp ||
      cast<OpResult>(lhs).getResultNumber() !=
          cast<OpResult>(rhs).getResultNumber())
    return false;
  std::pair<Value, Value> key{lhs, rhs};
  if (auto found = sameValues.find(key); found != sameValues.end())
    return found->second;
  bool same = OperationEquivalence::isEquivalentTo(
      lhsOp, rhsOp,
      [&](Value left, Value right) { return success(sameValue(left, right)); },
      /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations);
  sameValues[key] = same;
  return same;
}

} // namespace mlir::enzyme::distributed
