#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSPLAN_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSPLAN_H

#include "src/enzyme_ad/jax/Dialect/Distributed/Dialect.h"
#include "src/enzyme_ad/jax/Passes/Distributed/AxisDecisions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/SharedOpRef.h"

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallVector.h"

#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// The plan search's view of a program: its logical axes split into prime
// digits, which digits may not share a mesh digit, and the mesh digits
// themselves; and plans, which colour the sharded logical digits so that each
// colour group is bound to one mesh digit.
//
// Digits of one logical axis are interchangeable, so a group records only
// which axes it holds a digit of (at most one per axis) and their prime. A
// logical axis is named by its index in DigitProgram::axes, a mesh digit by
// its index in DigitProgram::meshDigits.
namespace mlir::enzyme::distributed::lns {

// The logical axes with users in `moduleOp`, in walk order. Every search over
// the module reads its axes from here, so that all see the same order.
std::vector<TypedValue<LogicalMeshAxisType>>
findAllLogicalAxes(ModuleOp moduleOp);

// One factor of full extent per axis of the module's GetPhysicalMeshAxes,
// built detached with `builder` at `loc`. The pipeline's CSE deletes an unused
// module-level GetPhysicalMeshAxes, so one is built from the module's
// PhysicalMesh when none is left. Fails, with an error emitted, when there is
// no unique physical mesh.
FailureOr<llvm::SmallVector<SharedOpRef<axis::AxisFactorOp>>>
findAllPhysicalAxes(ModuleOp moduleOp, OpBuilder &builder, Location loc);

struct LogicalAxis {
  TypedValue<LogicalMeshAxisType> value;
  // getPrimeFactors of the axis's extent, major first.
  llvm::SmallVector<uint64_t> primes;
};

struct MeshDigit {
  unsigned physicalAxis;
  // The digit's stride within its physical axis.
  uint64_t stride;
  uint64_t prime;
  // Mesh digits of one swap class and prime are interchangeable hardware.
  // On a switch axis the class is the physical axis: every pair of its
  // devices is one hop apart, so any relabelling of its digits is a symmetry.
  // On a ring or line axis each digit has a class of its own, numbered past
  // the physical axes: a group's hops and closure depend on its digit's
  // stride, and no rotation or reflection maps one digit's groups onto
  // another's. Two switch axes with equal links keep classes of their own,
  // though exchanging them is a symmetry too: the search does not fold it.
  unsigned swapClass;
  // The digit's index in refineToPrimeMesh's mesh for a contract of one digit
  // per physical axis, each whole. That mesh keeps an extent-1 digit for each
  // extent-1 physical axis, which has no MeshDigit here, so the two index
  // spaces differ on meshes with such axes.
  unsigned termMeshIndex;
};

struct DigitProgram {
  llvm::SmallVector<LogicalAxis> axes;
  // Per axis, the sorted indices of the axes whose digits may not share a
  // mesh digit with its digits, itself included: LogicalAxisOverlap's
  // relation. Each logical axis is read whole by every slot, so this
  // axis-level relation is the digit-level one.
  llvm::SmallVector<llvm::SmallVector<unsigned>> conflicts;
  // The prime factors of each physical axis, physical axes in mesh order and
  // major first within one.
  llvm::SmallVector<MeshDigit> meshDigits;

  // Fails, with an error emitted, when the module has no unique physical
  // mesh.
  static FailureOr<DigitProgram> build(ModuleOp moduleOp);

  unsigned digitCount(unsigned axis, uint64_t prime) const;
  unsigned meshDigitCount(uint64_t prime) const;
  bool conflict(unsigned axis, unsigned other) const;
};

// The prime digits of `mesh`'s physical axes, physical axes in mesh order and
// major first within one: DigitProgram::meshDigits, which needs only the mesh.
llvm::SmallVector<MeshDigit> primeMeshDigits(PhysicalMeshOp mesh);

// A colour group: the axes it shards one digit of `prime` of, sorted and
// distinct.
struct Group {
  uint64_t prime;
  llvm::SmallVector<unsigned> axes;

  Group(uint64_t prime, llvm::ArrayRef<unsigned> axes);

  friend bool operator==(const Group &lhs, const Group &rhs) {
    return lhs.prime == rhs.prime && lhs.axes == rhs.axes;
  }
  friend bool operator<(const Group &lhs, const Group &rhs) {
    return std::tie(lhs.prime, lhs.axes) < std::tie(rhs.prime, rhs.axes);
  }
};

// Group order carries no meaning beyond indexing a Binding.
struct Plan {
  llvm::SmallVector<Group> groups;
};

// A plan with its group order dropped: two plans are the same plan exactly
// when their ids are equal.
struct PlanId {
  // Sorted by (prime, axes).
  llvm::SmallVector<Group> groups;

  friend bool operator==(const PlanId &lhs, const PlanId &rhs) {
    return lhs.groups == rhs.groups;
  }
  friend bool operator<(const PlanId &lhs, const PlanId &rhs) {
    return lhs.groups < rhs.groups;
  }
  friend llvm::hash_code hash_value(const PlanId &id);
};

// One mesh digit index per group of a plan, in group order.
using Binding = llvm::SmallVector<unsigned>;

PlanId planId(const Plan &plan);

// `[<prime>:{<axes>} ...]`, the groups in the order given.
std::string formatGroups(llvm::ArrayRef<Group> groups);

// (axis, prime) -> how many of the axis's digits of that prime are sharded.
std::map<std::pair<unsigned, uint64_t>, unsigned> counts(const Plan &plan);

// Empty when `plan` is legal, else the reason for the first failure among:
// an empty group; more groups of a prime than mesh digits of it; an axis with
// more sharded digits of a prime than it has; two conflicting axes in one
// group.
std::optional<std::string> legality(const DigitProgram &program,
                                    const Plan &plan);

// One fixed binding per canon (canonOf), standing for every binding of it:
// - each set of twins (groups of one prime and axes) is dealt the swap classes
//   its groups hold under `binding`, sorted, in group order;
// - groups, visited in order of their axes, take the lowest-numbered free mesh
//   digit of their dealt class.
// Bindings of one canon cost the same up to the cost model's tie-breaking on
// mesh digit numbers, so they are priced through this one. `binding` must give
// each group a distinct mesh digit of its prime.
Binding canonicalBinding(const DigitProgram &program, const Plan &plan,
                         llvm::ArrayRef<unsigned> binding);

// Plan moves: the single-digit edits every destroy and repair is built from.
// A group index equal to `plan.groups.size()` stands for a new group.

// An unsharded digit of an axis. Digits of one axis and prime are
// interchangeable, so the pair names any of them.
struct Digit {
  unsigned axis;
  uint64_t prime;
};

// A sharded digit: the digit of `axis` in `plan.groups[group]`.
struct ShardedDigit {
  unsigned axis;
  unsigned group;

  // shardedDigits' order: groups in order, axes rising within one.
  bool operator<(const ShardedDigit &other) const {
    return std::tie(group, axis) < std::tie(other.group, other.axis);
  }
};

// The groups a digit of `digit.axis` and `digit.prime` may join in the legal
// `plan`, in group order, then a new group while the plan has fewer groups of
// that prime than mesh digits of it. Empty when every such digit of the axis
// is sharded. A group holding the axis itself is excluded, since an axis
// conflicts with itself.
llvm::SmallVector<unsigned> legalGroups(const DigitProgram &program,
                                        const Plan &plan, Digit digit);

// The unsharded digits of the legal `plan` with at least one legal group, each
// with those groups: axes in `program.axes` order, primes rising within one.
llvm::SmallVector<std::pair<Digit, llvm::SmallVector<unsigned>>>
addable(const DigitProgram &program, const Plan &plan);

// The sharded digits of `plan`: groups in order, axes rising within one.
llvm::SmallVector<ShardedDigit> shardedDigits(const Plan &plan);

// `plan` with `digit` added to `group`, which must be one of
// legalGroups(program, plan, digit).
Plan add(const DigitProgram &program, const Plan &plan, Digit digit,
         unsigned group);

// `plan` without `digits`, which index `plan`'s groups as given; the groups
// left empty are deleted and the others keep their order.
Plan drop(const Plan &plan, llvm::ArrayRef<ShardedDigit> digits);

// A binding for the legal `plan` that is a function of its id: groups, visited
// in planId order, each take the lowest-numbered free mesh digit of their
// prime, and the result is put in canonical form. A plan met again in another
// group order thus gets the same binding and so the same price. A new plan's
// walk starts from it under binding-start=first-fit, and where its assignment
// is skipped or falls back.
Binding firstFitBinding(const DigitProgram &program, const Plan &plan);

// The detached factors bound plans are written with, built once per search
// and alive for as long as the decisions that read them:
//  - per mesh digit, its subfactor of its physical axis;
//  - per logical axis and extent, a device-local factor on an axis of its own,
//    built on first use. Two logical axes never share a device-local axis,
//    since the readers of a binding compare axes by identity.
class LeafFactors {
public:
  // `program` is DigitProgram::build's of `moduleOp`. Adds a
  // GetPhysicalMeshAxes to `moduleOp` when CSE has removed it
  // (findAllPhysicalAxes).
  LeafFactors(ModuleOp moduleOp, const DigitProgram &program);

  TypedValue<axis::AxisFactorType> meshDigitFactor(unsigned meshDigit) const;
  // The mesh digit `factor` is the factor of, if any.
  std::optional<unsigned> meshDigitOf(Value factor) const;
  TypedValue<axis::AxisFactorType> deviceLocalFactor(unsigned axis,
                                                     uint64_t extent);

private:
  OpBuilder builder;
  Location loc;
  // Declared before the factors that view them, so that the factors are
  // destroyed first.
  std::vector<SharedOpRef<Operation *>> deviceLocalAxes;
  llvm::SmallVector<SharedOpRef<axis::AxisFactorOp>> meshDigitFactors;
  std::map<std::pair<unsigned, uint64_t>, SharedOpRef<axis::AxisFactorOp>>
      deviceLocalFactors;
};

// The factors a bound plan decides for each logical axis, axes in
// `program.axes` order. Each axis reads major-first as the factors of the mesh
// digits its groups are bound to, in rising mesh-digit order, then one
// device-local factor of the remaining extent if that is above 1 or no mesh
// digit was bound. An axis with no bound mesh digit thus always reads as one
// device-local factor, even of extent 1. `plan` must be legal and `binding`
// give each group a distinct mesh digit of its prime.
AxisDecisions leafBindingsOf(const DigitProgram &program, const Plan &plan,
                             llvm::ArrayRef<unsigned> binding,
                             LeafFactors &factors);

// `decisions` as the map leafResolver reads.
LeafBindings leafBindingsView(const AxisDecisions &decisions);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSPLAN_H
