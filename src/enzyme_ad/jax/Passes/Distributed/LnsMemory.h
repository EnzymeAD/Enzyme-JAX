#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSMEMORY_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSMEMORY_H

#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsEvents.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMoves.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// The plan search's memory account: the bytes one device holds while it runs
// the program under a plan, and how far they exceed its capacity.
//
// Model
// - Point: a moment of the program at which memory is totalled. The points are
//   ProgramOrder's kernel steps, then `end`. Edge steps are not points.
// - Held tensors: main's arguments are held at every point. A kernel step's
//   results are held from their step to their last use, which, like a copy's
//   (below), depends on the plan. A use is:
//   - a kernel or `end` reading it, at that point;
//   - an edge reading it that moves data, which uses it until that edge runs,
//     through the first point after that edge;
//   - an edge reading it that moves none, which aliases it, so uses it until
//     that edge's copy's last use.
//   A value main returns is read by `end`. A stablehlo.optimization_barrier's
//   result is no new tensor: it is the value the barrier passes through, held
//   until the last use of either.
// - Returned values: XLA gives each value main returns a buffer for the whole
//   program, so the tensor main returns, and the copy of an edge it passes
//   through on its way to `end`, are held from the first point. A value
//   returned in a donated argument's buffer (kAliasingOutputAttrName) instead
//   takes that buffer, which the argument holds throughout:
//   - the kernel result, or edge output, it is made in is the argument's
//     tensor and holds no bytes of its own, when it is laid out as the
//     argument (ConvertMainToDistributedFunction reshards a donated result to
//     its argument's layout), every other step of main reading the argument
//     can run before it, and it is not a collective reading the argument;
//   - laid out otherwise, as a frozen contract may make it, it is held as a
//     value returned without donation, since XLA aliases only equal tiles;
//   - otherwise XLA copies it into the argument's buffer at the end, and it is
//     held from its own point as any tensor.
// - In-place updates: a kernel result that a stablehlo.dynamic_update_slice
//   writes over one of the kernel's operands is no new tensor either, like a
//   barrier's, when the update can run in place: updatesInPlace's condition
//   (ComputeCost.h) carried across steps, so every other step reading the
//   operand's buffer can run before the kernel, and a main argument, donated
//   or not, is copied by its first update. This follows OptimisticEstimate's
//   in-place rule, which takes a kernel's operand as donated. The per-op price
//   of an ordinary kernel judges the same within one block
//   (overwritableArguments, KernelCostQuery.h), so it charges a copy where the
//   operand's buffer comes from another call instance; a derivation unit's
//   price, and a kernel's on a chunk mesh, charge it a copy.
// - Fused views (FusionViews.h): a kernel result that is a fused view of one
//   of the kernel's operands is no new tensor either: it passes that operand's
//   buffer on, as a barrier's result does. One that is a fused view of a value
//   the body makes holds that value, by its body op's sharding, in its place.
//   Where a later kernel or `end` reads such a result and can't fuse it, it is
//   materialized: a tensor of its own, held from its kernel's point as any
//   other result.
// - Kernel buffers: the values a kernel's body makes and reads itself
//   (RegionBuffers.h) are held op by op within the body, so its point also
//   holds the most they hold at any one op. Each is tiled by its body op's
//   distributed.output_shardings, or whole where the op declares none.
// - Held copies: an edge that moves data between devices outputs a copy of its
//   own. It is held from the first point after the edge through the last point
//   using it, even if no point between reads it. A use is:
//   - a kernel or `end` reading it, at that point;
//   - an edge reading it that moves data, which uses it until that edge runs:
//     the copy is held through the first point after that edge, as the
//     transfer may still be in the network;
//   - an edge reading it that moves none, which aliases it, so uses it until
//     that edge's own last use.
//   An edge that moves no data holds no copy, even when its part is not an
//   identity: regrouping device-local digits costs no memory.
// - Tiles: a tensor's per-device size is its global bytes over the product,
//   across the logical axes sharding it, of each prime to the power of the
//   axis's sharded digits of that prime. Every slot reads each logical axis
//   whole, so this holds under every binding of the plan.
// - Frozen physical factors: factors the IR already fixes (a frozen boundary's
//   layout) divide a tensor's bytes before the plan shards it, and take part in
//   judging whether an edge moves data.
//
// Assumptions
// - Tiles are a function of the plan alone: a binding renames groups one to
//   one.
// - Whether an edge moves data is too, except where the binding orders mesh
//   digits the plan doesn't. The account then holds a copy under every binding,
//   an upper bound that some bindings beat:
//   - an edge between a frozen physical factor and a group moves nothing when
//     the binding puts the group on that factor's mesh digit;
//   - a dimension holding one axis in groups {g0,g1} against `[B{g0}, C{g1}]`,
//     B fully sharded, is an identity only when g0's mesh digit is below g1's.
//   memory-check accepts these over-counts and reports any other difference.
// - Kernel buffers leave out values made inside a body op's own regions (a
//   loop's body), an under-count where such a region makes large values.
// - Steps in a callee reading a donated argument are not seen when judging
//   whether its result can take its buffer, and a kernel reading the argument
//   is taken to write its result over it, as an elementwise update does.
// - A value returned through an edge that moves data is held from the first
//   point both as the edge's copy and as the tensor before it, the tensor
//   until the edge runs, though XLA reserves only the copy.
// - A kernel result that is a one-input fused view of an elementwise op of
//   several inputs is a tensor of its own, even where that op holds a buffer
//   the result could pass on: an over-count of the view's bytes.
// - An edge is taken to alias a fused view it reads, as above, so a view only
//   edges and kernels that fuse it read is not materialized, though an edge
//   that moves data needs it whole: an under-count of the view's bytes while
//   the transfer starts, which no point sees, unlike the exported-program
//   scorer, whose collectives materialize it.
// - The IR is read once, when the account is built.
namespace mlir::enzyme::distributed::lns {

class MemoryAccount {
public:
  struct Tensor {
    // Global bytes over the extents of the frozen physical factors: its bytes
    // before the plan shards it.
    double bytes;
    // The logical axes sharding it, sorted.
    llvm::SmallVector<unsigned> axes;
    // The first point holding it, and the last point of a kernel or `end`
    // reading it directly or through kernel results passing it on: at least
    // `first`, and `end` for main's arguments. Edges reading it may hold it
    // longer (heldTensorLasts).
    unsigned first;
    unsigned last;
    // The indices in the account's copies of the edges reading it, directly
    // or through kernel results passing it on, rising.
    llvm::SmallVector<unsigned> edgeReaders;
  };

  // One factor of an edge side's dimension, major-first, of extent above 1
  // unless logical.
  struct Factor {
    enum class Kind { Logical, DeviceLocal, Physical };
    Kind kind;
    // Logical: the axis's index. Physical: the physical axis.
    unsigned index = 0;
    // Physical: the factor's stride within its physical axis.
    int64_t stride = 1;
    // Physical and device-local: the factor's extent.
    int64_t extent = 1;

    unsigned physicalAxis() const { return index; }
  };

  struct Copy {
    // The edge's step, and its index in PreparedProgram::edges.
    unsigned step;
    unsigned edge;
    // The output's bytes before the plan shards it, as Tensor::bytes.
    double bytes;
    // The logical axes sharding the output, sorted.
    llvm::SmallVector<unsigned> axes;
    // Per dimension of the input and output, its factors.
    llvm::SmallVector<llvm::SmallVector<Factor>> input;
    llvm::SmallVector<llvm::SmallVector<Factor>> output;
    // The logical axes of its reduction groups.
    llvm::SmallVector<unsigned> reduced;
    // The first point after the edge's step.
    unsigned first;
    // The last point of a kernel or `end` step reading the output directly
    // or through kernel results passing it on; -1 for none.
    int lastReader;
    // The indices in the account's copies of the edges reading the output,
    // directly or through kernel results passing it on, rising.
    llvm::SmallVector<unsigned> edgeReaders;
    // Whether main returns the output: in a buffer XLA reserves for the whole
    // program, held from the first point, or in a donated argument's buffer,
    // which holds no bytes of its own (the Model's Returned values).
    enum class Returned { No, Reserved, Donated };
    Returned returned = Returned::No;
  };

  // Where a kernel step's operand is held: a tensor or a copy, by index.
  struct Source {
    enum class Kind { Tensor, Copy };
    Kind kind;
    unsigned index;
    // Whether the value is a fused view of what the source holds, which so
    // differs from it in bytes.
    bool viewed = false;
  };

  // The buffers of one kernel step's body (the Model above), reduced to what a
  // plan can change: their bytes per class of buffers sharded alike, at each
  // op where no other op holds at least as much in every class.
  struct KernelBuffers {
    unsigned point;
    // Per class, the logical axes sharding its buffers, sorted.
    llvm::SmallVector<llvm::SmallVector<unsigned>> classes;
    // Per kept op, per class, the bytes its live buffers hold before the plan
    // shards them, as Tensor::bytes.
    llvm::SmallVector<llvm::SmallVector<double>> fullest;
  };

  // A kernel step's operands and results as the account holds them.
  struct KernelReads {
    unsigned step;
    // Per operand of the kernel; none for a program input that is not one of
    // main's arguments seen from main (a constant, or an argument read in a
    // callee).
    llvm::SmallVector<std::optional<Source>> operands;
    // Per result, where it is held: a tensor of its own, or, for a result
    // passing an operand's buffer on (a stablehlo.optimization_barrier's, an
    // in-place update's, or a fused view's), the tensor or copy holding that
    // buffer, as XLA gives the result that buffer.
    llvm::SmallVector<Source> results;
    // Per result, whether it is such a result passing a buffer on, which holds
    // no bytes of its own.
    llvm::SmallVector<bool> passedThrough;
  };

  // `order` and `axes` (stepAxes(order, program)) are built from `module`.
  // Fails, with an error emitted, where an edge's neighbours declare no
  // partitioning (getCollectiveBindings) or a factor can't be classified
  // (readFactor).
  static FailureOr<MemoryAccount> build(ModuleOp module,
                                        const ProgramOrder &order,
                                        const DigitProgram &program,
                                        llvm::ArrayRef<StepAxes> axes);

  // Per point, the bytes one device holds under the legal `plan`, its kernel
  // buffers included unless `withBuffers` is false.
  llvm::SmallVector<double> held(const Plan &plan,
                                 bool withBuffers = true) const;

  // The most bytes `kernel`'s buffers hold at one op under `plan`.
  double buffersHeld(const Plan &plan, const KernelBuffers &kernel) const;

  // The pairs of distinct logical axes some edge reads in one dimension, one
  // on its input and the other on its output, each pair once as (lower,
  // higher). Sharding one side alone makes the edge move data, so its copy can
  // outweigh what the digit saves; one digit of each in one group may not.
  llvm::ArrayRef<std::pair<unsigned, unsigned>> getRelatedPairs() const {
    return relatedPairs;
  }

  // The per-device bytes, under `plan`, of a tensor or copy of `bytes` global
  // bytes sharded by `axes`.
  double tile(const Plan &plan, double bytes,
              llvm::ArrayRef<unsigned> axes) const;

  // Whether `copy`'s edge moves data between devices under `plan`, so its
  // output is a copy of its own:
  //  - it reduces over a sharded logical axis; or
  //  - some dimension's input and output hold different mesh digits, or hold
  //    them at different strides. Each sharded axis holds the mesh digits of
  //    its groups, so a dimension holds its axes' group sets and its fixed
  //    physical factors in order, each placed by the product of the extents
  //    major to and including it. A group set and a fixed physical factor never
  //    compare equal, though a binding may put the group on that factor's mesh
  //    digit: there the account holds a copy the bound parts may not.
  //  An edge that only regroups device-local digits moves no data between
  //  devices and holds no copy, though its part is not an identity.
  bool copyHeld(const Plan &plan, const Copy &copy) const;

  // Per copy, the first and last points it is held at under `plan`; none for
  // an edge that moves no data, or when no use falls at or after its first
  // point.
  llvm::SmallVector<std::optional<std::pair<unsigned, unsigned>>>
  heldCopies(const Plan &plan) const;

  // Per tensor, the last point it is held at under `plan`: its last use
  // (Model), at least Tensor::last.
  llvm::SmallVector<unsigned> heldTensorLasts(const Plan &plan) const;

  // The step of each point, `end` last.
  llvm::ArrayRef<unsigned> getPointSteps() const { return pointSteps; }
  llvm::ArrayRef<Tensor> getTensors() const { return tensors; }
  llvm::ArrayRef<Copy> getCopies() const { return copies; }
  llvm::ArrayRef<KernelReads> getKernelReads() const { return kernelReads; }
  // The kernels whose bodies hold buffers, in step order.
  llvm::ArrayRef<KernelBuffers> getKernelBuffers() const {
    return kernelBuffers;
  }
  unsigned getAxisCount() const { return axisPrimes.size(); }

private:
  // Per logical axis, its prime factors, from the digit program.
  llvm::SmallVector<llvm::SmallVector<uint64_t>> axisPrimes;
  std::vector<std::pair<unsigned, unsigned>> relatedPairs;
  llvm::SmallVector<unsigned> pointSteps;
  std::vector<Tensor> tensors;
  std::vector<Copy> copies;
  std::vector<KernelReads> kernelReads;
  std::vector<KernelBuffers> kernelBuffers;
};

// Bytes past `capacity` at the fullest point: max(0, max held - capacity),
// rounded up.
uint64_t memoryOverflow(llvm::ArrayRef<double> held, uint64_t capacity);
// The summed excess over points: sum of max(0, held - capacity), rounded up.
uint64_t memoryViolation(llvm::ArrayRef<double> held, uint64_t capacity);

// The target relief aims at under `capacity`: (1 - `margin`) of it, rounded
// down, `margin` in [0, 1).
uint64_t reliefTarget(uint64_t capacity, double margin);

// One step of relief: the axes of `axes` each take a digit of `prime` in
// group `group` of the plan before the step (its group count for a new
// group), and the members of that group in conflict with any of them are
// evicted.
struct MemoryPlacement {
  // One axis, or a related pair (getRelatedPairs), rising.
  llvm::SmallVector<unsigned, 2> axes;
  uint64_t prime;
  unsigned group;
  // The axes evicted from `group`, rising.
  llvm::SmallVector<unsigned> evicted;
};

// What relief did: the relieved draft, each step with the violation it
// relieved, and whether the draft reached the target.
struct Relief {
  struct Step {
    MemoryPlacement placement;
    uint64_t relief;
  };
  Draft draft;
  llvm::SmallVector<Step> steps;
  bool fits = false;
};

// The estimated gains of each of `tied`, placements on `draft` of equal relief
// and equally many evictions, in order: GainEstimator::gain of each placed
// digit, summed. Fails, with an error emitted, where the estimator does.
using TiedGains = function_ref<FailureOr<llvm::SmallVector<double>>(
    const Draft &draft, llvm::ArrayRef<MemoryPlacement> tied)>;

// Steepest descent of the legal `draft`'s violation against `target`
// (memoryViolation), placement by placement, until it is 0 or no placement
// lowers it.
// - Hot axes: a point is hot when it holds more than `target`, and an axis is
//   hot when it shards a tensor, a held copy or a kernel buffer live at a hot
//   point, or is read by such a copy's edge. Only placements seating a hot axis
//   are scored, so one that would relieve only through what it evicts is not
//   found.
// - Placements: one hot axis, or a related pair of axes not in conflict with
//   each other with a hot member, each with an unsharded digit of a prime, into
//   a group of that prime that holds neither, or a new group while a mesh digit
//   of the prime is free. The group's members in conflict with a placed axis
//   are evicted, so a group the plan has filled can still be used.
// - Choice: the largest relief (the violation before less after, each read
//   from the account) above 0. Within a 1e-6 share of it, the fewest evicted
//   digits, then the highest `gains` (called only on a tie that remains), then
//   the placements' (axes, prime, group) rising.
// - Bar: no placement seats an axis of `barred` (sorted), in any group. The
//   pressure repair bars the axes its destroy took digits from, since relief
//   would otherwise often seat them again and rebuild the parent.
// A placement never empties a group, so the draft's hints keep indexing its
// groups, and a new group goes beyond them. Fails only where `gains` does.
FailureOr<Relief> relieve(const MemoryAccount &account,
                          const DigitProgram &program, Draft draft,
                          uint64_t target, TiedGains gains,
                          llvm::ArrayRef<unsigned> barred);

// What the pressure repair did (pressureRepair): its barred relief, the plan
// the fill made of it, and the second relief if one ran.
struct PressureRepair {
  Relief barred;
  Plan filled;
  std::optional<Relief> again;

  const Plan &result() const { return again ? again->draft.plan : filled; }
};

// The repair that completes a relieved draft for time (the search's greedy
// repair). Fails, with an error emitted, where the repair does.
using FillRepair = function_ref<FailureOr<Plan>(const Draft &relieved)>;

// The plan search's pressure repair of the destroyed `placed`, its wanted
// digits already placed:
// 1. relief toward `aim` that may not seat the draft's taken axes;
// 2. `fill` of the relieved draft, for time;
// 3. relief with no bar, when the filled plan's violation against `aim` is
//    above 0.
// Relief is deterministic and reaches the same few plans from most drafts, so
// without the bar it would mostly seat the taken digits again and return the
// parent unchanged. Freed of the bar, the fill and the second relief may still
// seat them where nothing else lowers the violation. Fails where `gains` or
// `fill` does.
FailureOr<PressureRepair> pressureRepair(const MemoryAccount &account,
                                         const DigitProgram &program,
                                         Draft placed, uint64_t aim,
                                         TiedGains gains, FillRepair fill);

// memory-check: what differs between `account` under the legal `plan` and the
// plan's bound parts `parts`, one description per difference, empty when they
// agree:
//  - each kernel step's operand and result tiles against the local types of
//    its part's assignment, except those held as a fused view's input;
//  - each edge's copy against whether its part moves data between devices:
//    reduces over a mesh digit, or holds a mesh digit on one side only, in
//    another dimension, or at another stride. A copy the account holds where
//    the binding decides whether the edge moves data (the Assumptions above)
//    is accepted when its part moves none.
// `order` is the one the account was built from.
llvm::SmallVector<std::string>
describeMemoryMismatch(const MemoryAccount &account, const ProgramOrder &order,
                       const Plan &plan, const LeafParts &parts);

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_LNSMEMORY_H
