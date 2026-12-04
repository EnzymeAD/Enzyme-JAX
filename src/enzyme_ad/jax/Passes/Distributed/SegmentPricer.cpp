#include "src/enzyme_ad/jax/Passes/Distributed/SegmentPricer.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationCache.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/NormalizedCollective.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ChunkClasses.h"

#include "mlir/Support/DebugStringHelper.h"
#include <cmath>
#include <limits>

namespace mlir::enzyme::distributed::lns {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

using Read = CostCache::UnitEntry::Read;

// Per item of a plan of `skeleton`, in PricedPlan's order, what it reads:
// - an input end, the unit's operand at its position;
// - a term, per input in input order, the item producing that input's tensor
//   node: a term's output, or the input end of a boundary input;
// - an output end, the item producing its boundary tensor.
// They depend on the derivation alone, not on the layouts.
std::vector<std::vector<Read>> itemReads(const Skeleton &skeleton) {
  const GeneralPlan &plan = skeleton.plan;
  const SegmentGraph &graph = skeleton.graph;
  unsigned numInputEnds = graph.numInputEnds();
  auto boundaryNode = [&](const SegmentGraph::End &end) {
    return DerivationTensorOp(plan.tensors[end.tensor]).getOperation();
  };
  std::vector<std::vector<Read>> reads;
  // Per tensor node, the item that produces it.
  DenseMap<Operation *, unsigned> producerItem;
  for (const SegmentGraph::End &end : graph.ends) {
    if (end.isOutput)
      continue;
    producerItem[boundaryNode(end)] = reads.size();
    reads.push_back({Read{Read::Kind::Operand, unsigned(end.position)}});
  }
  for (auto [index, term] : llvm::enumerate(plan.terms))
    for (Value output : term->getResults())
      for (Operation *user : output.getUsers())
        if (isa<DerivationTensorOp>(user))
          producerItem[user] = numInputEnds + index;
  auto producerOf = [&](Operation *tensor) {
    auto found = producerItem.find(tensor);
    assert(found != producerItem.end() &&
           "a tensor node is a term's output or a boundary input");
    return Read{Read::Kind::Term, found->second};
  };
  for (GrammarTermOp term : plan.terms) {
    std::vector<Read> &termReads = reads.emplace_back();
    for (Value input : term.getInputs())
      termReads.push_back(producerOf(input.getDefiningOp()));
  }
  for (const SegmentGraph::End &end : graph.ends)
    if (end.isOutput)
      reads.push_back({producerOf(boundaryNode(end))});
  return reads;
}

int64_t localBytes(const TensorAssignment &tensor, Type elementType) {
  return getLocalType(tensor, elementType).getNumElements() *
         elementBytesOf(elementType);
}

// Whether a mesh digit holding `fromPlace` on `from` and `toPlace` on `to`
// holds one digit of the tensor on both: the same dimension at the same
// stride, its extent being the mesh digit's. Equal places aren't enough when
// the two sides factor a dimension differently, as a relayout's may.
bool holdsSameDigit(const TensorAssignment &from, DigitPlace fromPlace,
                    const TensorAssignment &to, DigitPlace toPlace) {
  return fromPlace.dimension == toPlace.dimension &&
         getDigitWeight(from, fromPlace) == getDigitWeight(to, toPlace);
}

// `tensor` with nothing held on any mesh digit.
TensorAssignment allLocal(TensorAssignment tensor) {
  llvm::fill(tensor.layout, std::nullopt);
  tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  return tensor;
}

// A term's layout is packed as one byte per tensor position (inputs, then
// outputs) and mesh digit: the index of the digit the tensor holds on that
// mesh digit, or kUnheldPlace. Digits are indexed dimension by dimension, each
// major to minor. A term's digits don't depend on its holdings, so the packed
// layout and the term's assignment holding nothing recover the whole
// assignment (assignmentAt).
constexpr uint8_t kUnheldPlace = 0xff;

// The index of `place` among `tensor`'s digits, as a packed layout counts.
uint8_t packedPlace(const TensorAssignment &tensor, DigitPlace place) {
  int64_t index = place.digit;
  for (int64_t dimension = 0; dimension < place.dimension; ++dimension)
    index += tensor.dims[dimension].size();
  assert(index < kUnheldPlace && "a tensor has fewer digits than a byte holds");
  return index;
}

// The place of `tensor`'s digit at packed index `index`.
DigitPlace unpackedPlace(const TensorAssignment &tensor, uint8_t index) {
  for (auto [dimension, digits] : llvm::enumerate(tensor.dims)) {
    if (index < digits.size())
      return DigitPlace{int64_t(dimension), int64_t(index)};
    index -= digits.size();
  }
  llvm_unreachable("a packed place names one of the tensor's digits");
}

// Appends `assignment`'s packed layout to `packed`.
void packLayout(const TermAssignment &assignment,
                SmallVectorImpl<uint8_t> &packed) {
  for (const auto *side : {&assignment.inputs, &assignment.outputs})
    for (const TensorAssignment &tensor : *side)
      for (std::optional<DigitPlace> place : tensor.layout)
        packed.push_back(place ? packedPlace(tensor, *place) : kUnheldPlace);
}

// The size of the packed layout of a term whose assignment holding nothing is
// `unheld`.
size_t packedLayoutSize(const TermAssignment &unheld) {
  return (unheld.inputs.size() + unheld.outputs.size()) *
         unheld.mesh.digits.size();
}

// The assignment with packed layout `packed` of a term whose assignment
// holding nothing is `unheld`, each tensor in its natural local order, as
// layOutTensor gives it.
TermAssignment assignmentAt(const TermAssignment &unheld,
                            ArrayRef<uint8_t> packed) {
  assert(packed.size() == packedLayoutSize(unheld) &&
         "a packed layout has a byte per tensor position and mesh digit");
  TermAssignment assignment = unheld;
  for (auto *side : {&assignment.inputs, &assignment.outputs})
    for (TensorAssignment &tensor : *side) {
      for (std::optional<DigitPlace> &place : tensor.layout) {
        uint8_t index = packed.front();
        packed = packed.drop_front();
        if (index != kUnheldPlace)
          place = unpackedPlace(tensor, index);
      }
      tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
    }
  return assignment;
}

// A lower-leaning price of communicating `bytes` over each of `meshDigits` of
// `mesh`: nothing when there are none, else one launch (minimumMovePrice,
// since the collective model may move all of them in one step, as a permute
// across several axes does) plus per digit its axis's round latency and the
// transfer floored to whole nanoseconds (isolatedDuration rounds each step's
// transfer to the nearest one).
double communicationEstimate(const MeshCostParams &params, const TermMesh &mesh,
                             ArrayRef<size_t> meshDigits, double bytes) {
  if (meshDigits.empty())
    return 0;
  double estimate = minimumMovePrice(params);
  for (size_t meshDigit : meshDigits) {
    size_t axis = mesh.digits[meshDigit].axis;
    estimate +=
        params.roundLatency[axis] + std::floor(bytes / params.bandwidth[axis]);
  }
  return estimate;
}

std::string describeSides(const TermAssignment &assignment) {
  auto describe = [](ArrayRef<TensorAssignment> tensors) {
    return llvm::join(llvm::map_range(tensors, describeTensorPlacement), ", ");
  };
  return describe(assignment.inputs) + " -> " + describe(assignment.outputs);
}

// The holdings of tensor nodes at `layouts`, by GeneralPlan::tensors index,
// each computed once (holdingOf). Only tensors of segments `layouts` sets are
// asked for.
struct Holdings {
  const DerivationUnit &unit;
  const Skeleton &skeleton;
  ArrayRef<JointLayout> layouts;
  DenseMap<unsigned, Holding> held;

  Holdings(const DerivationUnit &unit, const Skeleton &skeleton,
           ArrayRef<JointLayout> layouts)
      : unit(unit), skeleton(skeleton), layouts(layouts) {}

  const Holding &of(unsigned tensor) {
    auto [found, inserted] = held.try_emplace(tensor);
    if (inserted)
      found->second = holdingOf(unit, skeleton, tensor, layouts);
    return found->second;
  }
};

// Layouts that set only `segment`, to `joint`; holdingOf reads no other
// segment's layout for a tensor of `segment`.
SmallVector<JointLayout> layoutsWith(const Skeleton &skeleton, unsigned segment,
                                     const JointLayout &joint) {
  SmallVector<JointLayout> layouts(skeleton.graph.segments.size());
  layouts[segment] = joint;
  return layouts;
}

} // namespace

// What a skeleton's atoms need that doesn't depend on a plan.
struct SegmentPricer::SkeletonState {
  struct TermInfo {
    GrammarTermOp term;
    // Null for a relayout.
    const GrammarKindEntry *entry = nullptr;
    KeyId key = 0;
    // The element type of its first input.
    Type elementType;
    // Its assignment holding nothing, against which its facts keep only a
    // packed layout (assignmentAt); empty for a relayout.
    TermAssignment unheld;
    // The price of its assignment holding nothing, once asked (closedForm).
    // The tensors' digits don't depend on the holdings, so one serves every
    // plan.
    std::optional<double> allLocalPrice;
    // The term as its kernel is built (getUnitTerms); none for a relayout
    // and for a term of a skeleton whose plans the manifest can't lower.
    std::optional<UnitTerm> unitTerm;
    // Its cut and its kernel's pieces at each assignment asked (cutOf,
    // piecesOf), by the assignment printed.
    std::map<std::string, std::shared_ptr<const CostCache::UnitEntry::Cut>>
        cuts, pieces;
  };
  SmallVector<TermInfo, 0> terms;
  // Whether the skeleton's plans are chains the manifest lowers
  // (getUnitTerms, isChainSkeleton), whose terms record what they can be
  // chunked along; chunking reads only chains.
  bool chain = false;
  DenseMap<Operation *, unsigned> tensorIndex;
  // Per segment, per joint layout asked about.
  SmallVector<std::map<JointLayout, SegmentFacts>> facts;

  // The slice of `packed` (a segment's facts' layouts) for each of `terms`,
  // the segment's terms in order.
  SmallVector<ArrayRef<uint8_t>> termLayouts(ArrayRef<unsigned> terms,
                                             ArrayRef<uint8_t> packed) const {
    SmallVector<ArrayRef<uint8_t>> layouts;
    for (unsigned term : terms) {
      size_t size = packedLayoutSize(this->terms[term].unheld);
      layouts.push_back(packed.take_front(size));
      packed = packed.drop_front(size);
    }
    assert(packed.empty() && "a segment's facts pack its terms alone");
    return layouts;
  }
};

struct SegmentPricer::SegmentFacts {
  // Why the layout is illegal whatever the budget, if it is.
  std::optional<std::string> refusal;
  // Over the segment's tensor nodes, and per tensor node (Segment::tensors
  // order).
  int64_t peakBytes = 0;
  size_t peakReplication = 0;
  SmallVector<std::pair<int64_t, size_t>, 0> tensorBytesAndReplication;
  // Per term of the segment (Segment::terms order), its packed layout
  // (packLayout), back to back; empty under a refusal. Only the layout is
  // kept per entry because the memo grows with every joint layout the search
  // asks about; the digits and mesh are in the term's `unheld`.
  SmallVector<uint8_t, 0> layouts;
};

// A non-relayout term at its assignment, or a relayout from the assignment's
// input to its output.
struct SegmentPricer::Atom {
  // The term; null for an end.
  SkeletonState::TermInfo *info = nullptr;
  bool isRelayout = false;
  TermAssignment assignment;
  Type elementType;
  // Where pricing errors go.
  Operation *op = nullptr;
  // For a term priced through its kernel, the term as the kernel is built;
  // null for a relayout and for a term priced alone.
  const UnitTerm *unitTerm = nullptr;
  // The end; null for a term or a handoff.
  const SegmentGraph::End *end = nullptr;
};

SegmentPricer::SegmentPricer(KernelCostQuery &query, AtomLedger &ledger)
    : query(query), ledger(ledger) {}

SegmentPricer::~SegmentPricer() = default;

SegmentPricer::SkeletonState &SegmentPricer::stateOf(const DerivationUnit &unit,
                                                     const Skeleton &skeleton) {
  std::unique_ptr<SkeletonState> &state = skeletons[&skeleton];
  if (state) {
    assert(state->terms.size() == skeleton.plan.terms.size() &&
           state->tensorIndex.size() == skeleton.plan.tensors.size() &&
           state->facts.size() == skeleton.graph.segments.size() &&
           llvm::all_of(llvm::zip_equal(state->terms, skeleton.plan.terms),
                        [](auto pair) {
                          return std::get<0>(pair).term == std::get<1>(pair);
                        }) &&
           "a skeleton keeps its address and contents while the pricer lives");
    return *state;
  }
  state = std::make_unique<SkeletonState>();
  const GeneralPlan &plan = skeleton.plan;
  for (auto [index, tensor] : llvm::enumerate(plan.tensors))
    state->tensorIndex[tensor] = index;
  MLIRContext *context = plan.mesh.symbol.getContext();
  const GrammarRegistry &registry = getGrammarRegistry(context);
  DerivationCache::Access derivation = getDerivationCache(context).use();
  Holding holdsNothing(plan.digits.extents.size());
  for (GrammarTermOp term : plan.terms) {
    SkeletonState::TermInfo &info = state->terms.emplace_back();
    info.term = term;
    info.elementType = getElementTypes(term).first.front();
    if (isRelayout(term))
      continue;
    info.entry = registry.lookup(term.getKind());
    assert(info.entry && "a derivation's terms are of registered kinds");
    FailureOr<KeyId> key = derivation.expander.intern(term);
    assert(succeeded(key) && "a materialized derivation's terms intern");
    info.key = *key;
    info.unheld = assignGeneralTerm(
        plan, term,
        [&](DerivationTensorOp) -> const Holding & { return holdsNothing; });
  }
  if (auto unitTerms = getUnitTerms(unit, skeleton)) {
    state->chain = isChainSkeleton(unit, skeleton);
    for (auto [info, unitTerm] : llvm::zip_equal(state->terms, *unitTerms))
      info.unitTerm = std::move(unitTerm);
  }
  state->facts.resize(skeleton.graph.segments.size());
  return *state;
}

const SegmentPricer::SegmentFacts &
SegmentPricer::factsOf(const DerivationUnit &unit, const Skeleton &skeleton,
                       unsigned segment, const JointLayout &joint) {
  SkeletonState &state = stateOf(unit, skeleton);
  auto [found, inserted] = state.facts[segment].try_emplace(joint);
  SegmentFacts &facts = found->second;
  if (!inserted)
    return facts;
  const GeneralPlan &plan = skeleton.plan;
  const SegmentGraph::Segment &segmentInfo = skeleton.graph.segments[segment];
#ifndef NDEBUG
  assert(joint.size() == unit.maskDigits.size() &&
         "a joint layout has an entry per mask digit");
  for (auto [meshDigit, star] : llvm::zip_equal(unit.maskDigits, joint)) {
    if (!star)
      continue;
    assert(*star < segmentInfo.stars.size() && "a label names a star");
    for (std::optional<PlanDigit> digit : segmentInfo.stars[*star]) {
      if (!digit)
        continue;
      assert(int64_t(plan.digits.extents[*digit]) ==
                 unit.contract.mesh.digits[meshDigit].extent &&
             "a star's extent is its mask digit's");
      assert(!llvm::is_contained(skeleton.frozenDigits, digit) &&
             "a label names no star of a frozen digit");
    }
  }
#endif

  SmallVector<Star> named;
  for (std::optional<Star> star : joint) {
    if (!star)
      continue;
    if (llvm::is_contained(named, *star)) {
      facts.refusal = "segment " + std::to_string(segment) + " holds star " +
                      std::to_string(*star) + " twice";
      return facts;
    }
    named.push_back(*star);
  }

  SmallVector<JointLayout> layouts = layoutsWith(skeleton, segment, joint);
  Holdings holdings(unit, skeleton, layouts);
  for (unsigned tensor : segmentInfo.tensors) {
    const Holding &holding = holdings.of(tensor);
    DerivationTensorOp node = plan.tensors[tensor];
    int64_t elements = 1;
    for (PlanDigit digit : plan.digits.naturalOrder(node))
      if (!holding[digit])
        elements *= plan.digits.extents[digit];
    Type elementType =
        cast<DerivationTensorType>(node.getType()).getElementType();
    int64_t bytes = elements * elementBytesOf(elementType);
    facts.peakBytes = std::max(facts.peakBytes, bytes);
    size_t held = llvm::count_if(unit.maskDigits, [&](size_t meshDigit) {
      return llvm::is_contained(holding, meshDigit);
    });
    size_t replication = unit.maskDigits.size() - held;
    facts.peakReplication = std::max(facts.peakReplication, replication);
    facts.tensorBytesAndReplication.push_back({bytes, replication});
  }

  for (unsigned term : segmentInfo.terms) {
    const SkeletonState::TermInfo &info = state.terms[term];
    TermAssignment assignment = assignGeneralTerm(
        plan, info.term, [&](DerivationTensorOp tensor) -> const Holding & {
          return holdings.of(state.tensorIndex.lookup(tensor));
        });
    if (info.entry->admits && !info.entry->admits(info.term, assignment)) {
      facts.refusal = "segment " + std::to_string(segment) + ": term " +
                      std::to_string(term) + " (" +
                      GrammarTermOp(info.term).getKind().str() +
                      ") doesn't admit " + describeSides(assignment);
      facts.layouts.clear();
      return facts;
    }
    size_t start = facts.layouts.size();
    packLayout(assignment, facts.layouts);
#ifndef NDEBUG
    TermAssignment unpacked = assignmentAt(
        info.unheld, ArrayRef<uint8_t>(facts.layouts).drop_front(start));
    auto sameTensors = [](ArrayRef<TensorAssignment> lhs,
                          ArrayRef<TensorAssignment> rhs) {
      return llvm::equal(lhs, rhs, [](const auto &left, const auto &right) {
        return left.dims == right.dims && left.layout == right.layout &&
               left.localOrder == right.localOrder;
      });
    };
    assert(sameTensors(unpacked.inputs, assignment.inputs) &&
           sameTensors(unpacked.outputs, assignment.outputs) &&
           "a term's digits don't depend on its holdings, so its packed "
           "layout gives back its assignment");
#endif
    (void)start;
  }
  return facts;
}

bool SegmentPricer::legal(const DerivationUnit &unit, const Skeleton &skeleton,
                          unsigned segment, const JointLayout &joint,
                          const PathBudget &budget) {
  return !factsOf(unit, skeleton, segment, joint).refusal &&
         excess(unit, skeleton, segment, joint, budget) == 0;
}

double SegmentPricer::excess(const DerivationUnit &unit,
                             const Skeleton &skeleton, unsigned segment,
                             const JointLayout &joint,
                             const PathBudget &budget) {
  assert((!budget.maxBytes || *budget.maxBytes > 0) &&
         "a byte budget holds something");
  const SegmentFacts &facts = factsOf(unit, skeleton, segment, joint);
  double over = 0;
  if (budget.maxBytes && facts.peakBytes > *budget.maxBytes)
    over += double(facts.peakBytes) / double(*budget.maxBytes) - 1;
  if (budget.maxReplicated && facts.peakReplication > *budget.maxReplicated)
    over += double(facts.peakReplication - *budget.maxReplicated);
  return over;
}

double SegmentPricer::summedExcess(const DerivationUnit &unit,
                                   const Skeleton &skeleton, unsigned segment,
                                   const JointLayout &joint,
                                   const PathBudget &budget) {
  const SegmentFacts &facts = factsOf(unit, skeleton, segment, joint);
  double over = 0;
  for (auto [bytes, replication] : facts.tensorBytesAndReplication) {
    if (budget.maxBytes && bytes > *budget.maxBytes)
      over += double(bytes) / double(*budget.maxBytes) - 1;
    if (budget.maxReplicated && replication > *budget.maxReplicated)
      over += double(replication - *budget.maxReplicated);
  }
  return over;
}

SegmentPricer::Atom
SegmentPricer::handoffAtom(const DerivationUnit &unit, const Skeleton &skeleton,
                           const SegmentGraph::Handoff &handoff,
                           ArrayRef<JointLayout> layouts) {
  SkeletonState &state = stateOf(unit, skeleton);
  SkeletonState::TermInfo &info = state.terms[handoff.term];
  Holdings holdings(unit, skeleton, layouts);
  Atom atom;
  atom.info = &info;
  atom.isRelayout = true;
  atom.assignment =
      assignGeneralTerm(skeleton.plan, info.term,
                        [&](DerivationTensorOp tensor) -> const Holding & {
                          return holdings.of(state.tensorIndex.lookup(tensor));
                        });
  atom.elementType = info.elementType;
  atom.op = info.term;
  return atom;
}

SegmentPricer::Atom SegmentPricer::termAtom(SkeletonState &state, unsigned term,
                                            ArrayRef<uint8_t> layout) {
  SkeletonState::TermInfo &info = state.terms[term];
  Atom atom;
  atom.info = &info;
  atom.assignment = assignmentAt(info.unheld, layout);
  atom.elementType = info.elementType;
  atom.op = info.term;
  if (info.unitTerm)
    atom.unitTerm = &*info.unitTerm;
  return atom;
}

SegmentPricer::Atom SegmentPricer::endAtom(const DerivationUnit &unit,
                                           const Skeleton &skeleton,
                                           const SegmentGraph::End &end,
                                           ArrayRef<JointLayout> layouts) {
  auto [contract, held] = endAssignments(unit, skeleton, end, layouts);
  Atom atom;
  atom.end = &end;
  atom.isRelayout = true;
  atom.assignment.mesh = skeleton.plan.mesh;
  // An input end relays from the contract into the plan, an output end back.
  if (end.isOutput)
    std::swap(contract, held);
  atom.assignment.inputs.push_back(std::move(contract));
  atom.assignment.outputs.push_back(std::move(held));
  atom.elementType =
      cast<DerivationTensorType>(
          DerivationTensorOp(skeleton.plan.tensors[end.tensor]).getType())
          .getElementType();
  atom.op = unit.op;
  return atom;
}

std::optional<std::string>
SegmentPricer::planAtoms(const DerivationUnit &unit, const Skeleton &skeleton,
                         ArrayRef<JointLayout> layouts,
                         SmallVectorImpl<Atom> &atoms) {
  const SegmentGraph &graph = skeleton.graph;
  assert(layouts.size() == graph.segments.size() &&
         "a plan has one layout per segment");
  SkeletonState &state = stateOf(unit, skeleton);
  // Per GeneralPlan::terms index, its packed layout in its segment's facts.
  DenseMap<unsigned, ArrayRef<uint8_t>> termLayouts;
  for (auto [segment, layout] : llvm::enumerate(layouts)) {
    const SegmentFacts &facts = factsOf(unit, skeleton, segment, layout);
    if (facts.refusal)
      return facts.refusal;
    ArrayRef<unsigned> terms = graph.segments[segment].terms;
    for (auto [term, termLayout] :
         llvm::zip_equal(terms, state.termLayouts(terms, facts.layouts)))
      termLayouts[term] = termLayout;
  }

  auto addEnds = [&](bool outputs) {
    for (const SegmentGraph::End &end : graph.ends)
      if (end.isOutput == outputs)
        atoms.push_back(endAtom(unit, skeleton, end, layouts));
  };
  addEnds(/*outputs=*/false);
  DenseMap<unsigned, const SegmentGraph::Handoff *> handoffOf;
  for (const SegmentGraph::Handoff &handoff : graph.handoffs)
    handoffOf[handoff.term] = &handoff;
  for (unsigned term = 0; term < skeleton.plan.terms.size(); ++term) {
    if (const SegmentGraph::Handoff *handoff = handoffOf.lookup(term)) {
      atoms.push_back(handoffAtom(unit, skeleton, *handoff, layouts));
      continue;
    }
    atoms.push_back(termAtom(state, term, termLayouts.lookup(term)));
  }
  addEnds(/*outputs=*/true);
  return std::nullopt;
}

std::optional<double> SegmentPricer::known(const Atom &atom) {
  const TermAssignment &assignment = atom.assignment;
  if (atom.isRelayout)
    return ledger.knownRelayout(assignment.inputs.front(),
                                assignment.outputs.front(), assignment.mesh,
                                atom.elementType);
  return ledger.knownTerm(*atom.info->entry, atom.info->term, atom.info->key,
                          assignment, atom.unitTerm);
}

FailureOr<double> SegmentPricer::closedForm(const Atom &atom) {
  const MeshCostParams &params = query.getMeshParams();
  const TermAssignment &assignment = atom.assignment;
  if (atom.isRelayout) {
    const TensorAssignment &from = assignment.inputs.front();
    const TensorAssignment &to = assignment.outputs.front();
    SmallVector<size_t> paying;
    for (auto [meshDigit, place] : llvm::enumerate(from.layout)) {
      std::optional<DigitPlace> toPlace = to.layout[meshDigit];
      if (place && !(toPlace && holdsSameDigit(from, *place, to, *toPlace)))
        paying.push_back(meshDigit);
    }
    return communicationEstimate(params, assignment.mesh, paying,
                                 localBytes(from, atom.elementType) / 2.0);
  }

  SkeletonState::TermInfo &info = *atom.info;
  if (!info.allLocalPrice) {
    // Priced alone: an estimate leaves the kernel's glue out.
    TermAssignment local = assignment;
    for (TensorAssignment &tensor : local.inputs)
      tensor = allLocal(tensor);
    for (TensorAssignment &tensor : local.outputs)
      tensor = allLocal(tensor);
    FailureOr<double> price = priceAtom(
        Atom{&info, false, std::move(local), atom.elementType, atom.op},
        /*steps=*/nullptr);
    if (failed(price))
      return failure();
    info.allLocalPrice = *price;
  }

  // Every mesh digit that holds anything on one of the term's tensors divides
  // its work; the held communicating digits each add a communication. Its
  // bytes are the term's smallest local tile, which leans low on purpose: a
  // stencil's is its kernel, not its halo, but the estimate must stay below
  // the price for the exact stop.
  auto [inputTypes, outputTypes] = getElementTypes(info.term);
  SmallVector<size_t> holding, communicating;
  double smallestTile = kInfinity;
  TermDigitRoles roles = termDigitRolesOf(*info.entry, info.term, assignment);
  auto visit = [&](const TensorAssignment &tensor, Type elementType,
                   ArrayRef<SmallVector<DigitRole>> tensorRoles) {
    smallestTile =
        std::min(smallestTile, double(localBytes(tensor, elementType)));
    for (auto [dimension, digits] : llvm::enumerate(tensorRoles))
      for (auto [digit, role] : llvm::enumerate(digits)) {
        std::optional<size_t> meshDigit = getHoldingMeshDigit(
            tensor, DigitPlace{int64_t(dimension), int64_t(digit)});
        if (!meshDigit)
          continue;
        if (!llvm::is_contained(holding, *meshDigit))
          holding.push_back(*meshDigit);
        if (role == DigitRole::CommunicatingRole &&
            !llvm::is_contained(communicating, *meshDigit))
          communicating.push_back(*meshDigit);
      }
  };
  size_t position = 0;
  for (auto [tensor, elementType] :
       llvm::zip_equal(assignment.inputs, inputTypes))
    visit(tensor, elementType, roles[position++]);
  for (auto [tensor, elementType] :
       llvm::zip_equal(assignment.outputs, outputTypes))
    visit(tensor, elementType, roles[position++]);
  double parallelism = 1;
  for (size_t meshDigit : holding)
    parallelism *= assignment.mesh.digits[meshDigit].extent;
  return *info.allLocalPrice / parallelism +
         communicationEstimate(params, assignment.mesh, communicating,
                               smallestTile);
}

FailureOr<double> SegmentPricer::estimateAtom(const Atom &atom) {
  if (std::optional<double> price = known(atom))
    return *price;
  return closedForm(atom);
}

FailureOr<double> SegmentPricer::priceAtom(
    const Atom &atom,
    std::shared_ptr<const std::vector<PrimitiveStep>> *steps) {
  const TermAssignment &assignment = atom.assignment;
  FailureOr<double> price =
      atom.isRelayout
          ? ledger.priceRelayout(assignment.inputs.front(),
                                 assignment.outputs.front(), assignment.mesh,
                                 atom.elementType, atom.op, steps)
          : ledger.priceTerm(*atom.info->entry, atom.info->term, atom.info->key,
                             assignment, atom.unitTerm);
  if (failed(price) && ledger.checkFailure())
    return atom.op->emitError() << *ledger.checkFailure();
  return price;
}

FailureOr<std::shared_ptr<const CostCache::UnitEntry::Cut>>
SegmentPricer::cutOf(const Atom &atom, const std::string &assignment) {
  auto &cut = atom.info->cuts[assignment];
  if (!cut) {
    auto emitted =
        query.termCut(*atom.info->entry, atom.info->term, atom.assignment);
    if (failed(emitted))
      return failure();
    cut = std::move(*emitted);
  }
  return cut;
}

FailureOr<std::shared_ptr<const CostCache::UnitEntry::Cut>>
SegmentPricer::piecesOf(const Atom &atom, const std::string &assignment) {
  if (!atom.unitTerm)
    return cutOf(atom, assignment);
  auto [found, inserted] = atom.info->pieces.try_emplace(assignment);
  if (inserted) {
    FailureOr<KernelCost> cost =
        query.priceUnitTerm(*atom.unitTerm, atom.assignment);
    if (failed(cost)) {
      atom.info->pieces.erase(found);
      return failure();
    }
    found->second = std::move(cost->pieces);
  }
  return found->second;
}

FailureOr<PricedPlan> SegmentPricer::price(const DerivationUnit &unit,
                                           const Skeleton &skeleton,
                                           ArrayRef<JointLayout> layouts,
                                           const PathBudget &budget,
                                           PlanDetail detail) {
  bool withSteps = detail >= PlanDetail::Steps;
  PricedPlan priced;
  auto refuse = [&](std::string rejection) {
    ++stats.plansRefused;
    priced.refused = true;
    priced.rejection = std::move(rejection);
    return priced;
  };
  SmallVector<Atom, 0> atoms;
  if (std::optional<std::string> refusal =
          planAtoms(unit, skeleton, layouts, atoms))
    return refuse(*refusal);
  for (auto [segment, layout] : llvm::enumerate(layouts)) {
    const SegmentFacts &facts = factsOf(unit, skeleton, segment, layout);
    std::string name = "segment " + std::to_string(segment);
    if (budget.maxBytes && facts.peakBytes > *budget.maxBytes)
      return refuse(name + " holds " + std::to_string(facts.peakBytes) +
                    " bytes of a tensor per device, over the budget's " +
                    std::to_string(*budget.maxBytes));
    if (budget.maxReplicated && facts.peakReplication > *budget.maxReplicated)
      return refuse(name + " leaves " + std::to_string(facts.peakReplication) +
                    " mask digits unheld on a tensor, over the budget's " +
                    std::to_string(*budget.maxReplicated));
    priced.peakBytes = std::max(priced.peakBytes, facts.peakBytes);
    priced.peakReplication =
        std::max(priced.peakReplication, facts.peakReplication);
  }

  ++stats.plansPriced;
  MLIRContext *context = unit.op->getContext();
  const SkeletonState &state = stateOf(unit, skeleton);
  for (const Atom &atom : atoms) {
    // An atom met for the first time is estimated before it is priced, to
    // count where the estimate isn't a lower bound.
    std::optional<double> estimate;
    if (!known(atom)) {
      FailureOr<double> closed = closedForm(atom);
      if (failed(closed))
        return failure();
      estimate = *closed;
    }
    CostCache::UnitEntry::Term &term = priced.terms.emplace_back();
    term.kind =
        atom.isRelayout ? kRelayoutKind.str() : atom.info->term.getKind().str();
    FailureOr<double> latency =
        priceAtom(atom, withSteps && atom.isRelayout ? &term.steps : nullptr);
    if (failed(latency))
      return failure();
    term.latency = *latency;
    if (estimate && *latency < *estimate && !pricesAgree(*latency, *estimate))
      ++stats.estimateViolations;
    (atom.info ? priced.termsCost : priced.endsCost) += *latency;
    if (withSteps) {
      if (atom.info)
        term.assignment =
            mlir::debugString(printTermAssignment(context, atom.assignment));
      bool isKindTerm = atom.info && !atom.isRelayout;
      if (isKindTerm && detail >= PlanDetail::Pieces) {
        auto pieces = piecesOf(atom, term.assignment);
        if (failed(pieces))
          return failure();
        term.pieces = std::move(*pieces);
      }
      if (isKindTerm && detail >= PlanDetail::Cuts) {
        auto cut = cutOf(atom, term.assignment);
        if (failed(cut))
          return failure();
        term.cut = std::move(*cut);
      }
      term.placement = describeSides(atom.assignment);
      if (state.chain)
        term.chunks = std::make_shared<
            const std::vector<CostCache::UnitEntry::TermChunkRecord>>(
            chunkRecords(unit, skeleton, atom));
    }
  }
  for (const CostCache::UnitEntry::Term &term : priced.terms)
    priced.cost += term.latency;
  if (withSteps) {
    std::vector<std::vector<Read>> reads = itemReads(skeleton);
    assert(reads.size() == priced.terms.size() &&
           "a plan's items are its ends and its derivation's terms");
    // In a chain each item reads one item, or the unit's operand.
    SmallVector<std::optional<unsigned>> producers;
    for (const std::vector<Read> &termReads : reads) {
      std::optional<unsigned> &producer = producers.emplace_back();
      for (const Read &read : termReads)
        if (read.kind == Read::Kind::Term)
          producer = read.index;
    }
    for (auto [term, termReads] : llvm::zip_equal(priced.terms, reads))
      term.reads = std::move(termReads);
    if (state.chain)
      lns::nameAcrossStillRelayouts(priced.terms, producers);
  }
  return priced;
}

std::vector<CostCache::UnitEntry::TermChunkRecord>
SegmentPricer::chunkRecords(const DerivationUnit &unit,
                            const Skeleton &skeleton, const Atom &atom) {
  using UnitEntry = CostCache::UnitEntry;
  const TermAssignment &assignment = atom.assignment;
  if (atom.end) {
    // An end relays between the contract's boundary tensor and the plan's
    // boundary tensor node, both over the contract's digits: the contract's
    // side is named by its place, the plan's by the plan digit there.
    const SegmentGraph::End &end = *atom.end;
    unsigned position = end.isOutput
                            ? unit.contract.inputs.size() + end.position
                            : end.position;
    const DenseMap<PlanDigit, DigitPlace> &places =
        skeleton.boundaryPlaces[position];
    auto nameOf = [&](bool isOutput, unsigned,
                      DigitPlace place) -> lns::TensorDigit {
      const TensorAssignment &tensor =
          isOutput ? assignment.outputs.front() : assignment.inputs.front();
      if (isOutput == end.isOutput)
        return UnitEntry::BoundaryDigit{
            position, (unsigned)place.dimension,
            (uint64_t)getDigitWeight(tensor, place)};
      for (auto [digit, digitPlace] : places)
        if (digitPlace == place)
          return UnitEntry::InnerDigit{digit};
      llvm_unreachable("every digit of a boundary tensor is a plan digit");
    };
    return lns::recordTermChunks(
        lns::unmovedLocalChunks(assignment.inputs.front(),
                                assignment.outputs.front()),
        nameOf);
  }

  GrammarTermOp term = atom.info->term;
  SmallVector<PlanView> views = getGeneralTermViews(skeleton.plan, term);
  unsigned numInputs = term.getInputs().size();
  auto nameOf = [&](bool isOutput, unsigned position,
                    DigitPlace place) -> lns::TensorDigit {
    const PlanView &view = views[isOutput ? numInputs + position : position];
    return UnitEntry::InnerDigit{view[place.dimension][place.digit]};
  };
  if (atom.isRelayout)
    return lns::recordTermChunks(
        lns::unmovedLocalChunks(assignment.inputs.front(),
                                assignment.outputs.front()),
        nameOf);
  return lns::recordTermChunks(
      lns::independentTermChunks(*atom.info->entry, term, assignment,
                                 query.getSetup().mesh),
      nameOf);
}

FailureOr<double> SegmentPricer::estimate(const DerivationUnit &unit,
                                          const Skeleton &skeleton,
                                          ArrayRef<JointLayout> layouts) {
  SmallVector<Atom, 0> atoms;
  if (planAtoms(unit, skeleton, layouts, atoms))
    return kInfinity;
  double total = 0;
  for (const Atom &atom : atoms) {
    FailureOr<double> estimate = estimateAtom(atom);
    if (failed(estimate))
      return failure();
    total += *estimate;
  }
  return total;
}

bool SegmentPricer::allKnown(const DerivationUnit &unit,
                             const Skeleton &skeleton,
                             ArrayRef<JointLayout> layouts) {
  SmallVector<Atom, 0> atoms;
  (void)planAtoms(unit, skeleton, layouts, atoms);
  return llvm::all_of(
      atoms, [&](const Atom &atom) { return known(atom).has_value(); });
}

FailureOr<MinSumTables>
SegmentPricer::tables(const DerivationUnit &unit, const Skeleton &skeleton,
                      ArrayRef<SmallVector<JointLayout>> domains,
                      const PathBudget &budget) {
  const SegmentGraph &graph = skeleton.graph;
  assert(domains.size() == graph.segments.size() && "a domain per segment");
  SkeletonState &state = stateOf(unit, skeleton);
  MinSumTables tables;
  for (auto [segment, domain] : llvm::enumerate(domains)) {
    std::vector<double> &unary = tables.unary.emplace_back();
    for (const JointLayout &joint : domain) {
      ++tables.entries;
      const SegmentFacts &facts = factsOf(unit, skeleton, segment, joint);
      if (facts.refusal) {
        unary.push_back(kInfinity);
        continue;
      }
      double value =
          kSoftBudgetPenalty * excess(unit, skeleton, segment, joint, budget);
      SmallVector<JointLayout> layouts = layoutsWith(skeleton, segment, joint);
      SmallVector<Atom, 0> atoms;
      ArrayRef<unsigned> terms = graph.segments[segment].terms;
      for (auto [term, layout] :
           llvm::zip_equal(terms, state.termLayouts(terms, facts.layouts)))
        atoms.push_back(termAtom(state, term, layout));
      for (const SegmentGraph::End &end : graph.ends)
        if (end.segment == segment)
          atoms.push_back(endAtom(unit, skeleton, end, layouts));
      for (const SegmentGraph::Handoff &handoff : graph.handoffs)
        if (handoff.from == segment && handoff.to == segment)
          atoms.push_back(handoffAtom(unit, skeleton, handoff, layouts));
      for (const Atom &atom : atoms) {
        FailureOr<double> estimate = estimateAtom(atom);
        if (failed(estimate))
          return failure();
        value += *estimate;
      }
      unary.push_back(value);
    }
  }

  for (const SegmentGraph::Handoff &handoff : graph.handoffs) {
    if (handoff.from == handoff.to)
      continue;
    std::vector<double> cells;
    for (auto [row, fromJoint] : llvm::enumerate(domains[handoff.from])) {
      for (auto [column, toJoint] : llvm::enumerate(domains[handoff.to])) {
        if (std::isinf(tables.unary[handoff.from][row]) ||
            std::isinf(tables.unary[handoff.to][column])) {
          cells.push_back(kInfinity);
          continue;
        }
        ++tables.entries;
        SmallVector<JointLayout> layouts(graph.segments.size());
        layouts[handoff.from] = fromJoint;
        layouts[handoff.to] = toJoint;
        FailureOr<double> estimate =
            estimateAtom(handoffAtom(unit, skeleton, handoff, layouts));
        if (failed(estimate))
          return failure();
        cells.push_back(*estimate);
      }
    }
    tables.pair.emplace_back(handoff.from, handoff.to, std::move(cells));
  }
  stats.tableEntries += tables.entries;
  return tables;
}

namespace {

// A unit's boundary tensors at its contract, inputs then outputs, each with
// its element type.
SmallVector<std::pair<const TensorAssignment *, Type>>
boundaryTensors(const DerivationUnit &unit) {
  SmallVector<std::pair<const TensorAssignment *, Type>> boundaries;
  for (auto [tensor, type] :
       llvm::zip_equal(unit.contract.inputs, unit.op->getOperandTypes()))
    boundaries.emplace_back(&tensor, cast<ShapedType>(type).getElementType());
  for (auto [tensor, type] :
       llvm::zip_equal(unit.contract.outputs, unit.op->getResultTypes()))
    boundaries.emplace_back(&tensor, cast<ShapedType>(type).getElementType());
  return boundaries;
}

// `tensor`'s frozen holding: the contract's, the unit's mask digits cleared.
TensorAssignment frozenHolding(const DerivationUnit &unit,
                               const TensorAssignment &tensor) {
  TensorAssignment frozen = tensor;
  for (size_t meshDigit : unit.maskDigits)
    frozen.layout[meshDigit] = std::nullopt;
  frozen.localOrder = getNaturalLocalOrder(frozen.dims, frozen.layout);
  return frozen;
}

} // namespace

PathBudget tileBudget(const DerivationUnit &unit, int doublings) {
  assert(doublings >= -62 && doublings <= 62 &&
         "a tile's doublings keep every shift of an int64 defined");
  const TermAssignment &contract = unit.contract;
  int64_t tile = 0, contractTile = 0;
  for (auto [tensor, elementType] : boundaryTensors(unit)) {
    contractTile = std::max(contractTile, localBytes(*tensor, elementType));
    TensorAssignment frozen = frozenHolding(unit, *tensor);
    // Per extent, the tensor's unheld digits; a mask digit can hold one of
    // its own extent.
    std::map<int64_t, size_t> unheld;
    for (auto [dimension, digits] : llvm::enumerate(frozen.dims))
      for (auto [digit, extent] : llvm::enumerate(digits))
        if (extent > 1 &&
            !getHoldingMeshDigit(
                frozen, DigitPlace{int64_t(dimension), int64_t(digit)}))
          ++unheld[extent];
    int64_t held = 1;
    for (size_t meshDigit : unit.maskDigits) {
      int64_t extent = contract.mesh.digits[meshDigit].extent;
      auto found = unheld.find(extent);
      if (found == unheld.end() || found->second == 0)
        continue;
      --found->second;
      held *= extent;
    }
    tile = std::max(tile, localBytes(frozen, elementType) / held);
  }

  constexpr int64_t most = std::numeric_limits<int64_t>::max();
  int64_t scaled;
  if (doublings < 0)
    scaled = tile >> -doublings;
  else if (tile > (most >> doublings))
    scaled = most;
  else
    scaled = tile << doublings;
  // The unit may always hold what it is handed and hands on.
  PathBudget budget;
  budget.maxBytes = std::max(scaled, contractTile);
  return budget;
}

int64_t unheldBytes(const DerivationUnit &unit) {
  int64_t bytes = 0;
  for (auto [tensor, elementType] : boundaryTensors(unit))
    bytes =
        std::max(bytes, localBytes(frozenHolding(unit, *tensor), elementType));
  return bytes;
}

} // namespace mlir::enzyme::distributed::lns
