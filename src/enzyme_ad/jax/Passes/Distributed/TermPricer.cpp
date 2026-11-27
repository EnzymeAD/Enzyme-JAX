#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/DebugStringHelper.h"

#include <cmath>

#include "src/enzyme_ad/jax/Dialect/Distributed/GrammarRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Structure.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/SetupStates.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/UnitPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"
#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "llvm/Support/FormatVariadic.h"

namespace mlir::enzyme::distributed {

void appendTermMeshDigits(std::vector<int64_t> &key, const TermMesh &mesh) {
  key.push_back(mesh.digits.size());
  for (const MeshDigit &digit : mesh.digits)
    llvm::append_range(key, ArrayRef<int64_t>{static_cast<int64_t>(digit.axis),
                                              digit.stride, digit.extent});
}

void appendTensorAssignment(std::vector<int64_t> &key,
                            const TensorAssignment &tensor) {
  key.push_back(tensor.dims.size());
  for (ArrayRef<int64_t> extents : tensor.dims) {
    key.push_back(extents.size());
    llvm::append_range(key, extents);
  }
  key.push_back(tensor.layout.size());
  for (std::optional<DigitPlace> place : tensor.layout) {
    key.push_back(place ? place->dimension : -1);
    key.push_back(place ? place->digit : -1);
  }
  key.push_back(tensor.localOrder.size());
  for (ArrayRef<DigitPlace> places : tensor.localOrder) {
    key.push_back(places.size());
    for (DigitPlace place : places) {
      key.push_back(place.dimension);
      key.push_back(place.digit);
    }
  }
}

std::vector<int64_t> flattenTermAssignment(const TermAssignment &assignment) {
  std::vector<int64_t> flattened;
  appendTermMeshDigits(flattened, assignment.mesh);
  for (ArrayRef<TensorAssignment> tensors :
       {ArrayRef(assignment.inputs), ArrayRef(assignment.outputs)}) {
    flattened.push_back(tensors.size());
    for (const TensorAssignment &tensor : tensors)
      appendTensorAssignment(flattened, tensor);
  }
  return flattened;
}

TermPricer::PositionalKey
TermPricer::positionalKeyOf(KeyId key, const TermAssignment &assignment) {
  return {key, assignment.mesh.symbol.getAsOpaquePointer(),
          flattenTermAssignment(assignment)};
}

std::string TermPricer::textKeyOf(MLIRContext *context, KeyId key,
                                  const TermAssignment &assignment) const {
  const CostSetup &setup = query.getSetup();
  return sha256Hex("term " + std::to_string(key) + "\n" +
                   mlir::debugString(printTermAssignment(context, assignment)) +
                   "\n" + setup.backend->name().str() + "\n" +
                   setup.target.cacheKey() + "\n" + meshStridesKey(setup));
}

TermPricer::TermPricer(CostSetup setup, llvm::StringRef dumpKernelModulesTo)
    : query(std::move(setup), dumpKernelModulesTo),
      termKeysCanonical(
          lns::termKeysApply(getPhysicalAxes(query.getSetup().mesh))) {}

TermAssignment
TermPricer::allLocalAssignment(const PropagationKey &key,
                               ArrayRef<int64_t> batchExtents) const {
  const CostSetup &setup = query.getSetup();
  TermAssignment assignment;
  assignment.mesh.symbol =
      FlatSymbolRefAttr::get(PhysicalMeshOp(setup.mesh).getSymNameAttr());
  for (auto [axis, type] : llvm::enumerate(getPhysicalAxes(setup.mesh)))
    assignment.mesh.digits.push_back(
        MeshDigit{axis, /*stride=*/1, static_cast<int64_t>(type.getExtent())});

  OperatorAxesAttr roles = key.getRoles();
  auto layOut = [&](sdy::TensorMappingAttr mapping) {
    TensorAssignment tensor;
    for (sdy::DimMappingAttr dimension : mapping.getDimMappings()) {
      SmallVector<int64_t> &digits = tensor.dims.emplace_back();
      for (int64_t axis : dimension.getFactorIndices())
        digits.push_back(roles.getAxisExtents()[axis]);
    }
    for (int64_t extent : batchExtents)
      tensor.dims.push_back({extent});
    tensor.layout.assign(assignment.mesh.digits.size(), std::nullopt);
    tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
    return tensor;
  };
  for (sdy::TensorMappingAttr mapping : roles.getMappings(/*isResult=*/false))
    assignment.inputs.push_back(layOut(mapping));
  for (sdy::TensorMappingAttr mapping : roles.getMappings(/*isResult=*/true))
    assignment.outputs.push_back(layOut(mapping));
  return assignment;
}

TermAssignment TermPricer::holdingBatchDigit(const PropagationKey &key,
                                             size_t meshDigit) const {
  SmallVector<PhysicalCommAxisType> axes =
      getPhysicalAxes(query.getSetup().mesh);
  assert(meshDigit < axes.size() && "the mesh has no such digit");
  int64_t extent = axes[meshDigit].getExtent();
  TermAssignment assignment = allLocalAssignment(key, {extent});
  for (TensorAssignment &tensor :
       llvm::concat<TensorAssignment>(assignment.inputs, assignment.outputs)) {
    int64_t batchDimension = tensor.dims.size() - 1;
    tensor.layout[meshDigit] = DigitPlace{batchDimension, 0};
    tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
  }
  return assignment;
}

std::optional<TermAssignment>
TermPricer::holdingRoleDigit(const PropagationKey &key,
                             size_t meshDigit) const {
  SmallVector<PhysicalCommAxisType> axes =
      getPhysicalAxes(query.getSetup().mesh);
  assert(meshDigit < axes.size() && "the mesh has no such digit");
  TermAssignment assignment = allLocalAssignment(key);
  size_t roleDimensions = assignment.inputs.front().dims.size();
  for (size_t dimension = 0; dimension < roleDimensions; ++dimension) {
    ArrayRef<int64_t> digits = assignment.inputs.front().dims[dimension];
    for (size_t digit = 0; digit < digits.size(); ++digit) {
      if (digits[digit] != axes[meshDigit].getExtent())
        continue;
      for (TensorAssignment &tensor : llvm::concat<TensorAssignment>(
               assignment.inputs, assignment.outputs)) {
        tensor.layout[meshDigit] = DigitPlace{static_cast<int64_t>(dimension),
                                              static_cast<int64_t>(digit)};
        tensor.localOrder = getNaturalLocalOrder(tensor.dims, tensor.layout);
      }
      return assignment;
    }
  }
  return std::nullopt;
}

Pricer TermPricer::allLocalPricer() {
  const CostSetup &setup = query.getSetup();
  std::string identity = "all-local\n" + termPricerKey(setup);
  auto failure = std::make_shared<std::string>();
  return Pricer{
      std::move(identity),
      [this, failure](DerivationCache::Access &derivation, KeyId key) -> Cost {
        if (derivation.expander.key(key).getKind() == kRelayoutKind)
          return 0;
        FailureOr<double> price = priceAllLocal(derivation, key);
        if (succeeded(price) && std::isfinite(*price))
          return *price;
        if (failure->empty()) {
          llvm::raw_string_ostream os(*failure);
          os << "the all-local price of ";
          derivation.expander.key(key).print(os);
          os << " is not finite or can't be taken";
        }
        return 0;
      },
      failure};
}

FailureOr<double> TermPricer::priceAllLocal(DerivationCache::Access &derivation,
                                            KeyId key,
                                            std::optional<Location> loc) {
  return price(derivation, key,
               allLocalAssignment(derivation.expander.key(key)), loc);
}

FailureOr<double> TermPricer::price(DerivationCache::Access &derivation,
                                    KeyId id, const TermAssignment &assignment,
                                    std::optional<Location> maybeLoc,
                                    TermKey termKey) {
  const PropagationKey &key = derivation.expander.key(id);
  MLIRContext *context = key.getKind().getContext();
  Location loc = maybeLoc.value_or(UnknownLoc::get(context));
  if (key.getKind() == "relayout")
    return emitError(loc) << "relayout terms are priced by the collective memo";
  // Canonical keys can merge differently priced terms on a mesh that doesn't
  // number its devices densely (lns::termKeysApply), so there every term is
  // priced at its own assignment and Check has nothing to compare.
  if (!termKeysCanonical)
    termKey = TermKey::Off;
  auto latencyOf = [&](const CostCache::TermEntry &entry) -> FailureOr<double> {
    if (!entry.latency)
      return emitError(loc) << "term can't be priced: " << entry.rejection;
    return *entry.latency;
  };
  PositionalKey positional = positionalKeyOf(id, assignment);
  auto priced = pricedTerms.find(positional);
  bool remembered = priced != pricedTerms.end();
  if (remembered) {
    assert(priced->second.textKey == textKeyOf(context, id, assignment) &&
           "a term's memo key covers everything its text key prints");
    // A price the canonical key supplied answers TermKey::On only: Off and
    // Check price the assignment itself. Check is answered only by a price a
    // Check request made, so that it compares every term it meets, whatever
    // an earlier search under another mode priced.
    const PricedTerm &memo = priced->second;
    bool answers = termKey == TermKey::Check
                       ? memo.checked
                       : memo.own || termKey == TermKey::On;
    if (answers)
      return latencyOf(memo.entry);
  }

  bool canonical = termKey != TermKey::Off;
  bool counting = keyCounters.enabled && !remembered;
  std::optional<lns::AtomKey> signature;
  if (canonical || counting)
    signature = signatureOf(key, id, assignment);
  if (counting)
    ++keyCounters.terms;
  auto known = canonical && signature ? pricedSignatures.find(*signature)
                                      : pricedSignatures.end();
  bool found = known != pricedSignatures.end();
  // A rejection's message can name the mesh digits of the assignment it was
  // made for, so a term whose canonical key was rejected is priced itself,
  // for its own message.
  bool own = !found || !known->second.latency;
  CostCache::TermEntry entry;
  if (own) {
    ++ownPriceCount;
    entry = priceOwn(key, id, assignment, /*countKernelTexts=*/true);
    if (canonical && signature && !found)
      pricedSignatures.emplace(*signature, entry);
  } else {
    entry = known->second;
  }
  if (termKey == TermKey::Check && found) {
    ++checkCount;
    CostCache::TermEntry ownEntry =
        own ? entry : priceOwn(key, id, assignment, /*countKernelTexts=*/false);
    own = true;
    const CostCache::TermEntry &canonicalEntry = known->second;
    bool agree =
        ownEntry.latency && canonicalEntry.latency
            ? lns::pricesAgree(*ownEntry.latency, *canonicalEntry.latency)
            : !ownEntry.latency && !canonicalEntry.latency;
    // Reachable only if the canonical key merges differently priced terms,
    // or a backend's prices break the key's assumptions (AtomKeys.h).
    if (!agree || forcesFault(PricingCheck::TermKey)) {
      auto describe = [](const CostCache::TermEntry &described) {
        return described.latency
                   ? llvm::formatv("{0:f3}", *described.latency).str()
                   : "a rejection (" + described.rejection + ")";
      };
      std::string message;
      llvm::raw_string_ostream stream(message);
      stream << "term-key=check: the term ";
      key.print(stream);
      stream << " at " << printTermAssignment(context, assignment) << " costs "
             << describe(ownEntry) << " at its own assignment but "
             << describe(canonicalEntry) << " by its canonical key";
      return emitPricingFault(loc, std::move(message));
    }
  }
  if (counting && entry.latency) {
    keyCounters.termLatencies.insert(*entry.latency);
    if (signature)
      keyCounters.termPriced(std::move(*signature), *entry.latency);
  }
  PricedTerm memoized;
  memoized.entry = entry;
  memoized.own = own;
  memoized.checked = termKey == TermKey::Check;
#ifndef NDEBUG
  memoized.textKey = textKeyOf(context, id, assignment);
#endif
  pricedTerms.insert_or_assign(std::move(positional), std::move(memoized));
  return latencyOf(entry);
}

CostCache::TermEntry TermPricer::priceOwn(const PropagationKey &key, KeyId id,
                                          const TermAssignment &assignment,
                                          bool countKernelTexts) {
  MLIRContext *context = key.getKind().getContext();
  CostCache &cache = getCostCache(context);
  std::string cacheKey = textKeyOf(context, id, assignment);
  if (std::optional<CostCache::TermEntry> entry = cache.lookupTerm(cacheKey))
    return *entry;
  CostCache::TermEntry computed;
  ErrorCollector errors(context, "the term can't be priced");
  FailureOr<double> latency = [&]() -> FailureOr<double> {
    const GrammarKindEntry *kind =
        getGrammarRegistry(context).lookup(key.getKind().getValue());
    if (!kind)
      return emitError(UnknownLoc::get(context))
             << "kind " << key.getKind() << " is not registered";

    Instance instance = buildInstance(key.getSpec());
    // A dft's base case reads its batch from its roles, so it is lowered on
    // a copy with the batched roles.
    size_t roleDimensions =
        key.getRoles().getMappings(false)[0].getDimMappings().size();
    SmallVector<int64_t> batchExtents;
    for (ArrayRef<int64_t> digits :
         ArrayRef(assignment.inputs.front().dims).drop_front(roleDimensions))
      batchExtents.push_back(getDimensionSize(digits));
    OpBuilder builder(context);
    OwningOpRef<func::FuncOp> scratch =
        builder.create<func::FuncOp>(UnknownLoc::get(context), "scratch_term",
                                     builder.getFunctionType({}, {}));
    builder.setInsertionPointToStart(scratch->addEntryBlock());
    FailureOr<Operation *> op =
        prepareLoweringOp(builder, instance.term, batchExtents, assignment,
                          UnknownLoc::get(context));
    if (failed(op))
      return failure();
    SmallVector<std::string> kernelTextKeys;
    FailureOr<double> priced = query.priceKindTerm(
        *kind, *op, assignment, /*dumpStem=*/"term-" + std::to_string(id),
        /*parts=*/nullptr,
        keyCounters.enabled && countKernelTexts ? &kernelTextKeys : nullptr);
    keyCounters.kernelTexts.insert(kernelTextKeys.begin(),
                                   kernelTextKeys.end());
    return priced;
  }();
  if (succeeded(latency))
    computed.latency = *latency;
  else
    computed.rejection = errors.str();
  cache.insertTerm(cacheKey, computed);
  return computed;
}

std::optional<lns::AtomKey>
TermPricer::signatureOf(const PropagationKey &key, KeyId id,
                        const TermAssignment &assignment) {
  const GrammarKindEntry *kind = getGrammarRegistry(key.getKind().getContext())
                                     .lookup(key.getKind().getValue());
  if (!kind)
    return std::nullopt;
  // A pricer's assignment lays out the key's role dimensions, then its batch
  // dimensions, so the key's roles have no batch axis of their own.
  lns::TermDigitRoles digitRoles = lns::termDigitRoles(
      key.getRoles(), shardingTypesOf(*kind, key.getRoles(), key.getParams()),
      /*batchAxes=*/{}, assignment);
  return lns::termAtomKey(
      id, digitRoles, assignment,
      lns::linkClassesOf(query.getMeshParams(), assignment.mesh));
}

LogicalResult TermPricer::emitPricingFault(Location loc, std::string message) {
  mlir::emitError(loc) << message;
  notePricingFault(std::move(message));
  return failure();
}

std::string termPricerKey(const CostSetup &setup) {
  PhysicalMeshOp mesh = setup.mesh;
  std::string key = setup.backend->name().str() + "\n" +
                    setup.target.cacheKey() + "\n" +
                    meshParamsKey(meshCostParamsFromPhysicalMesh(mesh)) + "\n" +
                    meshStridesKey(setup) + "\nextents";
  for (PhysicalCommAxisType axis : getPhysicalAxes(mesh))
    key += " " + std::to_string(axis.getExtent());
  return key;
}

namespace {
// A TermPricer with the module that holds the clone of the mesh it prices on.
// The module is declared first so it outlives the pricer.
struct OwnedTermPricer {
  OwnedTermPricer(const CostSetup &setup, llvm::StringRef dumpKernelModulesTo)
      : module(ModuleOp::create(
            UnknownLoc::get(PhysicalMeshOp(setup.mesh).getContext()))),
        pricer(cloneInto(*module, setup), dumpKernelModulesTo) {}

  static CostSetup cloneInto(ModuleOp module, const CostSetup &setup) {
    OpBuilder builder = OpBuilder::atBlockBegin(module.getBody());
    CostSetup owned = setup;
    owned.mesh = cast<PhysicalMeshOp>(builder.clone(*setup.mesh));
    return owned;
  }

  OwningOpRef<ModuleOp> module;
  TermPricer pricer;
};
} // namespace

std::shared_ptr<TermPricer> getTermPricer(const CostSetup &setup,
                                          llvm::StringRef dumpKernelModulesTo) {
  std::string key = "term pricer\n" + termPricerKey(setup);
  std::shared_ptr<void> state =
      getSetupStates(PhysicalMeshOp(setup.mesh).getContext())
          .getOrCreate(key, [&]() -> std::shared_ptr<void> {
            return std::make_shared<OwnedTermPricer>(setup,
                                                     dumpKernelModulesTo);
          });
  auto *owned = static_cast<OwnedTermPricer *>(state.get());
  return std::shared_ptr<TermPricer>(state, &owned->pricer);
}

} // namespace mlir::enzyme::distributed
