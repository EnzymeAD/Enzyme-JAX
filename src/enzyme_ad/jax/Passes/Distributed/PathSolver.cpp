#include "src/enzyme_ad/jax/Passes/Distributed/PathSolver.h"

#include "src/enzyme_ad/jax/Dialect/Distributed/CollectiveDecomposer.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/MeshCostMetadata.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LeafParts.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>

#define DEBUG_TYPE "path-solver"

namespace mlir::enzyme::distributed::lns {

FailureOr<FlatPlanPrice> priceFlatPlan(KernelCostQuery &query,
                                       const PlacedFlatPlan &placed) {
  const MaterializedPlan &materialized = placed.materialized;
  FailureOr<std::vector<CostCache::UnitEntry::Term>> terms =
      query.priceTerms(placed.op, materialized, "flat-plan");
  if (failed(terms))
    return failure();

  // Every term of a plan works on the contract's element type and mesh.
  Type elementType =
      getElementTypes(materialized.loweringOps.front()).first.front();
  const TermMesh &mesh = materialized.plan.assignments.front().mesh;
  FailureOr<double> enter = query.priceRelayout(
      placed.enter.first, placed.enter.second, mesh, elementType, placed.op);
  if (failed(enter))
    return failure();
  FailureOr<double> leave = query.priceRelayout(
      placed.leave.first, placed.leave.second, mesh, elementType, placed.op);
  if (failed(leave))
    return failure();

  FlatPlanPrice price;
  price.terms = std::move(*terms);
  for (ArrayRef<size_t> run : placed.runTerms) {
    double latency = 0;
    for (size_t term : run)
      latency += price.terms[term].latency;
    price.runs.push_back(latency);
  }
  for (size_t term : placed.changeTerms)
    price.changes.push_back(price.terms[term].latency);
  price.enter = *enter;
  price.leave = *leave;
  price.total = price.enter + price.leave;
  for (const CostCache::UnitEntry::Term &term : price.terms)
    price.total += term.latency;
  return price;
}

std::string formatPlan(const FlatPlan &plan) {
  std::string text;
  llvm::raw_string_ostream os(text);
  llvm::interleave(
      plan.runs, os,
      [&](const FlatPlan::Run &run) {
        os << formatPoint(run.end) << ":";
        llvm::interleave(
            run.layout, os,
            [&](std::optional<Position> position) {
              if (position)
                os << *position;
              else
                os << "-";
            },
            ",");
      },
      ";");
  return text;
}

namespace {

// The unsigned integers of `text` separated by `separator`; no numbers for an
// empty `text`.
FailureOr<SmallVector<size_t>> parseNumbers(StringRef text, char separator) {
  SmallVector<size_t> numbers;
  if (text.empty())
    return numbers;
  SmallVector<StringRef> pieces;
  text.split(pieces, separator);
  for (StringRef piece : pieces) {
    size_t number;
    if (piece.trim().getAsInteger(10, number))
      return failure();
    numbers.push_back(number);
  }
  return numbers;
}

} // namespace

FailureOr<FlatPlan> parsePlan(StringRef text) {
  FlatPlan parsed;
  SmallVector<StringRef> runs;
  text.split(runs, ';');
  for (StringRef run : runs) {
    auto [pointText, layoutText] = run.split(':');
    if (!run.contains(':') || layoutText.contains(':'))
      return failure();
    FailureOr<SmallVector<size_t>> point = parseNumbers(pointText, '.');
    FailureOr<Layout> layout = parseLayout(layoutText);
    if (failed(point) || point->empty() || failed(layout))
      return failure();
    parsed.runs.push_back({std::move(*point), std::move(*layout)});
  }
  return parsed;
}

FailureOr<Layout> parseLayout(StringRef text) {
  Layout layout;
  if (text.empty())
    return layout;
  SmallVector<StringRef> pieces;
  text.split(pieces, ',');
  for (StringRef piece : pieces) {
    piece = piece.trim();
    if (piece == "-") {
      layout.push_back(std::nullopt);
      continue;
    }
    size_t position;
    if (piece.getAsInteger(10, position))
      return failure();
    layout.push_back(position);
  }
  return layout;
}

bool pricesAgree(double first, double second) {
  if (first == second)
    return true;
  if (std::isinf(first) || std::isinf(second))
    return false;
  return std::abs(first - second) <= 1e-6 * std::max(1.0, std::abs(first));
}

PathPricing::PathPricing(const CostSetup &setup, RelayoutKey relayoutKey,
                         TermKey termKey)
    : PathPricing(setup, meshCostParamsFromPhysicalMesh(setup.mesh),
                  /*termPricer=*/nullptr, /*forms=*/nullptr,
                  /*runColumns=*/nullptr, relayoutKey, termKey) {}

PathPricing::PathPricing(const CostSetup &setup, const MeshCostParams &params,
                         std::shared_ptr<TermPricer> termPricer,
                         std::shared_ptr<RelayoutForms> forms,
                         std::shared_ptr<RunColumnCache> runColumns,
                         RelayoutKey relayoutKey, TermKey termKey)
    : termPricer(termPricer ? std::move(termPricer)
                            : getTermPricer(setup, /*dumpKernelModulesTo=*/"")),
      forms(forms ? std::move(forms) : std::make_shared<RelayoutForms>()),
      runColumns(runColumns ? std::move(runColumns)
                            : std::make_shared<RunColumnCache>()),
      query(setup, params), relayoutKey(relayoutKey), termKey(termKey) {}

RelayoutForms::Key RelayoutForms::keyOf(const TensorAssignment &from,
                                        const TensorAssignment &to,
                                        const TermMesh &termMesh,
                                        Type elementType) {
  std::vector<int64_t> flattened;
  appendTermMeshDigits(flattened, termMesh);
  appendTensorAssignment(flattened, from);
  appendTensorAssignment(flattened, to);
  return {elementType.getAsOpaquePointer(),
          termMesh.symbol.getAsOpaquePointer(), std::move(flattened)};
}

FailureOr<const std::optional<NormalizedCollective> *>
RelayoutForms::form(KernelCostQuery &query, const TensorAssignment &from,
                    const TensorAssignment &to, const TermMesh &termMesh,
                    Type elementType, Operation *op) {
  Key key = keyOf(from, to, termMesh, elementType);
  auto found = forms.find(key);
  if (found != forms.end())
    return &found->second;
  FailureOr<std::optional<NormalizedCollective>> built =
      query.relayoutForm(from, to, termMesh, elementType, op);
  if (failed(built))
    return failure();
  return &forms.emplace(std::move(key), std::move(*built)).first->second;
}

FailureOr<const RelayoutForms::PatternForm *>
RelayoutForms::form(KernelCostQuery &query, const ChangePattern &pattern,
                    const ChangePattern &positional, TensorsFn tensors,
                    const TermMesh &termMesh, Type elementType, Operation *op) {
  auto found = patternForms.find(pattern);
  if (found != patternForms.end())
    return &found->second;
  auto [from, to] = tensors();
  FailureOr<std::optional<NormalizedCollective>> built =
      query.relayoutForm(from, to, termMesh, elementType, op);
  if (failed(built))
    return failure();
  // An indivisible piece is where a moved position's place could matter to
  // the price (ChangePattern).
  assert((!*built || (*built)->pieces.empty()) &&
         "a relayout keyed by its pattern has no indivisible pieces");
  PatternForm patternForm{std::move(*built),
                          keyOf(from, to, termMesh, elementType), positional};
  return &patternForms.emplace(pattern, std::move(patternForm)).first->second;
}

unsigned RelayoutForms::context(const FlatPlanUnit &unit, bool isOutput) {
  const TensorAssignment &tensor =
      isOutput ? unit.contract.outputs.front() : unit.contract.inputs.front();
  SmallVector<size_t> maskDigits(unit.maskDigits);
  llvm::sort(maskDigits);
  std::vector<int64_t> flattened;
  flattened.push_back(maskDigits.size());
  appendTermMeshDigits(flattened, unit.contract.mesh);
  flattened.push_back(isOutput);
  flattened.push_back(tensor.localOrder ==
                      getNaturalLocalOrder(tensor.dims, tensor.layout));
  flattened.push_back(tensor.dims.size());
  for (ArrayRef<int64_t> dimension : tensor.dims) {
    flattened.push_back(dimension.size());
    llvm::append_range(flattened, dimension);
  }
  for (auto [meshDigit, place] : llvm::enumerate(tensor.layout)) {
    if (llvm::is_contained(maskDigits, meshDigit))
      continue;
    flattened.push_back(place ? place->dimension : -1);
    flattened.push_back(place ? place->digit : -1);
  }
  llvm::append_range(flattened, maskDigits);
  Type elementType =
      cast<ShapedType>(unit.op->getOperand(0).getType()).getElementType();
  Key key{elementType.getAsOpaquePointer(),
          unit.contract.mesh.symbol.getAsOpaquePointer(), std::move(flattened)};
  return contexts.try_emplace(std::move(key), contexts.size()).first->second;
}

namespace {

// The most mask digits whose same-axis order a ChangePattern makes canonical;
// a larger unit keeps mesh-digit order, which is sound but not canonical.
// plan() keeps every combination of component variants while their product
// is within kMaxVariantCombinations. A component is two or more moved mask
// digits (mesh atoms tied by partners) and offers at most three variants: the
// half-split, the path closure and one conjugation, since only a path's start
// is a plain gather unit and a relayout has no all-reduce. With d moved digits
// the product is therefore at most 3^(d / 2), and at this bound no trim drops
// a variant by component order.
constexpr size_t kMaxSameAxisDigits = 6;

constexpr size_t variantProductBound(size_t movedDigits) {
  size_t bound = 1;
  for (size_t component = 0; component < movedDigits / 2; ++component)
    bound *= 3;
  return bound;
}
static_assert(variantProductBound(kMaxSameAxisDigits) <=
                  kMaxVariantCombinations,
              "canonical same-axis order needs plan() to keep every variant");

} // namespace

UnitChangePatterns::UnitChangePatterns(const FlatPlanUnit &unit,
                                       RelayoutForms &forms)
    : unit(unit), forms(forms), meshDigitOrder(unit.maskDigits.size()) {
  std::iota(meshDigitOrder.begin(), meshDigitOrder.end(), 0);
  llvm::sort(meshDigitOrder, [&](size_t first, size_t second) {
    return unit.maskDigits[first] < unit.maskDigits[second];
  });
  if (meshDigitOrder.size() > kMaxSameAxisDigits)
    return;
  auto axisOf = [&](size_t index) {
    return unit.contract.mesh.digits[unit.maskDigits[meshDigitOrder[index]]]
        .axis;
  };
  for (size_t first = 0; first < meshDigitOrder.size();) {
    size_t end = first + 1;
    while (end < meshDigitOrder.size() && axisOf(end) == axisOf(first))
      ++end;
    if (end - first > 1)
      axisRuns.push_back({first, end});
    first = end;
  }
}

namespace {

// The labels of `from` and `to` over the mask digits taken in `order`: each
// layout's holdings in that order, positions numbered by first appearance.
void labelsInOrder(ArrayRef<size_t> order, const Layout &from, const Layout &to,
                   SmallVectorImpl<int8_t> &labels) {
  SmallVector<Position, 16> seen;
  labels.clear();
  for (const Layout *layout : {&from, &to}) {
    for (size_t maskIndex : order) {
      std::optional<Position> position = (*layout)[maskIndex];
      if (!position) {
        labels.push_back(-1);
        continue;
      }
      auto found = llvm::find(seen, *position);
      if (found == seen.end()) {
        seen.push_back(*position);
        found = std::prev(seen.end());
      }
      labels.push_back(static_cast<int8_t>(found - seen.begin()));
    }
  }
}

} // namespace

ChangePattern UnitChangePatterns::positional(bool isOutput, const Layout &from,
                                             const Layout &to) {
  // Interned on first use, so contexts get their ids in the order relayouts
  // first meet them.
  std::optional<unsigned> &context = contexts[isOutput];
  if (!context)
    context = forms.context(unit, isOutput);
  ChangePattern pattern;
  pattern.context = *context;
  labelsInOrder(meshDigitOrder, from, to, pattern.labels);
  return pattern;
}

// Same-axis order is exact for prices, not for steps:
// - priceForm plans without a PlanBudget (priceNormalized), so plan() is an
//   exact DP over step orders and component variants (CollectiveDecomposer.h,
//   D6 and D13);
// - under N1 that search space and every footprint are symmetric under
//   permuting one axis's atoms, so the minimum is too, and only the argmin's
//   tie-break among equal-cost chains depends on atom order. A pattern's form
//   therefore prices a same-axis swap of its representative exactly, but may
//   list other equal-cost steps;
// - plan() truncates by order in two places, neither of which drops a
//   candidate here. Trimming component variants to kMaxVariantCombinations
//   by component order can't fire at the mask sizes canonicalized
//   (kMaxSameAxisDigits). A step pool above kMaxSubsetPool gets its single
//   steps and one maximal group chosen by unit order, but a relayout's
//   all-gather pool is grouped whole, and a ready all-to-all pool's members
//   place distinct local extent-2 digits whose product divides the element
//   count, so its maximal group is the whole pool too.
// The canonical labels are memoized by the positional ones, since a solve
// asks for the same relayouts' patterns many times.
ChangePattern UnitChangePatterns::canonical(const ChangePattern &positional) {
  if (axisRuns.empty())
    return positional;
  auto [memo, inserted] = canonicalOf.try_emplace(positional);
  if (!inserted)
    return memo->second;
  // Every order of each axis run's mask digits, as one odometer of
  // permutations over the runs' slots; each slot list starts sorted and
  // next_permutation leaves it sorted again when it wraps. The positional
  // labels are already numbered by first appearance, so relabelling them in
  // an order gives that order's labels.
  ChangePattern least = positional;
  size_t count = meshDigitOrder.size();
  SmallVector<size_t, 8> slots =
      llvm::to_vector<8>(llvm::seq<size_t>(0, count));
  SmallVector<int8_t, 16> labels, seen;
  while (true) {
    size_t run = 0;
    while (run < axisRuns.size() &&
           !std::next_permutation(slots.begin() + axisRuns[run].first,
                                  slots.begin() + axisRuns[run].second))
      ++run;
    if (run == axisRuns.size())
      break;
    labels.clear();
    seen.clear();
    for (size_t side : {0, 1}) {
      for (size_t slot : slots) {
        int8_t label = positional.labels[side * count + slot];
        if (label < 0) {
          labels.push_back(-1);
          continue;
        }
        auto *found = llvm::find(seen, label);
        if (found == seen.end()) {
          seen.push_back(label);
          found = std::prev(seen.end());
        }
        labels.push_back(static_cast<int8_t>(found - seen.begin()));
      }
    }
    if (labels < least.labels)
      least.labels = labels;
  }
  memo->second = least;
  return least;
}

ChangePattern UnitChangePatterns::of(bool isOutput, const Layout &from,
                                     const Layout &to) {
  return canonical(positional(isOutput, from, to));
}

namespace {

// The contract's element type, which every tensor of a dft unit has.
Type unitElementType(const FlatPlanUnit &unit) {
  return cast<ShapedType>(unit.op->getOperand(0).getType()).getElementType();
}

// Whether two plan steps are the same collective with the same footprint.
bool sameStep(const PrimitiveStep &first, const PrimitiveStep &second) {
  auto sameAtom = [](const StepAtom &a, const StepAtom &b) {
    return a.axis == b.axis && a.atom == b.atom && a.extent == b.extent &&
           a.stride == b.stride;
  };
  return first.kind == second.kind &&
         llvm::equal(first.atoms, second.atoms, sameAtom) &&
         first.payloadIn == second.payloadIn &&
         first.payloadOut == second.payloadOut &&
         first.latency == second.latency && first.volume == second.volume;
}

} // namespace

FailureOr<double> PathPricing::priceByFullKey(const FlatPlanUnit &unit,
                                              const TensorAssignment &from,
                                              const TensorAssignment &to) {
  RelayoutForms::Key key =
      RelayoutForms::keyOf(from, to, unit.contract.mesh, unitElementType(unit));
  auto found = relayouts.find(key);
  if (found != relayouts.end())
    return found->second;
  FailureOr<Form> built = forms->form(query, from, to, unit.contract.mesh,
                                      unitElementType(unit), unit.op);
  if (failed(built))
    return failure();
  FailureOr<double> price =
      **built ? priceForm(***built, query.getMeshParams(), unit.op) : 0.0;
  if (succeeded(price)) {
    if (termPricer->getKeyCounters().enabled)
      countRelayoutMiss(unit, from, to, *price, /*pattern=*/nullptr);
    relayouts.emplace(std::move(key), *price);
  }
  return price;
}

void PathPricing::countRelayoutMiss(const FlatPlanUnit &unit,
                                    const TensorAssignment &from,
                                    const TensorAssignment &to, double price,
                                    const ChangePattern *pattern) {
  DenseKeyCounters &counters = termPricer->getKeyCounters();
  ++counters.relayoutPatterns;
  size_t setting = counters.settingIndex(meshParamsKey(query.getMeshParams()));
  AtomKey key =
      relayoutAtomKey(from, to, unit.contract.mesh, unitElementType(unit),
                      linkClassesOf(query.getMeshParams(), unit.contract.mesh));
  counters.relayoutPriced(setting, std::move(key), price);
  if (pattern) {
    std::vector<int64_t> labels{pattern->context};
    llvm::append_range(labels, pattern->labels);
    counters.relayoutSameAxisPatterns.emplace(setting, std::move(labels));
  }
}

LogicalResult PathPricing::checkPattern(
    const FlatPlanUnit &unit, bool isOutput, const Layout &from,
    const Layout &to, RelayoutForms::TensorsFn tensors,
    const ChangePattern &pattern, const ChangePattern &positional,
    const RelayoutForms::PatternForm &patternForm, double price) {
  auto [fromTensor, toTensor] = tensors();
  Type elementType = unitElementType(unit);
  RelayoutForms::Key key = RelayoutForms::keyOf(
      fromTensor, toTensor, unit.contract.mesh, elementType);
  // A pair is kept as checked only once it agrees, so a mismatch fails every
  // price that meets it, whichever pricer meets it first.
  if (key == patternForm.representative || checkedPairs.count({pattern, key}))
    return success();
  FailureOr<Form> full = forms->form(query, fromTensor, toTensor,
                                     unit.contract.mesh, elementType, unit.op);
  if (failed(full))
    return failure();

  // Each form's price at this setting with its steps; none moves nothing.
  using Steps = std::shared_ptr<const std::vector<PrimitiveStep>>;
  auto withSteps = [&](const std::optional<NormalizedCollective> &form,
                       Steps &steps) -> FailureOr<double> {
    return form ? priceForm(*form, query.getMeshParams(), unit.op, &steps)
                : 0.0;
  };
  Steps patternSteps, fullSteps;
  FailureOr<double> patternPrice = withSteps(patternForm.form, patternSteps);
  FailureOr<double> fullPrice = withSteps(**full, fullSteps);
  if (failed(patternPrice) || failed(fullPrice))
    return failure();
  assert(*patternPrice == price &&
         "the pattern's memoized price is its form's");
  ArrayRef<PrimitiveStep> patternList =
      patternSteps ? ArrayRef<PrimitiveStep>(*patternSteps)
                   : ArrayRef<PrimitiveStep>();
  ArrayRef<PrimitiveStep> fullList = fullSteps
                                         ? ArrayRef<PrimitiveStep>(*fullSteps)
                                         : ArrayRef<PrimitiveStep>();
  // Only a relabelling of positions promises the same steps; a same-axis
  // swap promises the same price. Both relayouts have the pattern's context.
  bool relabelled =
      patternForm.representativePositional.labels == positional.labels;
  bool sameSteps = !relabelled || llvm::equal(patternList, fullList, sameStep);
  bool sameMoving = patternForm.form.has_value() == (*full)->has_value();
  bool agree = *patternPrice == *fullPrice && sameSteps && sameMoving;
  if (agree && !termPricer->forcesFault(PricingCheck::RelayoutKey)) {
    checkedPairs.emplace(pattern, key);
    return success();
  }
  std::string message;
  llvm::raw_string_ostream(message)
      << "relayout-key=check: the " << (isOutput ? "output" : "input")
      << " relayout " << formatLayout(from) << " -> " << formatLayout(to)
      << " costs " << llvm::formatv("{0:f3}", *patternPrice).str() << " in "
      << patternList.size() << " steps by its pattern but "
      << llvm::formatv("{0:f3}", *fullPrice).str() << " in " << fullList.size()
      << " steps by its full key"
      << (!sameMoving                   ? ", one of the two moving nothing"
          : *patternPrice == *fullPrice ? ", with different steps"
                                        : "");
  return termPricer->emitPricingFault(unit.op->getLoc(), std::move(message));
}

FailureOr<PathPricing::Form>
PathPricing::form(const FlatPlanUnit &unit, bool isOutput, const Layout &from,
                  const Layout &to, RelayoutForms::TensorsFn tensors) {
  auto ownForm = [&]() -> FailureOr<Form> {
    auto [fromTensor, toTensor] = tensors();
    return forms->form(query, fromTensor, toTensor, unit.contract.mesh,
                       unitElementType(unit), unit.op);
  };
  if (relayoutKey == RelayoutKey::Off)
    return ownForm();
  // Under Check, pricing the relayout compares its pattern's form with its
  // own.
  if (relayoutKey == RelayoutKey::Check &&
      failed(relayout(unit, isOutput, from, to, tensors)))
    return failure();
  // The pattern's form has this relayout's mesh atoms and steps only when the
  // two differ by a relabelling of positions alone.
  UnitChangePatterns patterns(unit, *forms);
  ChangePattern positional = patterns.positional(isOutput, from, to);
  FailureOr<const RelayoutForms::PatternForm *> patternForm =
      forms->form(query, patterns.canonical(positional), positional, tensors,
                  unit.contract.mesh, unitElementType(unit), unit.op);
  if (failed(patternForm))
    return failure();
  if ((*patternForm)->representativePositional.labels == positional.labels)
    return &(*patternForm)->form;
  return ownForm();
}

FailureOr<double> PathPricing::relayout(const FlatPlanUnit &unit, bool isOutput,
                                        const Layout &from, const Layout &to,
                                        RelayoutForms::TensorsFn tensors,
                                        UnitChangePatterns *patterns) {
  if (relayoutKey == RelayoutKey::Off) {
    auto [fromTensor, toTensor] = tensors();
    return priceByFullKey(unit, fromTensor, toTensor);
  }
  assert((!patterns || &patterns->getUnit() == &unit) &&
         "the patterns are the priced unit's");
  std::optional<UnitChangePatterns> ownPatterns;
  if (!patterns)
    patterns = &ownPatterns.emplace(unit, *forms);
  ChangePattern positional = patterns->positional(isOutput, from, to);
  ChangePattern pattern = patterns->canonical(positional);
  auto found = patternPrices.find(pattern);
  if (found != patternPrices.end() && relayoutKey == RelayoutKey::On)
    return found->second;
  FailureOr<const RelayoutForms::PatternForm *> patternForm =
      forms->form(query, pattern, positional, tensors, unit.contract.mesh,
                  unitElementType(unit), unit.op);
  if (failed(patternForm))
    return failure();
  double price;
  if (found != patternPrices.end()) {
    price = found->second;
  } else {
    FailureOr<double> priced =
        (*patternForm)->form
            ? priceForm(*(*patternForm)->form, query.getMeshParams(), unit.op)
            : 0.0;
    if (failed(priced))
      return failure();
    price = *priced;
    if (termPricer->getKeyCounters().enabled) {
      auto [fromTensor, toTensor] = tensors();
      countRelayoutMiss(unit, fromTensor, toTensor, price, &pattern);
    }
    patternPrices.emplace(pattern, price);
  }
  if (relayoutKey == RelayoutKey::Check &&
      failed(checkPattern(unit, isOutput, from, to, tensors, pattern,
                          positional, **patternForm, price)))
    return failure();
  return price;
}

namespace {

// The tensors a change, an enter and a leave relay, as (from, to).
//
// Under the alpha-beta model a relayout depends only on the mesh digits it
// changes and its payload. Between injective layouts the payload is one local
// tile; a gather's (a mask digit going to nothing) is the local tile before
// it, and a slice back is free. Every tensor of a dft unit has the contract's
// element count and type, so its local tile at a layout is the same at every
// boundary, and a change is priced on the contract's input tensor wherever it
// sits. The solve's re-price checks that claim.
std::pair<TensorAssignment, TensorAssignment>
changeTensors(const FlatPlanUnit &unit, const Layout &from, const Layout &to) {
  return {boundaryAt(unit, /*isOutput=*/false, from),
          boundaryAt(unit, /*isOutput=*/false, to)};
}

std::pair<TensorAssignment, TensorAssignment>
enterTensors(const FlatPlanUnit &unit, const Layout &layout) {
  return {unit.contract.inputs.front(),
          boundaryAt(unit, /*isOutput=*/false, layout)};
}

std::pair<TensorAssignment, TensorAssignment>
leaveTensors(const FlatPlanUnit &unit, const Layout &layout) {
  return {boundaryAt(unit, /*isOutput=*/true, layout),
          unit.contract.outputs.front()};
}

} // namespace

FailureOr<double> PathPricing::change(const FlatPlanUnit &unit,
                                      const Layout &from, const Layout &to,
                                      UnitChangePatterns *patterns) {
  if (from == to)
    return 0.0;
  return relayout(
      unit, /*isOutput=*/false, from, to,
      [&] { return changeTensors(unit, from, to); }, patterns);
}

FailureOr<double> PathPricing::enter(const FlatPlanUnit &unit,
                                     const Layout &layout,
                                     UnitChangePatterns *patterns) {
  return relayout(
      unit, /*isOutput=*/false, unit.lin, layout,
      [&] { return enterTensors(unit, layout); }, patterns);
}

FailureOr<double> PathPricing::leave(const FlatPlanUnit &unit,
                                     const Layout &layout,
                                     UnitChangePatterns *patterns) {
  return relayout(
      unit, /*isOutput=*/true, layout, unit.lout,
      [&] { return leaveTensors(unit, layout); }, patterns);
}

FailureOr<PathPricing::Form> PathPricing::changeForm(const FlatPlanUnit &unit,
                                                     const Layout &from,
                                                     const Layout &to) {
  static const std::optional<NormalizedCollective> nothingMoves;
  if (from == to)
    return &nothingMoves;
  return form(unit, /*isOutput=*/false, from, to,
              [&] { return changeTensors(unit, from, to); });
}

FailureOr<PathPricing::Form> PathPricing::enterForm(const FlatPlanUnit &unit,
                                                    const Layout &layout) {
  return form(unit, /*isOutput=*/false, unit.lin, layout,
              [&] { return enterTensors(unit, layout); });
}

FailureOr<PathPricing::Form> PathPricing::leaveForm(const FlatPlanUnit &unit,
                                                    const Layout &layout) {
  return form(unit, /*isOutput=*/true, layout, unit.lout,
              [&] { return leaveTensors(unit, layout); });
}

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr size_t kMaxLayouts = 4096;
constexpr size_t kMaxBruteForcePlans = 2000;
// The most layouts for which a solve keeps its change prices densely (32 MiB).
constexpr size_t kMaxDenseChangeLayouts = 2048;

// The unit's lattice points in mixed radix, dimension 0 most significant: the
// first is the zero point, the last the full point, and a point's index is
// above that of every point it grows from.
SmallVector<Point> latticePoints(const FlatPlanUnit &unit) {
  SmallVector<Point> points{Point()};
  for (size_t count : unit.numPositions) {
    SmallVector<Point> next;
    for (const Point &point : points)
      for (size_t consumed = 0; consumed <= count; ++consumed) {
        Point &extended = next.emplace_back(point);
        extended.push_back(consumed);
      }
    points = std::move(next);
  }
  return points;
}

// Every lattice move: `to` grows from `from` in at least one dimension and
// shrinks in none. Each is a block choice or, ending full, the last level's
// base step, so every move is a run some plan can take.
SmallVector<LatticeMove> latticeMoves(const FlatPlanUnit &unit,
                                      ArrayRef<Point> points) {
  SmallVector<LatticeMove> moves;
  for (auto [from, start] : llvm::enumerate(points))
    for (size_t to = from + 1; to < points.size(); ++to) {
      const Point &end = points[to];
      if (llvm::all_of(llvm::zip_equal(start, end), [](auto pair) {
            return std::get<0>(pair) <= std::get<1>(pair);
          }))
        moves.push_back({from, to, unit.getRunPositions(start, end)});
    }
  return moves;
}

bool holdsAny(const Layout &layout, ArrayRef<Position> positions) {
  return llvm::any_of(layout, [&](std::optional<Position> position) {
    return position && llvm::is_contained(positions, *position);
  });
}

// The layouts of `alphabet` within `budget`, sorted and deduplicated, so a
// solve never visits an over-budget layout and depends on the alphabet as a
// set.
SmallVector<Layout> canonicalAlphabet(const FlatPlanUnit &unit,
                                      ArrayRef<Layout> alphabet,
                                      const PathBudget &budget) {
  assert(
      llvm::all_of(
          alphabet,
          [&](const Layout &layout) {
            return layout.size() == unit.maskDigits.size() &&
                   llvm::all_of(layout, [&](std::optional<Position> position) {
                     return !position || (*position < unit.getNumPositions() &&
                                          llvm::count(layout, position) == 1);
                   });
          }) &&
      "an alphabet layout holds distinct positions, one entry per mask digit");
  SmallVector<Layout> sorted = llvm::to_vector(
      llvm::make_filter_range(alphabet, [&](const Layout &layout) {
        return (!budget.maxReplicated ||
                replicatedCount(layout) <= *budget.maxReplicated) &&
               (!budget.maxBytes ||
                layoutBytes(unit, layout) <= *budget.maxBytes);
      }));
  llvm::sort(sorted);
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  return sorted;
}

bool isZeroPoint(const Point &point) {
  return llvm::all_of(point, [](size_t consumed) { return consumed == 0; });
}

// PathTables::sliceSources of `alphabet`, which is sorted: each layout's held
// mask digits set to nothing in every nonempty subset, and looked up.
SmallVector<SmallVector<size_t>> sliceSourcesOf(ArrayRef<Layout> alphabet) {
  SmallVector<SmallVector<size_t>> sources(alphabet.size());
  for (auto [index, target] : llvm::enumerate(alphabet)) {
    SmallVector<size_t> held;
    for (auto [digit, position] : llvm::enumerate(target))
      if (position)
        held.push_back(digit);
    for (uint64_t subset = 1; subset < (uint64_t(1) << held.size()); ++subset) {
      Layout source = target;
      for (auto [bit, digit] : llvm::enumerate(held))
        if (subset & (uint64_t(1) << bit))
          source[digit] = std::nullopt;
      const Layout *found = llvm::lower_bound(alphabet, source);
      if (found != alphabet.end() && *found == source)
        sources[index].push_back(found - alphabet.begin());
    }
  }
  return sources;
}

} // namespace

// The probe derivation a run from `from` to `to` is priced on (see
// PathTables::build): its runs end at [from, to, full], an empty first or last
// run dropped. `run` is the run's index in it and `keys` its terms' interned
// keys.
struct RunProbe {
  FlatPlanShape shape;
  size_t run;
  SmallVector<KeyId> keys;
};

namespace {

// Takes the context's DerivationCache, so the caller must not hold it.
RunProbe buildRunProbe(const FlatPlanUnit &unit, const Point &from,
                       const Point &to) {
  bool fromZero = isZeroPoint(from);
  Point full(unit.numPositions.begin(), unit.numPositions.end());
  SmallVector<Point> ends;
  if (!fromZero)
    ends.push_back(from);
  ends.push_back(to);
  if (to != full)
    ends.push_back(full);
  RunProbe probe{buildFlatPlanShape(unit, ends), fromZero ? 0u : 1u, {}};
  DerivationCache::Access derivation =
      getDerivationCache(unit.op->getContext()).use();
  for (size_t term : probe.shape.runTerms[probe.run]) {
    FailureOr<KeyId> key =
        derivation.expander.intern(probe.shape.chain.terms[term]);
    assert(succeeded(key) && "a probe's terms are of registered kinds");
    probe.keys.push_back(*key);
  }
  return probe;
}

// The probe's run's terms at `assignments` (layOutRun's): its dft and
// twiddles through the pricing's TermPricer.
FailureOr<double> priceRunTerms(const FlatPlanUnit &unit, const RunProbe &probe,
                                ArrayRef<TermAssignment> assignments,
                                PathPricing &pricing,
                                DerivationCache::Access &derivation) {
  double price = 0;
  for (auto [key, assignment] : llvm::zip_equal(probe.keys, assignments)) {
    FailureOr<double> term = pricing.termPricer->price(
        derivation, key, assignment, unit.op->getLoc(), pricing.termKey);
    if (failed(term))
      return failure();
    price += *term;
  }
  return price;
}

// The probe's run held at `layout`, which holds none of its positions: its
// dft and twiddles through the pricing's TermPricer.
FailureOr<double> priceRun(const FlatPlanUnit &unit, const RunProbe &probe,
                           const Layout &layout, PathPricing &pricing,
                           DerivationCache::Access &derivation) {
  FailureOr<std::vector<TermAssignment>> assignments =
      layOutRun(unit, probe.shape, probe.run, layout);
  if (failed(assignments))
    return failure();
  return priceRunTerms(unit, probe, *assignments, pricing, derivation);
}

// `layout`, over `unit`'s mask digits, with its entries in mesh-digit order.
Layout inMeshDigitOrder(const FlatPlanUnit &unit, const Layout &layout) {
  if (llvm::is_sorted(unit.maskDigits))
    return layout;
  SmallVector<size_t, 8> order(unit.maskDigits.size());
  std::iota(order.begin(), order.end(), 0);
  llvm::sort(order, [&](size_t first, size_t second) {
    return unit.maskDigits[first] < unit.maskDigits[second];
  });
  Layout translated;
  for (size_t maskIndex : order)
    translated.push_back(layout[maskIndex]);
  return translated;
}

// `unit` with its mask digits, and their ends, in mesh-digit order.
FlatPlanUnit withSortedMaskDigits(const FlatPlanUnit &unit) {
  FlatPlanUnit sorted = unit;
  sorted.maskDigits = llvm::to_vector(unit.maskDigits);
  llvm::sort(sorted.maskDigits);
  sorted.lin = inMeshDigitOrder(unit, unit.lin);
  sorted.lout = inMeshDigitOrder(unit, unit.lout);
  return sorted;
}

} // namespace

RunColumns::RunColumns(const FlatPlanUnit &unit)
    : points(latticePoints(unit)), moves(latticeMoves(unit, points)),
      pointStrides(unit.numPositions.size()), probes(moves.size()) {
  size_t stride = 1;
  for (size_t dimension = unit.numPositions.size(); dimension-- > 0;) {
    pointStrides[dimension] = stride;
    stride *= unit.numPositions[dimension] + 1;
  }
}

RunColumns::~RunColumns() = default;

size_t RunColumns::moveIndex(const Point &from, const Point &to) const {
  auto pointIndex = [&](const Point &point) {
    size_t index = 0;
    for (auto [consumed, stride] : llvm::zip_equal(point, pointStrides))
      index += consumed * stride;
    return index;
  };
  // Moves are listed by `from`, then `to`, both ascending (latticeMoves).
  size_t fromIndex = pointIndex(from), toIndex = pointIndex(to);
  const LatticeMove *found = llvm::lower_bound(
      moves, std::make_pair(fromIndex, toIndex),
      [](const LatticeMove &move, std::pair<size_t, size_t> key) {
        return std::make_pair(move.from, move.to) < key;
      });
  assert(found != moves.end() && found->from == fromIndex &&
         found->to == toIndex && "a run's end grows from its start");
  return found - moves.begin();
}

FailureOr<ArrayRef<double>> RunColumns::column(const FlatPlanUnit &unit,
                                               const Layout &layout,
                                               PathPricing &pricing,
                                               std::optional<size_t> move) {
  Layout ordered = inMeshDigitOrder(unit, layout);
  auto [found, inserted] = columns.try_emplace(ordered);
  SmallVector<double> &prices = found->second;
  if (inserted) {
    // NaN marks an entry not yet priced, never a price: a failed pricing
    // leaves it NaN, and a NaN price would only be priced again.
    prices.assign(moves.size(), std::numeric_limits<double>::quiet_NaN());
    for (auto [index, lattice] : llvm::enumerate(moves))
      if (holdsAny(ordered, lattice.positions))
        prices[index] = kInfinity;
  }
  SmallVector<size_t> unpriced;
  auto askFor = [&](size_t index) {
    if (std::isnan(prices[index]))
      unpriced.push_back(index);
  };
  if (move)
    askFor(*move);
  else
    for (size_t index = 0; index < moves.size(); ++index)
      askFor(index);
  if (unpriced.empty()) {
    ++columnsReused;
    return ArrayRef<double>(prices);
  }
  ++columnsPriced;

  // Every probe first: building one takes the DerivationCache, which the run
  // prices are read under.
  std::optional<FlatPlanUnit> sorted;
  for (size_t index : unpriced) {
    if (probes[index])
      continue;
    if (!sorted)
      sorted = withSortedMaskDigits(unit);
    const LatticeMove &lattice = moves[index];
    probes[index] = std::make_unique<RunProbe>(
        buildRunProbe(*sorted, points[lattice.from], points[lattice.to]));
    ++probesBuilt;
  }
  // Laid out by layOut, which TableReuse::Check repeats to compare.
  DerivationCache::Access derivation =
      getDerivationCache(unit.op->getContext()).use();
  for (size_t index : unpriced) {
    FailureOr<std::vector<TermAssignment>> assignments =
        layOut(unit, layout, index);
    if (failed(assignments))
      return failure();
    FailureOr<double> price =
        priceRunTerms(unit, *probes[index], *assignments, pricing, derivation);
    if (failed(price))
      return failure();
    prices[index] = *price;
  }
  return ArrayRef<double>(prices);
}

FailureOr<std::vector<TermAssignment>>
RunColumns::layOut(const FlatPlanUnit &unit, const Layout &layout,
                   size_t move) const {
  const RunProbe *probe = probes[move].get();
  assert(probe && "a priced run has its probe");
  // The probe's shape names the mask digits in mesh-digit order; `unit`
  // gives only the op and the term mesh, which every unit of the key shares.
  return layOutRun(unit, probe->shape, probe->run,
                   inMeshDigitOrder(unit, layout));
}

// What a run's price reads of `unit` besides its layout (RunColumns): its key
// and the key's axes as the contract's digits line up with them, the extents
// of its peeled (batch) axes, its lattice, its term mesh, every non-mask mesh
// digit's holding on the contract's input, and the mask digits as sorted mesh
// digits.
RunColumnCache::Key RunColumnCache::keyOf(const FlatPlanUnit &unit) {
  SmallVector<size_t> maskDigits(unit.maskDigits);
  llvm::sort(maskDigits);
  std::vector<int64_t> flattened;
  flattened.push_back(unit.key.id);
  flattened.push_back(unit.key.axisMap.size());
  for (auto [axis, ref] : llvm::enumerate(unit.key.axisMap)) {
    flattened.push_back(ref.peeled);
    flattened.push_back(ref.index);
    // readPlanDigits gives a peeled atom its axis's extent, which the terms'
    // tensors carry.
    flattened.push_back(ref.peeled ? unit.refined.axes.getAxisExtent(axis) : 0);
  }
  flattened.push_back(unit.aligned.size());
  for (const auto &tensor : unit.aligned) {
    flattened.push_back(tensor.size());
    for (const auto &dimension : tensor) {
      flattened.push_back(dimension.size());
      for (std::optional<int64_t> axis : dimension)
        flattened.push_back(axis ? *axis : -1);
    }
  }
  flattened.push_back(unit.numPositions.size());
  llvm::append_range(flattened, unit.numPositions);
  appendTermMeshDigits(flattened, unit.contract.mesh);
  for (auto [meshDigit, place] :
       llvm::enumerate(unit.contract.inputs.front().layout)) {
    if (llvm::is_contained(maskDigits, meshDigit))
      continue;
    flattened.push_back(place ? place->dimension : -1);
    flattened.push_back(place ? place->digit : -1);
  }
  llvm::append_range(flattened, maskDigits);
  return {unit.contract.mesh.symbol.getAsOpaquePointer(), std::move(flattened)};
}

RunColumns &RunColumnCache::of(const FlatPlanUnit &unit) {
  std::unique_ptr<RunColumns> &columns = byKey[keyOf(unit)];
  if (!columns)
    columns = std::make_unique<RunColumns>(unit);
  return *columns;
}

RunColumnCache::Counts RunColumnCache::counts() const {
  Counts counts;
  counts.runKeys = byKey.size();
  for (const auto &[key, columns] : byKey) {
    counts.columnsPriced += columns->columnsPriced;
    counts.columnsReused += columns->columnsReused;
    counts.probesBuilt += columns->probesBuilt;
  }
  return counts;
}

namespace {

// Whether two run prices are the same, exactly: shared prices are the very
// values an own table computes, not approximations of them.
bool samePrice(double first, double second) {
  return first == second || (std::isnan(first) && std::isnan(second));
}

// Whether TableReuse::Check finds a run's two prices the same (samePrice),
// unless the check is forced to disagree.
bool tablePricesAgree(const PathPricing &pricing, double shared, double own) {
  return samePrice(shared, own) &&
         !pricing.termPricer->forcesFault(PricingCheck::Tables);
}

// A TableReuse::Check difference in `unit`'s tables, which `describe` words:
// kept as a pricing fault of the setup and emitted at the unit's op.
LogicalResult tableReuseFault(const FlatPlanUnit &unit, PathPricing &pricing,
                              function_ref<void(raw_ostream &)> describe) {
  std::string message = "table reuse check: ";
  llvm::raw_string_ostream stream(message);
  describe(stream);
  return pricing.termPricer->emitPricingFault(unit.op->getLoc(),
                                              std::move(message));
}

// TableReuse::Check: fails, with an error at the unit's op, when `columns`
// lay out `unit`'s run of `move` at `layout` otherwise than `own`, the unit's
// own probe of the move, does.
LogicalResult compareLayOut(const FlatPlanUnit &unit, PathPricing &pricing,
                            const RunColumns &columns, size_t move,
                            const RunProbe &own, const Layout &layout) {
  FailureOr<std::vector<TermAssignment>> shared =
      columns.layOut(unit, layout, move);
  FailureOr<std::vector<TermAssignment>> ownAssignments =
      layOutRun(unit, own.shape, own.run, layout);
  if (failed(shared) || failed(ownAssignments))
    return failure();
  auto flattened = [](ArrayRef<TermAssignment> assignments) {
    return llvm::map_to_vector(assignments, [](const TermAssignment &term) {
      return std::make_pair(term.mesh.symbol.getAsOpaquePointer(),
                            flattenTermAssignment(term));
    });
  };
  if (flattened(*shared) == flattened(*ownAssignments))
    return success();
  const LatticeMove &lattice = columns.getMoves()[move];
  return tableReuseFault(unit, pricing, [&](raw_ostream &os) {
    os << "the run from " << formatPoint(columns.getPoints()[lattice.from])
       << " to " << formatPoint(columns.getPoints()[lattice.to]) << " at "
       << formatLayout(layout)
       << " lays out its terms otherwise from the run columns than on the "
          "unit's own";
  });
}

// PathTables::build's tables priced from `pricing`'s RunColumns.
FailureOr<PathTables> buildSharedTables(const FlatPlanUnit &unit,
                                        ArrayRef<Layout> alphabet,
                                        const PathBudget &budget,
                                        PathPricing &pricing) {
  RunColumns &columns = pricing.runColumns->of(unit);
  PathTables tables;
  tables.alphabet = canonicalAlphabet(unit, alphabet, budget);
  tables.sliceSources = sliceSourcesOf(tables.alphabet);
  tables.points = llvm::to_vector(columns.getPoints());
  tables.moves = llvm::to_vector(columns.getMoves());
  if (tables.alphabet.empty())
    return tables;
  tables.runs.assign(tables.moves.size(),
                     SmallVector<double>(tables.alphabet.size()));
  for (auto [index, layout] : llvm::enumerate(tables.alphabet)) {
    FailureOr<ArrayRef<double>> column = columns.column(unit, layout, pricing);
    if (failed(column))
      return failure();
    for (auto [move, price] : llvm::enumerate(*column))
      tables.runs[move][index] = price;
  }
  return tables;
}

// TableReuse::Check: fails, with an error at the unit's op, where the tables
// built from the run columns differ from those the unit builds on its own.
LogicalResult compareTables(const FlatPlanUnit &unit, PathPricing &pricing,
                            const RunColumns &columns, const PathTables &shared,
                            const PathTables &own) {
  if (shared.alphabet != own.alphabet)
    return tableReuseFault(unit, pricing, [&](raw_ostream &os) {
      os << "the shared table's alphabet of " << shared.alphabet.size()
         << " layouts differs from the unit's own " << own.alphabet.size();
    });
  if (shared.sliceSources != own.sliceSources)
    return tableReuseFault(unit, pricing, [&](raw_ostream &os) {
      os << "the shared table's slice sources differ from the unit's own";
    });
  if (own.alphabet.empty())
    return success();
  assert(shared.points == own.points &&
         shared.moves.size() == own.moves.size() &&
         "every unit of a run key has the same lattice");
  for (auto [index, move, sharedRuns, ownRuns] :
       llvm::enumerate(own.moves, shared.runs, own.runs)) {
    RunProbe probe =
        buildRunProbe(unit, own.points[move.from], own.points[move.to]);
    for (auto [layout, sharedPrice, ownPrice] :
         llvm::zip_equal(own.alphabet, sharedRuns, ownRuns)) {
      if (!tablePricesAgree(pricing, sharedPrice, ownPrice))
        return tableReuseFault(unit, pricing, [&](raw_ostream &os) {
          os << "the run from " << formatPoint(own.points[move.from]) << " to "
             << formatPoint(own.points[move.to]) << " at "
             << formatLayout(layout) << " is "
             << llvm::formatv("{0:f6}", sharedPrice)
             << " from the run columns but "
             << llvm::formatv("{0:f6}", ownPrice) << " on the unit's own";
        });
      if (!std::isinf(ownPrice) &&
          failed(compareLayOut(unit, pricing, columns, index, probe, layout)))
        return failure();
    }
  }
  return success();
}

// PathTables::build's tables priced on the unit's own probes.
//
// A run's price is the same in every plan that takes it: its dft and twiddle
// depend on the positions it and the earlier runs consume and on its layout,
// not on how the earlier runs were cut. So each move is priced on one probe
// derivation whose runs end at [from, to, full] (dropping an empty first or
// last run), laid out by the placement's own holding map. The solve's re-price
// checks that claim.
FailureOr<PathTables> buildOwnTables(const FlatPlanUnit &unit,
                                     ArrayRef<Layout> alphabet,
                                     const PathBudget &budget,
                                     PathPricing &pricing) {
  MLIRContext *context = unit.op->getContext();
  PathTables tables;
  tables.alphabet = canonicalAlphabet(unit, alphabet, budget);
  tables.sliceSources = sliceSourcesOf(tables.alphabet);
  tables.points = latticePoints(unit);
  tables.moves = latticeMoves(unit, tables.points);
  if (tables.alphabet.empty())
    return tables;
  for (const LatticeMove &move : tables.moves) {
    RunProbe probe =
        buildRunProbe(unit, tables.points[move.from], tables.points[move.to]);
    SmallVector<double> &prices =
        tables.runs.emplace_back(tables.alphabet.size());
    DerivationCache::Access derivation = getDerivationCache(context).use();
    for (auto [index, layout] : llvm::enumerate(tables.alphabet)) {
      if (holdsAny(layout, move.positions)) {
        prices[index] = kInfinity;
        continue;
      }
      FailureOr<double> price =
          priceRun(unit, probe, layout, pricing, derivation);
      if (failed(price))
        return failure();
      prices[index] = *price;
    }
  }
  return tables;
}

} // namespace

FailureOr<PathTables> PathTables::build(const FlatPlanUnit &unit,
                                        ArrayRef<Layout> alphabet,
                                        const PathBudget &budget,
                                        PathPricing &pricing,
                                        TableReuse tables) {
  if (tables == TableReuse::Off)
    return buildOwnTables(unit, alphabet, budget, pricing);
  FailureOr<PathTables> shared =
      buildSharedTables(unit, alphabet, budget, pricing);
  if (failed(shared) || tables == TableReuse::On)
    return shared;
  FailureOr<PathTables> own = buildOwnTables(unit, alphabet, budget, pricing);
  if (failed(own) ||
      failed(compareTables(unit, pricing, pricing.runColumns->of(unit), *shared,
                           *own)))
    return failure();
  return shared;
}

FlatPlanPricer::FlatPlanPricer(const FlatPlanUnit &unit, PathPricing &pricing,
                               TableReuse tables)
    : unit(unit), pricing(pricing), tables(tables),
      columns(tables == TableReuse::Off ? nullptr
                                        : &pricing.runColumns->of(unit)),
      patterns(unit, *pricing.forms) {}

FlatPlanPricer::~FlatPlanPricer() = default;

FailureOr<SmallVector<double>> FlatPlanPricer::runPrices(const FlatPlan &plan) {
  assert(!plan.runs.empty() && "a flat plan has runs");
#ifndef NDEBUG
  Point start(unit.numPositions.size(), 0);
  for (const FlatPlan::Run &run : plan.runs) {
    assert(!holdsAny(run.layout, unit.getRunPositions(start, run.end)) &&
           "a run's layout holds none of the positions it consumes");
    start = run.end;
  }
#endif
  if (!columns)
    return ownRunPrices(plan);
  SmallVector<double> prices;
  Point from(unit.numPositions.size(), 0);
  for (const FlatPlan::Run &run : plan.runs) {
    size_t move = columns->moveIndex(from, run.end);
    FailureOr<ArrayRef<double>> column =
        columns->column(unit, run.layout, pricing, move);
    if (failed(column))
      return failure();
    prices.push_back((*column)[move]);
    from = run.end;
  }
  if (tables != TableReuse::Check)
    return prices;
  FailureOr<SmallVector<double>> own = ownRunPrices(plan);
  if (failed(own))
    return failure();
  from = Point(unit.numPositions.size(), 0);
  for (auto [run, shared, ownPrice] :
       llvm::zip_equal(plan.runs, prices, *own)) {
    if (!tablePricesAgree(pricing, shared, ownPrice))
      return tableReuseFault(unit, pricing, [&](raw_ostream &os) {
        os << "the run to " << formatPoint(run.end) << " at "
           << formatLayout(run.layout) << " of plan " << formatPlan(plan)
           << " is " << llvm::formatv("{0:f6}", shared)
           << " from the run columns but " << llvm::formatv("{0:f6}", ownPrice)
           << " on the unit's own";
      });
    if (failed(compareLayOut(unit, pricing, *columns,
                             columns->moveIndex(from, run.end),
                             *probes[{from, run.end}], run.layout)))
      return failure();
    from = run.end;
  }
  return prices;
}

FailureOr<SmallVector<double>>
FlatPlanPricer::ownRunPrices(const FlatPlan &plan) {
  // Every probe first: building one takes the DerivationCache, which the run
  // prices are read under.
  SmallVector<const RunProbe *> runProbes;
  Point from(unit.numPositions.size(), 0);
  for (const FlatPlan::Run &run : plan.runs) {
    std::unique_ptr<RunProbe> &probe = probes[{from, run.end}];
    if (!probe)
      probe = std::make_unique<RunProbe>(buildRunProbe(unit, from, run.end));
    runProbes.push_back(probe.get());
    from = run.end;
  }

  SmallVector<double> prices;
  DerivationCache::Access derivation =
      getDerivationCache(unit.op->getContext()).use();
  for (auto [run, probe] : llvm::zip_equal(plan.runs, runProbes)) {
    FailureOr<double> price =
        priceRun(unit, *probe, run.layout, pricing, derivation);
    if (failed(price))
      return failure();
    prices.push_back(*price);
  }
  return prices;
}

FailureOr<double> FlatPlanPricer::price(const FlatPlan &plan) {
  FailureOr<SmallVector<double>> runs = runPrices(plan);
  if (failed(runs))
    return failure();
  double total = 0;
  for (double run : *runs)
    total += run;
  FailureOr<double> enter =
      pricing.enter(unit, plan.runs.front().layout, &patterns);
  FailureOr<double> leave =
      pricing.leave(unit, plan.runs.back().layout, &patterns);
  if (failed(enter) || failed(leave))
    return failure();
  total += *enter + *leave;
  for (auto [previous, next] :
       llvm::zip(plan.runs, llvm::drop_begin(plan.runs))) {
    FailureOr<double> change =
        pricing.change(unit, previous.layout, next.layout, &patterns);
    if (failed(change))
      return failure();
    total += *change;
  }
  return total;
}

FailureOr<PlanSummary> planSummary(const FlatPlanUnit &unit,
                                   const FlatPlan &plan,
                                   SmallVector<double> runKernels,
                                   PathPricing &pricing) {
  assert(runKernels.size() == plan.runs.size() && "one price per run");
  PlanSummary summary;
  summary.runKernels = std::move(runKernels);
  for (double run : summary.runKernels)
    summary.kernels += run;

  auto addForm = [&](FailureOr<PathPricing::Form> form, size_t boundary) {
    if (failed(form))
      return false;
    if (**form) {
      summary.relayouts.push_back(***form);
      summary.relayoutBoundary.push_back(boundary);
    }
    return true;
  };
  if (!addForm(pricing.enterForm(unit, plan.runs.front().layout), 0))
    return failure();
  for (auto [index, runs] :
       llvm::enumerate(llvm::zip(plan.runs, llvm::drop_begin(plan.runs)))) {
    auto [previous, next] = runs;
    if (!addForm(pricing.changeForm(unit, previous.layout, next.layout),
                 index + 1))
      return failure();
  }
  if (!addForm(pricing.leaveForm(unit, plan.runs.back().layout),
               plan.runs.size()))
    return failure();
  return summary;
}

FailureOr<std::vector<CostCache::UnitEntry::Term>> summaryTerms(
    const FlatPlanUnit &unit, const FlatPlan &plan, const PlanSummary &summary,
    const MeshCostParams &params,
    llvm::function_ref<PrimitiveStep(const PrimitiveStep &)> placeStep) {
  std::vector<CostCache::UnitEntry::Term> terms;
  size_t runs = plan.runs.size();
  size_t relayout = 0;
  for (size_t boundary = 0; boundary <= runs; ++boundary) {
    const Layout &before =
        boundary == 0 ? unit.lin : plan.runs[boundary - 1].layout;
    const Layout &after =
        boundary == runs ? unit.lout : plan.runs[boundary].layout;
    for (; relayout < summary.relayouts.size() &&
           summary.relayoutBoundary[relayout] == boundary;
         ++relayout) {
      CostCache::UnitEntry::Term term{
          kRelayoutKind.str(), "",
          formatLayout(before) + " -> " + formatLayout(after), 0};
      std::shared_ptr<const std::vector<PrimitiveStep>> steps;
      FailureOr<double> latency =
          priceForm(summary.relayouts[relayout], params, unit.op, &steps);
      if (failed(latency))
        return failure();
      term.latency = *latency;
      if (steps && placeStep) {
        auto placed = std::make_shared<std::vector<PrimitiveStep>>();
        for (const PrimitiveStep &step : *steps)
          placed->push_back(placeStep(step));
        steps = std::move(placed);
      }
      term.steps = std::move(steps);
      terms.push_back(std::move(term));
    }
    if (boundary == runs)
      break;
    const Layout &layout = plan.runs[boundary].layout;
    terms.push_back({"run", "",
                     formatLayout(layout) + " -> " + formatLayout(layout),
                     summary.runKernels[boundary]});
  }
  assert(relayout == summary.relayouts.size() &&
         "every kept relayout sits at a boundary of the plan");
  return terms;
}

FailureOr<SmallVector<Layout>> everyLayout(const FlatPlanUnit &unit,
                                           size_t maxReplicated) {
  size_t numPositions = unit.getNumPositions();
  size_t numMaskDigits = unit.maskDigits.size();
  // Per number of replicated mask digits r: C(m, r) choices of them, times
  // the injective layouts of the other m - r on the n positions.
  size_t count = 0;
  for (size_t replicated = 0;
       replicated <= std::min(maxReplicated, numMaskDigits) &&
       count <= kMaxLayouts;
       ++replicated) {
    size_t layouts = 1;
    for (size_t chosen = 0; chosen < replicated; ++chosen)
      layouts = layouts * (numMaskDigits - chosen) / (chosen + 1);
    for (size_t digit = 0;
         digit < numMaskDigits - replicated && layouts <= kMaxLayouts; ++digit)
      layouts *= numPositions > digit ? numPositions - digit : 0;
    count += layouts;
  }
  if (count > kMaxLayouts)
    return unit.op->emitError() << "the unit has more than " << kMaxLayouts
                                << (maxReplicated == 0 ? " injective" : "")
                                << " layouts: give `layouts`";

  SmallVector<Layout> layouts;
  Layout layout;
  std::function<void()> extend = [&] {
    if (layout.size() == numMaskDigits) {
      layouts.push_back(layout);
      return;
    }
    if (replicatedCount(layout) < maxReplicated) {
      layout.push_back(std::nullopt);
      extend();
      layout.pop_back();
    }
    for (Position position = 0; position < numPositions; ++position) {
      if (llvm::is_contained(layout, position))
        continue;
      layout.push_back(position);
      extend();
      layout.pop_back();
    }
  };
  extend();
  return layouts;
}

FailureOr<SmallVector<Layout>> everyInjectiveLayout(const FlatPlanUnit &unit) {
  return everyLayout(unit, /*maxReplicated=*/0);
}

PlanPeak planPeak(const FlatPlanUnit &unit, const FlatPlan &plan) {
  PlanPeak peak;
  for (const FlatPlan::Run &run : plan.runs) {
    peak.replication = std::max(peak.replication, replicatedCount(run.layout));
    peak.bytes = std::max(peak.bytes, layoutBytes(unit, run.layout));
  }
  return peak;
}

FailureOr<Solution> solvePath(const FlatPlanUnit &unit,
                              ArrayRef<Layout> alphabet, PathPricing &pricing,
                              const PathBudget &budget, PathPrune prune,
                              TableReuse tableReuse) {
  FailureOr<PathTables> tables =
      PathTables::build(unit, alphabet, budget, pricing, tableReuse);
  if (failed(tables))
    return failure();
  return solvePath(unit, *tables, pricing, prune);
}

namespace {

// The cheapest change found into one relaid state: the least (consumed price
// at the previous layout plus the change, previous layout), lexicographically.
struct ChangeInto {
  double cost = kInfinity;
  size_t previous = 0;
  // The entries of ChangeStep's previous order the search reached before it
  // stopped.
  size_t visited = 0;

  void offer(size_t from, double reached) {
    if (std::make_pair(reached, from) < std::make_pair(cost, previous)) {
      cost = reached;
      previous = from;
    }
  }
};

// solvePath's changes into the relaid states of one lattice point, from the
// layouts consumed there. Both searches return the same ChangeInto, the least
// (consumed price plus change, previous layout) over every previous layout.
// They differ only in which changes they price, each counted in `priced`:
// everyPrevious visits previous layouts by rising consumed price, then index;
// bounded first offers staying and slicing, then visits the rest in that
// order.
class ChangeStep {
public:
  // `changePrices`, when not empty, holds the solve's change prices by
  // (previous, target) layout index, NaN where not yet priced, and is filled
  // as changes are priced.
  ChangeStep(const FlatPlanUnit &unit, const PathTables &tables,
             ArrayRef<double> consumed, PathPricing &pricing,
             UnitChangePatterns &patterns, MutableArrayRef<double> changePrices)
      : unit(unit), tables(tables), consumed(consumed), pricing(pricing),
        patterns(patterns), changePrices(changePrices),
        floor(minimumMovePrice(pricing.query.getMeshParams())),
        previousOrder(llvm::to_vector(llvm::seq<size_t>(0, consumed.size()))) {
    llvm::sort(previousOrder, [&](size_t first, size_t second) {
      return std::make_pair(consumed[first], first) <
             std::make_pair(consumed[second], second);
    });
  }

  // PathPrune::Off. A change costs at least 0, so once a previous layout's
  // consumed price alone doesn't beat the best found so far, no later one
  // does. Changes cost far more than consumed prices differ, so in practice
  // this prices every layout consumed more cheaply than the target.
  FailureOr<ChangeInto> everyPrevious(size_t target, size_t &priced) {
    ChangeInto into;
    for (; into.visited < previousOrder.size(); ++into.visited) {
      size_t previous = previousOrder[into.visited];
      double reached = consumed[previous];
      if (std::isinf(reached) || std::make_pair(reached, previous) >=
                                     std::make_pair(into.cost, into.previous))
        break;
      FailureOr<double> changed = change(previous, target, priced);
      if (failed(changed))
        return failure();
      into.offer(previous, reached + *changed);
    }
    return into;
  }

  // PathPrune::On. Only staying and slicing may cost less than the floor
  // (minimumMovePrice), so they are offered first, whatever their consumed
  // prices. Every other change costs at least the floor, so the search stops
  // at the first previous layout whose consumed price plus the floor exceeds
  // the best found: it and every later one cost more. The stop is strict, so
  // a previous layout that could tie is still priced and the lower index
  // still wins.
  FailureOr<ChangeInto> bounded(size_t target, size_t &priced) {
    ChangeInto into;
    if (!std::isinf(consumed[target]))
      into.offer(target, consumed[target]);
    for (size_t source : tables.sliceSources[target]) {
      if (std::isinf(consumed[source]))
        continue;
      FailureOr<double> changed = change(source, target, priced);
      if (failed(changed))
        return failure();
      into.offer(source, consumed[source] + *changed);
    }
    for (; into.visited < previousOrder.size(); ++into.visited) {
      size_t previous = previousOrder[into.visited];
      double reached = consumed[previous];
      if (std::isinf(reached) || reached + floor > into.cost)
        break;
      if (previous == target || isSliceSource(previous, target))
        continue;
      FailureOr<double> changed = change(previous, target, priced);
      if (failed(changed))
        return failure();
      into.offer(previous, reached + *changed);
    }
    return into;
  }

  // The changes into `target` that everyPrevious priced and bounded didn't:
  // what everyPrevious visited past bounded's stop, staying and slicing aside
  // (bounded prices those regardless). With a positive floor bounded never
  // stops later than everyPrevious; with a zero floor it may, and the count is
  // then 0.
  size_t pruned(size_t target, const ChangeInto &every,
                const ChangeInto &bound) const {
    size_t count = 0;
    for (size_t index = bound.visited; index < every.visited; ++index) {
      size_t previous = previousOrder[index];
      if (previous != target && !isSliceSource(previous, target))
        ++count;
    }
    return count;
  }

private:
  // The change from `previous` to `target`, counted in `priced` when the two
  // differ (staying costs 0 and prices nothing).
  FailureOr<double> change(size_t previous, size_t target, size_t &priced) {
    if (previous == target)
      return 0.0;
    ++priced;
    double *known =
        changePrices.empty()
            ? nullptr
            : &changePrices[previous * tables.alphabet.size() + target];
    if (known && !std::isnan(*known))
      return *known;
    FailureOr<double> price = pricing.change(
        unit, tables.alphabet[previous], tables.alphabet[target], &patterns);
    assert(
        (failed(price) || *price >= floor || isSliceSource(previous, target)) &&
        "a change that moves data costs at least minimumMovePrice");
    if (known && succeeded(price))
      *known = *price;
    return price;
  }

  bool isSliceSource(size_t previous, size_t target) const {
    return llvm::is_contained(tables.sliceSources[target], previous);
  }

  const FlatPlanUnit &unit;
  const PathTables &tables;
  ArrayRef<double> consumed;
  PathPricing &pricing;
  UnitChangePatterns &patterns;
  MutableArrayRef<double> changePrices;
  double floor;
  SmallVector<size_t> previousOrder;
};

} // namespace

FailureOr<Solution> solvePath(const FlatPlanUnit &unit,
                              const PathTables &tables, PathPricing &pricing,
                              PathPrune prune) {
  ArrayRef<Layout> alphabet = tables.alphabet;
  ArrayRef<Point> points = tables.points;
  ArrayRef<LatticeMove> moves = tables.moves;
  assert(points.back() ==
             Point(unit.numPositions.begin(), unit.numPositions.end()) &&
         "the tables were built for the unit");
  if (alphabet.empty()) {
    Solution none;
    none.cost = kInfinity;
    if (prune == PathPrune::Check)
      none.changesPruned = 0;
    return none;
  }
  UnitChangePatterns patterns(unit, *pricing.forms);
  // The ends depend on links, so they are priced here at the setting.
  SmallVector<double> enter, leave;
  for (const Layout &layout : alphabet) {
    FailureOr<double> entered = pricing.enter(unit, layout, &patterns);
    FailureOr<double> left = pricing.leave(unit, layout, &patterns);
    if (failed(entered) || failed(left))
      return failure();
    enter.push_back(*entered);
    leave.push_back(*left);
  }

  // Per (point p, layout L):
  // - consumed: the cheapest way to consume up to p with the last run at L;
  // - relaid: the cheapest way to be at p held at L, ready for the next run:
  //   a consumed state plus a change, or at the zero point the contract's
  //   input relaid to L;
  // - runFrom, changeFrom: the back-pointers, the point the last run to
  //   (p, L) started from and the layout the change to (p, L) came from.
  size_t numLayouts = alphabet.size();
  size_t full = points.size() - 1;
  auto table = [&](auto value) {
    return SmallVector<SmallVector<decltype(value)>>(
        points.size(), SmallVector<decltype(value)>(numLayouts, value));
  };
  auto consumed = table(kInfinity), relaid = table(kInfinity);
  auto runFrom = table(size_t(0)), changeFrom = table(size_t(0));
  SmallVector<SmallVector<size_t>> movesFrom(points.size());
  for (auto [index, move] : llvm::enumerate(moves))
    movesFrom[move.from].push_back(index);

  // Any order in which a point follows those it grows from would do.
  SmallVector<size_t> order = llvm::to_vector(llvm::seq<size_t>(0, full + 1));
  llvm::stable_sort(order, [&](size_t first, size_t second) {
    auto total = [&](size_t point) {
      return std::accumulate(points[point].begin(), points[point].end(),
                             size_t(0));
    };
    return total(first) < total(second);
  });
  size_t changesPriced = 0, changesPruned = 0;
  // A change is looked up at every point where its target is relaid. Its
  // price is kept per solve by layout index, for alphabets of up to
  // kMaxDenseChangeLayouts layouts, since the pricing's memo key (a pattern
  // or both tensors) costs more to build than an index.
  SmallVector<double> changePrices;
  if (numLayouts <= kMaxDenseChangeLayouts)
    changePrices.assign(numLayouts * numLayouts,
                        std::numeric_limits<double>::quiet_NaN());
  // No run leaves the full point, so its relaid states are never read.
  for (size_t point : llvm::make_filter_range(
           order, [&](size_t point) { return point != full; })) {
    if (point == 0) {
      relaid[point] = enter;
    } else {
      // Either search gives each relaid state's least (cost, previous layout)
      // (ChangeStep).
      ChangeStep step(unit, tables, consumed[point], pricing, patterns,
                      changePrices);
      for (size_t layout = 0; layout < numLayouts; ++layout) {
        FailureOr<ChangeInto> into =
            prune == PathPrune::Off ? step.everyPrevious(layout, changesPriced)
                                    : step.bounded(layout, changesPriced);
        if (failed(into))
          return failure();
        if (prune == PathPrune::Check) {
          size_t unprunedPriced = 0;
          FailureOr<ChangeInto> every =
              step.everyPrevious(layout, unprunedPriced);
          if (failed(every))
            return failure();
          // Reached only through a change dearer than its floor claims (opt;
          // dbg asserts first) or a bug in bounded.
          if (every->cost != into->cost || every->previous != into->previous)
            return unit.op->emitError()
                   << "prune check: the change into "
                   << formatLayout(alphabet[layout]) << " at point "
                   << formatPoint(points[point]) << " is from "
                   << formatLayout(alphabet[into->previous]) << " at "
                   << llvm::formatv("{0:f6}", into->cost) << " pruned but from "
                   << formatLayout(alphabet[every->previous]) << " at "
                   << llvm::formatv("{0:f6}", every->cost) << " unpruned";
          changesPruned += step.pruned(layout, *every, *into);
        }
        relaid[point][layout] = into->cost;
        changeFrom[point][layout] = into->previous;
      }
    }
    for (size_t index : movesFrom[point]) {
      size_t to = moves[index].to;
      for (size_t layout = 0; layout < numLayouts; ++layout) {
        double cost = relaid[point][layout] + tables.runs[index][layout];
        if (cost < consumed[to][layout]) {
          consumed[to][layout] = cost;
          runFrom[to][layout] = point;
        }
      }
    }
  }

  Solution solution;
  solution.states = points.size() * numLayouts;
  solution.changesPriced = changesPriced;
  if (prune == PathPrune::Check)
    solution.changesPruned = changesPruned;
  solution.cost = kInfinity;
  size_t last = 0;
  for (size_t layout = 0; layout < numLayouts; ++layout) {
    double cost = consumed[full][layout] + leave[layout];
    if (cost < solution.cost) {
      solution.cost = cost;
      last = layout;
    }
  }
  if (std::isinf(solution.cost))
    return solution;

  for (size_t point = full, layout = last;;) {
    solution.plan.runs.push_back({points[point], alphabet[layout]});
    size_t from = runFrom[point][layout];
    if (from == 0)
      break;
    layout = changeFrom[from][layout];
    point = from;
  }
  std::reverse(solution.plan.runs.begin(), solution.plan.runs.end());
  PlanPeak peak = planPeak(unit, solution.plan);
  solution.peakReplication = peak.replication;
  solution.peakBytes = peak.bytes;

  // The re-price: the winner placed as a plan and priced term by term, by
  // routes independent of the tables (lowerTerm on the placed terms, and the
  // plan's own relayout tensors).
  FailureOr<PlacedFlatPlan> placed = materializeFlatPlan(unit, solution.plan);
  if (failed(placed))
    return failure();
  FailureOr<FlatPlanPrice> price = priceFlatPlan(pricing.query, *placed);
  if (failed(price))
    return failure();
  if (!pricesAgree(solution.cost, price->total))
    return unit.op->emitError()
           << "the solved flat plan " << formatPlan(solution.plan) << " costs "
           << llvm::formatv("{0:f6}", solution.cost)
           << " by the solve's tables but "
           << llvm::formatv("{0:f6}", price->total) << " term by term";
  solution.placed = std::move(*placed);
  solution.price = std::move(*price);
  return solution;
}

FailureOr<BruteForce> bruteForcePaths(const FlatPlanUnit &unit,
                                      ArrayRef<Layout> givenAlphabet,
                                      PathPricing &pricing,
                                      const PathBudget &budget) {
  SmallVector<Layout> alphabet = canonicalAlphabet(unit, givenAlphabet, budget);
  SmallVector<Point> points = latticePoints(unit);
  SmallVector<LatticeMove> moves = latticeMoves(unit, points);
  size_t full = points.size() - 1;
  SmallVector<SmallVector<std::pair<size_t, SmallVector<size_t>>>> legalFrom(
      points.size());
  for (const LatticeMove &move : moves) {
    SmallVector<size_t> legal;
    for (auto [index, layout] : llvm::enumerate(alphabet))
      if (!holdsAny(layout, move.positions))
        legal.push_back(index);
    legalFrom[move.from].push_back({move.to, std::move(legal)});
  }

  // Plans from each point to the full point, saturating above the cap. Moves
  // go to higher indices, so the counts fill from the full point down.
  SmallVector<size_t> count(points.size(), 0);
  count[full] = 1;
  for (size_t point = full; point-- > 0;)
    for (const auto &[to, legal] : legalFrom[point])
      count[point] = std::min(kMaxBruteForcePlans + 1,
                              count[point] + legal.size() * count[to]);
  if (count[0] > kMaxBruteForcePlans)
    return unit.op->emitError()
           << "brute force over more than " << kMaxBruteForcePlans
           << " flat plans: give a smaller `layouts`";

  BruteForce result;
  result.minimum = kInfinity;
  FlatPlan plan;
  std::function<LogicalResult(size_t)> extend =
      [&](size_t point) -> LogicalResult {
    if (point == full) {
      FailureOr<PlacedFlatPlan> placed = materializeFlatPlan(unit, plan);
      if (failed(placed))
        return failure();
      FailureOr<FlatPlanPrice> price = priceFlatPlan(pricing.query, *placed);
      if (failed(price))
        return failure();
      ++result.plans;
      result.minimum = std::min(result.minimum, price->total);
      return success();
    }
    for (const auto &[to, legal] : legalFrom[point])
      for (size_t layout : legal) {
        plan.runs.push_back({points[to], alphabet[layout]});
        if (failed(extend(to)))
          return failure();
        plan.runs.pop_back();
      }
    return success();
  };
  if (failed(extend(0)))
    return failure();
  return result;
}

SmallVector<Layout> oneDigitChanges(ArrayRef<Layout> layouts,
                                    size_t numPositions) {
  SmallVector<std::optional<Position>> targets{std::nullopt};
  for (Position position = 0; position < numPositions; ++position)
    targets.push_back(position);
  SmallVector<Layout> changes;
  for (const Layout &layout : layouts)
    for (size_t digit = 0; digit < layout.size(); ++digit)
      for (std::optional<Position> target : targets) {
        if (target == layout[digit])
          continue;
        Layout &changed = changes.emplace_back(layout);
        if (target)
          std::replace(changed.begin(), changed.end(), target, layout[digit]);
        changed[digit] = target;
      }
  return changes;
}

FailureOr<Widened> widenPath(const FlatPlanUnit &unit,
                             ArrayRef<Layout> givenAlphabet,
                             PathPricing &pricing, const PathBudget &budget,
                             size_t rounds, std::optional<Solution> first,
                             PathPrune prune, TableReuse tables) {
  SmallVector<Layout> alphabet = canonicalAlphabet(unit, givenAlphabet, budget);
  if (!first) {
    FailureOr<Solution> solved =
        solvePath(unit, alphabet, pricing, budget, prune, tables);
    if (failed(solved))
      return failure();
    first = std::move(*solved);
  }
  Widened widened;
  widened.firstCost = first->cost;
  widened.layouts = alphabet.size();
  widened.solution = std::move(*first);
  Solution &best = widened.solution;
  while (widened.rounds < rounds && !best.plan.runs.empty()) {
    SmallVector<Layout> incumbent = llvm::to_vector(llvm::map_range(
        best.plan.runs, [](const FlatPlan::Run &run) { return run.layout; }));
    llvm::append_range(alphabet,
                       oneDigitChanges(incumbent, unit.getNumPositions()));
    alphabet = canonicalAlphabet(unit, alphabet, budget);
    [[maybe_unused]] auto start = std::chrono::steady_clock::now();
    FailureOr<Solution> trial =
        solvePath(unit, alphabet, pricing, budget, prune, tables);
    if (failed(trial))
      return failure();
    ++widened.rounds;
    widened.layouts = alphabet.size();
    LLVM_DEBUG(llvm::dbgs() << "path solver: widening round " << widened.rounds
                            << " over " << alphabet.size() << " layouts in "
                            << std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count()
                            << " s\n");
    bool agrees = pricesAgree(trial->cost, best.cost);
    if (trial->cost > best.cost && !agrees)
      return unit.op->emitError()
             << "widening round " << widened.rounds << " over "
             << alphabet.size() << " layouts costs "
             << llvm::formatv("{0:f6}", trial->cost)
             << ", dearer than the incumbent's "
             << llvm::formatv("{0:f6}", best.cost)
             << " though the earlier alphabet is a subset of this round's";
    if (agrees)
      break;
    best = std::move(*trial);
  }
  return widened;
}

} // namespace mlir::enzyme::distributed::lns
