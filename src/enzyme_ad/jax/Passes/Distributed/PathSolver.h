#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H

#include "src/enzyme_ad/jax/Dialect/Distributed/FlatPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/KernelCostQuery.h"
#include "src/enzyme_ad/jax/Passes/Distributed/TermPricer.h"

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mlir::enzyme::distributed::lns {

// A placed flat plan's price, term by term as planUnit prices a plan, with
// its end relayouts. Nanoseconds.
struct FlatPlanPrice {
  // Per term of the plan, in IR order (KernelCostQuery::priceTerms).
  std::vector<CostCache::UnitEntry::Term> terms;
  // Per run, its dft and twiddles; per change between runs, its relayout.
  SmallVector<double> runs;
  SmallVector<double> changes;
  // The relayouts from the contract's input to the first run's layout and
  // from the last run's layout to the contract's output.
  double enter = 0;
  double leave = 0;
  // The terms and both ends.
  double total = 0;
};

// Prices `placed`: its terms through priceTerms, its ends through
// priceRelayout on the contract's tensors. Fails with errors emitted at the
// unit's op.
FailureOr<FlatPlanPrice> priceFlatPlan(KernelCostQuery &query,
                                       const PlacedFlatPlan &placed);

// Whether two prices of one plan agree: within 1e-6 relative, absolute below
// 1 ns. Two infinite prices agree.
bool pricesAgree(double first, double second);

// `3:4,5;6:1,0`: each run's end point, then its layout, `-` for a mask digit
// holding none. The print passes' `plan` option and ManifestUnits'
// `flat-plan` take this form.
std::string formatPlan(const FlatPlan &plan);

// The plan `text` in formatPlan's form, so parsePlan(formatPlan(p)) is p.
// Fails, without a diagnostic, on text not of that form; whether the plan
// fits a unit is materializeFlatPlan's check.
FailureOr<FlatPlan> parsePlan(StringRef text);

// formatPlan's form in words, for errors about text parsePlan refuses.
inline constexpr llvm::StringLiteral kPlanFormHint =
    "runs `<point>:<layout>` separated by `;`, a point's counts joined by `.` "
    "and a layout's entries by `,`, each a position or `-`";

// The layout of `text`, its entries separated by `,`: an unsigned integer for
// a held position, `-` for a replicated mask digit. An empty layout for an
// empty `text`.
FailureOr<Layout> parseLayout(StringRef text);

// A relayout's key without the positions it moves, or which digits of a
// physical axis move them: the path solver's changes, enters and leaves of one
// context share a form and a price per pattern.
//
// Within a FlatPlanUnit a relayout's price depends only on which mask digits
// change and how (a position moves to another mask digit's, goes to nothing,
// comes from nothing, or stays), up to swapping mask digits of one physical
// axis, on the payload, element type and term mesh, and on the holdings no
// change touches, never on which positions the mask digits hold:
// - getFlatPlanUnit refuses odd primes, so every position and mesh digit has
//   extent 2 and a change's normal form has no indivisible pieces;
// - the decomposer prices only mesh atoms and payload (CollectiveDecomposer.h,
//   D2 and D3), and every footprint reads only a step's mesh atoms, payload
//   and the mesh parameters;
// - relabelling positions alike on both layouts keeps every mesh atom's roles
//   and the payload, so two forms of one pattern differ only in the labels of
//   their tile atoms, which no price reads;
// - swapping two mask digits of one physical axis alike on both layouts only
//   moves roles between mesh atoms of that axis, of equal extent, and a
//   footprint doesn't read which atoms of an axis a step uses (N1,
//   CollectiveCost.h), so the two forms price alike, though their steps may
//   be other chains of equal cost (UnitChangePatterns::of).
// The claim breaks if a unit admits digits of mixed extent in one transformed
// dimension, if a price model charges local layout (packing, transposes,
// contiguity), or if an axis's links stop being uniform (a ring or torus);
// the pattern would then have to keep the moved positions' places or the
// digits' order within an axis. RelayoutKey::Check compares each relayout's
// own form with its pattern's.
struct ChangePattern {
  // Everything else the relayout reads (element type, term mesh, side, that
  // side's dims, whether its contract tensor has its natural local order, the
  // holdings outside the mask and the mask's mesh digits), interned by
  // RelayoutForms::context.
  unsigned context = 0;
  // Per mask digit, `from`'s holding, then `to`'s: -1 for nothing, else the
  // position's index of first appearance across the two. The mask digits are
  // in mesh-digit order but for those of one physical axis, which are in the
  // order that gives the least labels (UnitChangePatterns::of). Indexed by
  // mesh digit, not by the unit's mask-digit order, which a frontier's
  // solving unit sets by canonical slots.
  SmallVector<int8_t, 16> labels;

  bool operator<(const ChangePattern &other) const {
    return std::tie(context, labels) < std::tie(other.context, other.labels);
  }
};

// The link-free normal forms of relayouts on one cost setup, each built once
// (KernelCostQuery::relayoutForm) and shared by every PathPricing of the setup,
// whatever its link setting. Building a form emits and normalizes scratch IR,
// most of a solve's cost; pricing it at a setting (priceForm) is not.
//
// Forms are kept two ways:
// - by full key (RelayoutKey::Off, and Check's comparisons): everything
//   relayoutForm reads besides the setup's mesh, so units of one op with
//   different contracts, such as a guide store's stand-ins, share a form
//   whenever they relay the same tensors on the same term mesh;
// - by ChangePattern (RelayoutKey::On and Check): the first relayout met with
//   a pattern supplies the form every later relayout with the pattern prices,
//   built from its own tensors, so its mesh atoms may be other digits of the
//   same axes than a later relayout's.
// A form that fails to build isn't kept. Not thread-safe.
class RelayoutForms {
public:
  // The element type and the term mesh's symbol, then the mesh digits and both
  // tensors flattened to integers (see keyOf in PathSolver.cpp).
  using Key = std::tuple<const void *, const void *, std::vector<int64_t>>;
  static Key keyOf(const TensorAssignment &from, const TensorAssignment &to,
                   const TermMesh &termMesh, Type elementType);

  // A pattern's form, and the full key and positional pattern
  // (UnitChangePatterns::positional) of the relayout it was built from.
  struct PatternForm {
    std::optional<NormalizedCollective> form;
    Key representative;
    ChangePattern representativePositional;
  };
  // Builds the relayout's tensors, (from, to): called only to build a form,
  // under RelayoutKey::Check to compare one, or with the setup's key counters
  // on to count a miss (DenseKeyCounters).
  using TensorsFn =
      llvm::function_ref<std::pair<TensorAssignment, TensorAssignment>()>;

  // The normal form of relaying `from` to `to`, none when nothing moves, built
  // by `query` (under its scratch verification) on first request. Fails with
  // errors emitted at `op`. The pointer stays valid for the forms' life.
  FailureOr<const std::optional<NormalizedCollective> *>
  form(KernelCostQuery &query, const TensorAssignment &from,
       const TensorAssignment &to, const TermMesh &termMesh, Type elementType,
       Operation *op);
  // The form of `pattern`, built from `tensors` when the pattern is new, the
  // relayout's positional pattern being `positional`. As above otherwise.
  FailureOr<const PatternForm *>
  form(KernelCostQuery &query, const ChangePattern &pattern,
       const ChangePattern &positional, TensorsFn tensors,
       const TermMesh &termMesh, Type elementType, Operation *op);

  // The interned context of `unit`'s relayouts on its input (or, with
  // `isOutput`, its output): the side, the element type, the term mesh, that
  // side's dims, whether the side's contract tensor has its natural local
  // order, every non-mask mesh digit's holding there, and the mask digits as
  // sorted mesh digits. The local order matters only to whether a relayout
  // onto the contract's own layout moves nothing (no form) or only reorders
  // local digits (a form with no steps).
  unsigned context(const FlatPlanUnit &unit, bool isOutput);

  // The forms built so far, by either key, and the patterns among them.
  size_t built() const { return forms.size() + patternForms.size(); }
  size_t patterns() const { return patternForms.size(); }

private:
  std::map<Key, std::optional<NormalizedCollective>> forms;
  std::map<ChangePattern, PatternForm> patternForms;
  std::map<Key, unsigned> contexts;
};

// The patterns of one unit's relayouts. A pattern reads of the unit, besides
// the two layouts, only its mask digits' order by mesh digit, which of them
// share a physical axis, and the side's context, so those are computed once
// here: the order and its axis runs at construction, each side's context
// (interned in `forms`) on first use. A solve or a ranking prices many
// relayouts of one unit and keeps one of these for all of them. Valid while
// the unit and `forms` live.
class UnitChangePatterns {
public:
  UnitChangePatterns(const FlatPlanUnit &unit, RelayoutForms &forms);

  // The pattern of relaying the unit's input (or, with `isOutput`, its output)
  // from `from` to `to`, layouts over its mask digits: the least labels over
  // every order of each physical axis's mask digits, so relayouts that differ
  // by swapping mask digits of one axis alike on both layouts share it.
  ChangePattern of(bool isOutput, const Layout &from, const Layout &to);
  // As `of`, with the mask digits in mesh-digit order: relayouts share it
  // only up to relabelling positions, and their forms then plan the same
  // steps, not just the same price.
  ChangePattern positional(bool isOutput, const Layout &from, const Layout &to);
  // The pattern `of` gives for the relayout whose positional pattern is
  // `positional`.
  ChangePattern canonical(const ChangePattern &positional);

  const FlatPlanUnit &getUnit() const { return unit; }

private:
  const FlatPlanUnit &unit;
  RelayoutForms &forms;
  // The unit's mask digits (indices into its layouts) in mesh-digit order.
  SmallVector<size_t, 8> meshDigitOrder;
  // The runs of `meshDigitOrder` of two or more mask digits on one physical
  // axis, as (first, end) indices; none above kMaxSameAxisDigits mask digits
  // (PathSolver.cpp). A term mesh lists an axis's digits together, so each
  // axis with two or more mask digits is one run.
  SmallVector<std::pair<size_t, size_t>, 4> axisRuns;
  // Per side, input then output.
  std::array<std::optional<unsigned>, 2> contexts;
  // The canonical patterns met, by positional pattern.
  std::map<ChangePattern, ChangePattern> canonicalOf;
};

class RunColumnCache;

// What a solve prices with, on one cost setup at one set of mesh cost
// parameters (its link setting):
// - run prices: each dft and twiddle term through the setup's TermPricer, by
//   its key, at the assignment the run's layout gives it, keyed as `termKey`
//   says (TermPricer::price lists its memos), and whole runs in `runColumns`.
//   Kernel prices don't depend on links, so every setting shares both;
// - changes and ends: each relayout's normal form from `forms`, which settings
//   of one setup may share, priced at the setting by priceForm and memoized
//   here, both keyed as `relayoutKey` says, so repeated solves re-read them.
//   This is the price priceRelayout gives at the setting;
// - the re-price of the winner: priceFlatPlan through the query.
//
// A change from L1 to L2 is the input's relayout (L1, L2), an enter to L the
// input's (lin, L) and a leave from L the output's (L, lout), so under
// RelayoutKey::On an enter shares its pattern with a change between the same
// layouts.
struct PathPricing {
  // At the mesh's own cost parameters.
  explicit PathPricing(const CostSetup &setup,
                       RelayoutKey relayoutKey = RelayoutKey::On,
                       TermKey termKey = TermKey::On);
  // At `params`, one entry per physical axis of the setup's mesh, with
  // `termPricer` the setup's, or getTermPricer's when null. A PathPricing
  // made inside SetupStates::getOrCreate must be given it: getTermPricer
  // takes the same lock. `forms` and `runColumns` are shared with other
  // pricings of the setup; null gives the pricing its own.
  PathPricing(const CostSetup &setup, const MeshCostParams &params,
              std::shared_ptr<TermPricer> termPricer = nullptr,
              std::shared_ptr<RelayoutForms> forms = nullptr,
              std::shared_ptr<RunColumnCache> runColumns = nullptr,
              RelayoutKey relayoutKey = RelayoutKey::On,
              TermKey termKey = TermKey::On);

  // The relayout of `unit`'s input held at `from` to it held at `to`, 0 when
  // they are equal. `patterns`, when given, is the unit's over this pricing's
  // `forms`; without it each call computes the pattern afresh.
  FailureOr<double> change(const FlatPlanUnit &unit, const Layout &from,
                           const Layout &to,
                           UnitChangePatterns *patterns = nullptr);
  // The relayouts from the contract's input to `layout`, and from `layout` to
  // the contract's output. `patterns` as for `change`.
  FailureOr<double> enter(const FlatPlanUnit &unit, const Layout &layout,
                          UnitChangePatterns *patterns = nullptr);
  FailureOr<double> leave(const FlatPlanUnit &unit, const Layout &layout,
                          UnitChangePatterns *patterns = nullptr);

  // The normal forms of the relayouts change, enter and leave price, from
  // `forms`: none when nothing moves, as between equal layouts. Under
  // RelayoutKey::On and Check a form is its pattern's when the relayout the
  // pattern's form was built from differs from this one by a relabelling of
  // positions alone, so its mesh atoms and steps are this relayout's; else it
  // is this relayout's own, by full key, since a same-axis swap would
  // misplace a plan's steps. Under RelayoutKey::Check the relayout's price by
  // its pattern is checked first. The pointer stays valid for the forms'
  // life.
  using Form = const std::optional<NormalizedCollective> *;
  FailureOr<Form> changeForm(const FlatPlanUnit &unit, const Layout &from,
                             const Layout &to);
  FailureOr<Form> enterForm(const FlatPlanUnit &unit, const Layout &layout);
  FailureOr<Form> leaveForm(const FlatPlanUnit &unit, const Layout &layout);

  // The relayouts priced at this pricing's setting so far, one per key, and
  // under RelayoutKey::Check the (pattern, full key) pairs found to agree.
  size_t priced() const { return relayouts.size() + patternPrices.size(); }
  size_t checked() const { return checkedPairs.size(); }

  std::shared_ptr<TermPricer> termPricer;
  std::shared_ptr<RelayoutForms> forms;
  std::shared_ptr<RunColumnCache> runColumns;
  KernelCostQuery query;
  RelayoutKey relayoutKey;
  TermKey termKey;

private:
  // The price at this pricing's setting, memoized, and the normal form from
  // `forms`, of relaying `unit`'s input (or, with `isOutput`, its output) from
  // `from` to `to`, layouts over its mask digits whose tensors are `tensors`.
  // `patterns` as for `change`.
  FailureOr<double> relayout(const FlatPlanUnit &unit, bool isOutput,
                             const Layout &from, const Layout &to,
                             RelayoutForms::TensorsFn tensors,
                             UnitChangePatterns *patterns = nullptr);
  FailureOr<Form> form(const FlatPlanUnit &unit, bool isOutput,
                       const Layout &from, const Layout &to,
                       RelayoutForms::TensorsFn tensors);
  // RelayoutKey::Off's price, by the full key of `from` and `to`.
  FailureOr<double> priceByFullKey(const FlatPlanUnit &unit,
                                   const TensorAssignment &from,
                                   const TensorAssignment &to);
  // Counts a relayout price miss of `unit`'s tensors `from` and `to`, priced
  // at `price` at this pricing's setting, in the setup's DenseKeyCounters,
  // which are on. `pattern` is the miss's ChangePattern, null under
  // RelayoutKey::Off.
  void countRelayoutMiss(const FlatPlanUnit &unit, const TensorAssignment &from,
                         const TensorAssignment &to, double price,
                         const ChangePattern *pattern);
  // RelayoutKey::Check: fails, with an error at the unit's op, when the full
  // key of `tensors` prices differently from `patternForm`, the form of
  // `pattern`, whose price at this setting is `price`, or only one of the two
  // moves nothing. Their steps are compared too where the relayout's
  // positional pattern is the representative's (a same-axis swap may plan
  // other steps of equal cost, see UnitChangePatterns::of). A full key
  // found to agree with this pattern's form before, or the pattern's own
  // representative, isn't compared again. A difference is one of the setup's
  // pricing faults (TermPricer::pricingFaults).
  LogicalResult
  checkPattern(const FlatPlanUnit &unit, bool isOutput, const Layout &from,
               const Layout &to, RelayoutForms::TensorsFn tensors,
               const ChangePattern &pattern, const ChangePattern &positional,
               const RelayoutForms::PatternForm &patternForm, double price);

  std::map<RelayoutForms::Key, double> relayouts;
  std::map<ChangePattern, double> patternPrices;
  std::set<std::pair<ChangePattern, RelayoutForms::Key>> checkedPairs;
};

struct RunProbe;

// A run from lattice point `from` to point `to`, by index into the unit's
// lattice, and the positions it consumes.
struct LatticeMove {
  size_t from, to;
  SmallVector<Position> positions;
};

// The run prices of every unit sharing one run key, kept by layout: per layout
// a column of one price per lattice move, +inf where the layout holds a
// position the move consumes, each priced on first request. Kernel prices are
// link-free, so every table, widening round and alphabet ranking of a setup
// reads one RunColumns per run key (RunColumnCache).
//
// Why units of one run key share prices: a run's price is its terms laid out by
// layOutRun on the probe derivation of its move, and that reads of the unit
// only its key, axes and lattice, its batch's extents (the key peels its
// batch, so one key serves every batch size), its term mesh, its batch's
// holding (the non-mask holdings of the contract's input) and which mesh
// digits are mask digits. It never reads the contract's ends, lin and lout:
// those are relayouts outside the derivation. So a layout putting the same
// positions on the same mesh digits prices alike on every unit of the key.
//
// Layouts are kept in mesh-digit order: entry k is the k-th mask digit by mesh
// digit index. A unit whose mask digits are in another order (a frontier's
// solving unit orders them by canonical slots) has its layouts translated on
// the way in. Probes are built once per move, on the first unit to ask with
// its mask digits sorted; each price is laid out on the asking unit, which
// supplies the op and term mesh, so no unit is kept.
//
// Not thread-safe.
class RunColumns {
public:
  explicit RunColumns(const FlatPlanUnit &unit);
  ~RunColumns();

  // The lattice of every unit of the key (as PathTables holds it).
  ArrayRef<Point> getPoints() const { return points; }
  ArrayRef<LatticeMove> getMoves() const { return moves; }
  // The index into getMoves of the move from point `from` to point `to`.
  size_t moveIndex(const Point &from, const Point &to) const;

  // `unit`'s run prices at `layout`, over the unit's own mask digits: every
  // move's, or only `move`'s, the other entries then possibly NaN until
  // asked. `unit` is of this run key. Takes the context's DerivationCache, so
  // the caller must not hold it. Fails, with an error at the unit's op, when
  // a run can't be priced. The column stays valid for the columns' life.
  FailureOr<ArrayRef<double>> column(const FlatPlanUnit &unit,
                                     const Layout &layout, PathPricing &pricing,
                                     std::optional<size_t> move = std::nullopt);
  // The term assignments of `unit`'s run of `move` at `layout`, as `column`
  // lays them out to price them. TableReuse::Check compares them with the
  // unit's own, which guards the translation and the probe: a run laid out on
  // the wrong mesh digits can price alike, since a kernel's price follows its
  // local tile, which only the positions held decide. It lays the asking
  // unit's run out again, not the request that priced a cached entry, so a
  // gap in the run key shows only through check's price comparison. The
  // move's probe is built. Fails, with an error at the unit's op, as
  // layOutRun.
  FailureOr<std::vector<TermAssignment>>
  layOut(const FlatPlanUnit &unit, const Layout &layout, size_t move) const;

  // Requests (a whole column, or one entry of one) that priced at least one
  // entry, and those answered from earlier prices alone; probes built.
  size_t columnsPriced = 0;
  size_t columnsReused = 0;
  size_t probesBuilt = 0;

private:
  SmallVector<Point> points;
  SmallVector<LatticeMove> moves;
  // Per dimension, the step between points one position apart in it.
  SmallVector<size_t> pointStrides;
  // Per move, its probe, built on first request.
  std::vector<std::unique_ptr<RunProbe>> probes;
  std::map<Layout, SmallVector<double>> columns;
};

// The RunColumns of one cost setup, by run key: what a run's price reads of a
// unit besides its layout (see RunColumns). Not thread-safe.
class RunColumnCache {
public:
  RunColumns &of(const FlatPlanUnit &unit);

  // The run keys met, and the RunColumns counters summed over them.
  struct Counts {
    size_t runKeys = 0;
    size_t columnsPriced = 0;
    size_t columnsReused = 0;
    size_t probesBuilt = 0;
  };
  Counts counts() const;

private:
  // The term mesh's symbol, then the rest flattened to integers (keyOf in
  // PathSolver.cpp).
  using Key = std::pair<const void *, std::vector<int64_t>>;
  static Key keyOf(const FlatPlanUnit &unit);

  std::map<Key, std::unique_ptr<RunColumns>> byKey;
};

// Prices flat plans over one unit as solvePath's tables do: each run on a
// probe derivation of its from and to points (built on first use and kept),
// its terms through the pricing's TermPricer; the changes and both ends
// through the pricing's relayout memo. A plan's price agrees with
// priceFlatPlan's of the materialized plan wherever solvePath's re-price
// holds, without materializing it, so many placements of one plan are cheap
// to compare.
//
// Run prices come from the pricing's RunColumns, or under TableReuse::Off
// from the pricer's own probes; under TableReuse::Check from both, compared.
class FlatPlanPricer {
public:
  FlatPlanPricer(const FlatPlanUnit &unit, PathPricing &pricing,
                 TableReuse tables = TableReuse::On);
  ~FlatPlanPricer();

  // `plan`'s runs, the changes between them and its two end relayouts.
  // `plan` is legal over the unit (as materializeFlatPlan takes it). Fails,
  // with an error at the unit's op, when a price can't be computed.
  //
  // Takes the context's DerivationCache, so the caller must not hold it.
  FailureOr<double> price(const FlatPlan &plan);
  // Per run of `plan`, its dft and twiddles. As `price`.
  FailureOr<SmallVector<double>> runPrices(const FlatPlan &plan);

private:
  // Per run of `plan`, priced on the pricer's own probes.
  FailureOr<SmallVector<double>> ownRunPrices(const FlatPlan &plan);

  const FlatPlanUnit &unit;
  PathPricing &pricing;
  TableReuse tables;
  // The unit's run key's columns; null under TableReuse::Off.
  RunColumns *columns = nullptr;
  // The relayout patterns of every plan this pricer prices.
  UnitChangePatterns patterns;
  std::map<std::pair<Point, Point>, std::unique_ptr<RunProbe>> probes;
};

// A flat plan's price split into what doesn't depend on links and what does:
// per run its dft and twiddles, and the link-free normal forms of its enter,
// changes and leave. Its price at any links is its kernels plus each relayout
// priced there (priceForm), so a plan is priced at many link settings with
// no solve.
struct PlanSummary {
  // Per run, and their sum.
  SmallVector<double> runKernels;
  double kernels = 0;
  // The enter, changes and leave in that order, on the summarized unit's
  // physical axes; relayouts that move nothing are left out.
  std::vector<NormalizedCollective> relayouts;
  // Per kept relayout, where it sits among the runs: 0 for the enter, i for
  // the change before run i, the number of runs for the leave.
  SmallVector<size_t> relayoutBoundary;
};

// The summary of `plan`, legal over `unit`, with `runKernels` its runs'
// prices (from solvePath's tables or FlatPlanPricer::runPrices) and its
// relayouts' forms from `pricing`'s forms. Fails, with an error at the unit's
// op, when a form can't be built.
FailureOr<PlanSummary> planSummary(const FlatPlanUnit &unit,
                                   const FlatPlan &plan,
                                   SmallVector<double> runKernels,
                                   PathPricing &pricing);

// The terms of `plan`, over `unit`, from its `summary`, in plan order: per
// run a `run` term at its kernel time, and per kept relayout, at its
// boundary, a `relayout` term with its form priced at `params` with steps
// (priceForm). `placeStep`, when given, moves each step from the axes the
// summary's forms are on onto `unit`'s; without it they are `unit`'s own.
// Fails, with an error at the unit's op, when a relayout can't be planned.
FailureOr<std::vector<CostCache::UnitEntry::Term>> summaryTerms(
    const FlatPlanUnit &unit, const FlatPlan &plan, const PlanSummary &summary,
    const MeshCostParams &params,
    llvm::function_ref<PrimitiveStep(const PrimitiveStep &)> placeStep =
        nullptr);

// Every layout of `unit` replicating at most `maxReplicated` mask digits:
// each other mask digit on a distinct position, in lexicographic order
// (replicated first). An empty mask has one layout, the empty one. Fails,
// with an error at the unit's op, above 4096 layouts.
FailureOr<SmallVector<Layout>> everyLayout(const FlatPlanUnit &unit,
                                           size_t maxReplicated);
// everyLayout without replication.
FailureOr<SmallVector<Layout>> everyInjectiveLayout(const FlatPlanUnit &unit);

// The memory a solve may use, as limits on the layouts of its alphabet; unset
// is no limit. The ends are the contract's and never limited.
struct PathBudget {
  // Bytes one device holds at a layout (layoutBytes).
  std::optional<int64_t> maxBytes;
  // Mask digits a layout replicates (replicatedCount).
  std::optional<size_t> maxReplicated;
};

// The most mask digits replicated and bytes held by `plan`'s runs, its ends
// excluded: they belong to the contract.
struct PlanPeak {
  size_t replication = 0;
  int64_t bytes = 0;
};
PlanPeak planPeak(const FlatPlanUnit &unit, const FlatPlan &plan);

// The cheapest flat plan over an alphabet.
struct Solution {
  // No runs, an infinite cost and no placed plan when no flat plan over the
  // alphabet is legal.
  FlatPlan plan;
  double cost = 0;
  // The DP's (lattice point, layout) states, over the layouts the budget
  // keeps.
  size_t states = 0;
  // The plan's planPeak; 0 with no plan.
  size_t peakReplication = 0;
  int64_t peakBytes = 0;
  // The DP's change lookups between distinct layouts, relayout memo hits
  // included, and under PathPrune::Check the lookups PathPrune::Off makes that
  // PathPrune::On skips.
  size_t changesPriced = 0;
  std::optional<size_t> changesPruned;
  // The plan materialized, and priced term by term, which agrees with `cost`.
  std::optional<PlacedFlatPlan> placed;
  std::optional<FlatPlanPrice> price;
};

// What a solve of one unit over one alphabet within one budget reads that
// doesn't depend on links, built once and solved from at any link setting.
struct PathTables {
  // The layouts of the given alphabet within the budget, sorted and
  // deduplicated: a solve never visits an over-budget layout and depends on
  // the alphabet as a set.
  SmallVector<Layout> alphabet;
  // The unit's lattice points in mixed radix, dimension 0 most significant
  // (the zero point first, the full point last, and a point's index above
  // that of every point it grows from), and every move between them.
  SmallVector<Point> points;
  SmallVector<LatticeMove> moves;
  // Per move, its run's dft and twiddles at each layout of `alphabet`;
  // infinite at a layout holding one of the run's positions. Empty with an
  // empty alphabet.
  SmallVector<SmallVector<double>> runs;
  // Per layout of `alphabet`, the other layouts of `alphabet` that are it with
  // some of its held mask digits holding nothing: a change from one only
  // slices, so it may cost less than minimumMovePrice.
  SmallVector<SmallVector<size_t>> sliceSources;

  // Kernel prices come from `pricing`'s TermPricer, which every setting
  // shares, and under TableReuse::On and Check from its RunColumns, so a
  // table prices only the runs no earlier table of its run key held. A table
  // is never extended: each build sorts its own alphabet and finds its own
  // slice sources. Takes the context's DerivationCache, so the caller must
  // not hold it. Fails, with an error at the unit's op, when a run can't be
  // priced, or under TableReuse::Check when the shared and own tables differ.
  static FailureOr<PathTables> build(const FlatPlanUnit &unit,
                                     ArrayRef<Layout> alphabet,
                                     const PathBudget &budget,
                                     PathPricing &pricing,
                                     TableReuse tables = TableReuse::On);
};

// The cheapest flat plan over `unit` whose every run is at a layout of
// `tables`' alphabet, priced at `pricing`'s setting. `tables` were built for
// `unit`, and `pricing` is of the setup they were built on. Otherwise as the
// overload below, which builds the tables and calls this.
FailureOr<Solution> solvePath(const FlatPlanUnit &unit,
                              const PathTables &tables, PathPricing &pricing,
                              PathPrune prune = PathPrune::On);

// The cheapest flat plan over `unit` whose every run is at a layout of
// `alphabet` within `budget`, with the relayouts from the contract's input and
// to its output. A budget that keeps no layout gives no plan.
//
// Exact dynamic programming. A state is (lattice point, layout): the positions
// consumed so far and the layout the next run starts at. A transition is one
// whole run to a later point at one layout, or a relayout between layouts at
// a point. The DP is exact because a run's price depends only on the positions
// it and the earlier runs consume and on its layout, and a relayout's price
// only on the two layouts, so the cheapest way into a state never depends on
// the path that reached it (see PathTables::build in PathSolver.cpp). The
// result depends on the alphabet as a set, with ties going to the lower layout.
// `prune` decides which changes the DP prices, and `tables` where its run
// prices come from, never the plan or cost it returns (PathPrune,
// TableReuse).
//
// Each layout of `alphabet` has one entry per mask digit, its held positions
// distinct and in range. Fails, with an error at the unit's op, when a price
// can't be computed, when the winner priced term by term disagrees with the
// DP's cost, or under PathPrune::Check when the two change steps differ.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<Solution> solvePath(const FlatPlanUnit &unit,
                              ArrayRef<Layout> alphabet, PathPricing &pricing,
                              const PathBudget &budget = {},
                              PathPrune prune = PathPrune::On,
                              TableReuse tables = TableReuse::On);

// Every layout one mask digit away from one of `layouts`: mask digit d set to
// each target other than what it holds, nothing or a position below
// `numPositions`. When another mask digit held that position, it takes what d
// held, so every result holds distinct positions. Repeats are kept; solvePath
// reads its alphabet as a set.
SmallVector<Layout> oneDigitChanges(ArrayRef<Layout> layouts,
                                    size_t numPositions);

// A solve widened round by round.
struct Widened {
  // The cheapest solve found, and the first solve's cost.
  Solution solution;
  double firstCost = 0;
  // The widening rounds solved, the one that stopped the loop included, and
  // the size of the last alphabet solved over, within the budget.
  size_t rounds = 0;
  size_t layouts = 0;
};

// solvePath over `alphabet`, then up to `rounds` widening rounds while the
// incumbent has a plan: each adds the one-digit changes of the incumbent's
// layouts to the alphabet and solves again. The budget filters the changes as
// it filters `alphabet`, so `maxReplicated = 0` widens injectively. A round
// replaces the incumbent only when cheaper beyond pricesAgree, since prices
// carry the re-price tolerance; the first round that isn't stops the loop.
//
// Each round's alphabet holds the previous one, so its solve can't be dearer:
// a round dearer beyond pricesAgree means a price depended on the alphabet,
// and fails with an error at the unit's op.
//
// Rounds share `pricing`, whose relayout memo already holds the earlier
// rounds' layout pairs and, under TableReuse::On, whose run columns hold
// their runs, so a round prices only the pairs and runs its new layouts add.
//
// `alphabet`, `prune` and `tables` are as solvePath's. A caller already holding
// solvePath's solution over `alphabet` and `budget` passes it as `first`, and
// round 0 isn't solved again. Takes the context's DerivationCache, so the
// caller must not hold it.
FailureOr<Widened> widenPath(const FlatPlanUnit &unit,
                             ArrayRef<Layout> alphabet, PathPricing &pricing,
                             const PathBudget &budget, size_t rounds,
                             std::optional<Solution> first = std::nullopt,
                             PathPrune prune = PathPrune::On,
                             TableReuse tables = TableReuse::On);

// Every legal flat plan over `unit` and `alphabet` within a budget (each run
// at a layout the budget keeps that holds none of its positions), priced term
// by term.
struct BruteForce {
  size_t plans = 0;
  // Infinite when no plan is legal.
  double minimum = 0;
};

// The minimum over every legal flat plan over `alphabet`, each materialized
// and priced by priceFlatPlan: an independent check of solvePath. Fails, with
// an error at the unit's op, above 2000 plans or when a plan can't be priced.
// `alphabet` and `budget` are as solvePath's.
//
// Takes the context's DerivationCache, so the caller must not hold it.
FailureOr<BruteForce> bruteForcePaths(const FlatPlanUnit &unit,
                                      ArrayRef<Layout> alphabet,
                                      PathPricing &pricing,
                                      const PathBudget &budget = {});

} // namespace mlir::enzyme::distributed::lns

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_PATH_SOLVER_H
