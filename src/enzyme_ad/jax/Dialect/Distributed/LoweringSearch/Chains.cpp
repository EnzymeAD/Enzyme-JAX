#include "src/enzyme_ad/jax/Dialect/Distributed/LoweringSearch/Chains.h"

#include "src/enzyme_ad/jax/Dialect/Axis/Utilities.h"
#include "src/enzyme_ad/jax/Dialect/Distributed/DerivationPareto.h"

#include "llvm/ADT/IntEqClasses.h"

namespace mlir::enzyme::distributed {

SmallVector<DigitSlice> Chain::freeFactors() const {
  return llvm::to_vector(
      llvm::make_filter_range(members, [&](const DigitSlice &member) {
        return !anchors.count(member);
      }));
}

Assignment meetAssignments(const Assignment &lhs, const Assignment &rhs,
                           bool anchored) {
  using Kind = Assignment::Kind;
  if (lhs.kind == Kind::Unset)
    return rhs;
  if (rhs.kind == Kind::Unset)
    return lhs;
  assert(!(anchored && (lhs.kind == Kind::Local || rhs.kind == Kind::Local)) &&
         "a factor held by the key meets Local: a rule was misapplied");
  if (lhs.kind == Kind::Local || rhs.kind == Kind::Local)
    return Assignment::local();
  if (lhs == rhs)
    return lhs;
  assert(!anchored && "two positions meet on an anchored factor: a rule was "
                      "misapplied");
  return Assignment::local();
}

std::map<DigitSlice, Assignment>
constrain(ArrayRef<Chain> chains,
          const std::map<DigitSlice, Assignment> &priors) {
  std::map<DigitSlice, Assignment> assignments;
  for (const Chain &chain : chains)
    for (const DigitSlice &member : chain.members) {
      auto anchor = chain.anchors.find(member);
      bool anchored = anchor != chain.anchors.end();
      Assignment assignment;
      // The input and output ends of the key address the same axis, so an
      // anchor holds one position however many ends carry it.
      if (anchored)
        assignment = Assignment::held(anchor->second.pieces);
      auto prior = priors.find(member);
      if (prior != priors.end())
        assignment = meetAssignments(assignment, prior->second, anchored);
      assignments[member] = std::move(assignment);
    }
  return assignments;
}

namespace {

// Each digit of `graph` cut into factors, major-first, at every border a link
// slice puts on it. A digit of 16 that a link pairs with four digits of 2 is
// cut into four factors of 2.
SmallVector<SmallVector<axis::AxisAtom>> refineDigits(const StepGraph &graph) {
  SmallVector<SmallVector<uint64_t>> cuts(graph.digitExtents.size());
  for (const DigitLink &link : graph.links)
    for (const DigitSlice &slice :
         llvm::concat<const DigitSlice>(link.inputs, link.outputs)) {
      axis::FactorCuts border = axis::getFactorCuts(slice.extent, slice.stride);
      cuts[slice.digit].push_back(border.low);
      cuts[slice.digit].push_back(border.high);
    }
  SmallVector<SmallVector<axis::AxisAtom>> factors;
  for (auto [extent, digitCuts] : llvm::zip_equal(graph.digitExtents, cuts)) {
    FailureOr<SmallVector<axis::AxisAtom>> atoms =
        axis::applyCutsSorted(extent, digitCuts);
    assert(succeeded(atoms) &&
           "the cuts the links put on a digit form a divisibility chain");
    factors.push_back(std::move(*atoms));
  }
  return factors;
}

// The factors, major-first, that `slice` covers.
SmallVector<DigitSlice>
factorsOfSlice(const DigitSlice &slice,
               ArrayRef<SmallVector<axis::AxisAtom>> factors) {
  ArrayRef<axis::AxisAtom> atoms = factors[slice.digit];
  axis::AtomRange range =
      axis::getFactorAtomRange(atoms, slice.extent, slice.stride);
  return llvm::map_to_vector(
      atoms.slice(range.first, range.count), [&](axis::AxisAtom atom) {
        return DigitSlice{slice.digit, atom.stride, atom.extent};
      });
}

// `link` over factors: one link per pair of factors when the two sides split
// into factors of equal extent in order. Otherwise it stays one link of all of
// them, as for an indivisible stretch (3*4 against 4*3).
SmallVector<DigitLink>
refineLink(const DigitLink &link,
           ArrayRef<SmallVector<axis::AxisAtom>> factors) {
  auto sideFactors = [&](ArrayRef<DigitSlice> slices) {
    SmallVector<DigitSlice> result;
    for (const DigitSlice &slice : slices)
      llvm::append_range(result, factorsOfSlice(slice, factors));
    return result;
  };
  SmallVector<DigitSlice> inputs = sideFactors(link.inputs);
  SmallVector<DigitSlice> outputs = sideFactors(link.outputs);
  bool pairwise = inputs.size() == outputs.size() &&
                  llvm::all_of(llvm::zip_equal(inputs, outputs), [](auto pair) {
                    return std::get<0>(pair).extent == std::get<1>(pair).extent;
                  });
  if (!pairwise)
    return {DigitLink{link.occurrence, inputs, outputs}};
  return llvm::map_to_vector(llvm::zip_equal(inputs, outputs), [&](auto pair) {
    return DigitLink{link.occurrence, {std::get<0>(pair)}, {std::get<1>(pair)}};
  });
}

// The anchor of each factor of external digit `digit`: the run of `pieces`
// (the digit's sub-digits, major-first) that the factor covers.
void addAnchors(std::vector<Chain> &chains,
                ArrayRef<SmallVector<axis::AxisAtom>> factors,
                const std::map<DigitSlice, unsigned> &chainOf, DigitId digit,
                size_t axis, const KeySides &sides, ArrayRef<SubDigit> pieces) {
  size_t next = 0;
  for (axis::AxisAtom atom : factors[digit]) {
    DigitSlice factor{digit, atom.stride, atom.extent};
    Anchor &anchor = chains[chainOf.at(factor)].anchors[factor];
    anchor.onInput = llvm::is_contained(sides.inputs, axis);
    anchor.onOutput = llvm::is_contained(sides.outputs, axis);
    anchor.axis = axis;
    uint64_t covered = 1;
    while (covered < atom.extent) {
      assert(next < pieces.size() && "a factor's cuts fall between sub-digits");
      covered *= pieces[next].extent;
      anchor.pieces.push_back(pieces[next++]);
    }
    assert(covered == atom.extent && "a factor's cuts fall between sub-digits");
  }
  assert(next == pieces.size() && "the factors cover the digit's sub-digits");
}

// A slice of a digit: `d<id>:<extent>` for the whole digit, and
// `d<id>[<extent>@<stride>]` for a factor of it. With `withExtent` false a
// whole digit is just `d<id>`.
void printSlice(raw_ostream &os, const StepGraph &graph,
                const DigitSlice &slice, bool withExtent = true) {
  os << "d" << slice.digit;
  if (slice.extent != graph.digitExtents[slice.digit])
    os << "[" << slice.extent << "@" << slice.stride << "]";
  else if (withExtent)
    os << ":" << slice.extent;
}

void printSlices(raw_ostream &os, const StepGraph &graph,
                 ArrayRef<DigitSlice> slices) {
  os << "[";
  llvm::interleave(
      slices, os,
      [&](const DigitSlice &slice) { printSlice(os, graph, slice); }, " ");
  os << "]";
}

// `link <occurrence>: [<inputs>] <-> [<outputs>]` on its own line, indented
// by `indent` spaces.
void printLink(raw_ostream &os, const StepGraph &graph, const DigitLink &link,
               unsigned indent = 2) {
  os << "\n" << std::string(indent, ' ') << "link " << link.occurrence << ": ";
  printSlices(os, graph, link.inputs);
  os << " <-> ";
  printSlices(os, graph, link.outputs);
}

// `unset`, `L`, or `[<sub-digits>]` of the assignment.
void printAssignment(raw_ostream &os, const Assignment &assignment) {
  switch (assignment.kind) {
  case Assignment::Kind::Unset:
    os << "unset";
    return;
  case Assignment::Kind::Local:
    os << "L";
    return;
  case Assignment::Kind::Position:
    os << "[";
    llvm::interleave(
        assignment.position, os,
        [&](const SubDigit &piece) { piece.print(os); }, " ");
    os << "]";
    return;
  }
}

} // namespace

std::vector<Chain> chainsOf(const StepGraph &graph, const KeySides &sides,
                            const Opinion &opinion) {
  SmallVector<SmallVector<axis::AxisAtom>> factors = refineDigits(graph);
  // Every factor, digit-major; its index is its place in the union-find.
  SmallVector<DigitSlice> all;
  std::map<DigitSlice, unsigned> indexOf;
  for (auto [digit, digitFactors] : llvm::enumerate(factors))
    for (axis::AxisAtom atom : digitFactors) {
      indexOf[{digit, atom.stride, atom.extent}] = all.size();
      all.push_back({digit, atom.stride, atom.extent});
    }

  SmallVector<DigitLink> links;
  llvm::IntEqClasses components(all.size());
  for (const DigitLink &graphLink : graph.links)
    for (DigitLink &link : refineLink(graphLink, factors)) {
      unsigned first = indexOf.at(link.inputs.front());
      for (const DigitSlice &factor :
           llvm::concat<const DigitSlice>(link.inputs, link.outputs))
        components.join(first, indexOf.at(factor));
      links.push_back(std::move(link));
    }
  // Class ids are dense in order of the first factor of each class.
  components.compress();

  std::vector<Chain> chains(components.getNumClasses());
  std::map<DigitSlice, unsigned> chainOf;
  for (auto [index, factor] : llvm::enumerate(all)) {
    chains[components[index]].members.push_back(factor);
    chainOf[factor] = components[index];
  }
  for (DigitLink &link : links)
    chains[chainOf.at(link.inputs.front())].links.push_back(std::move(link));

  for (size_t axis = 0; axis < graph.external.size(); ++axis)
    for (auto [digit, pieces] : llvm::zip_equal(
             graph.external[axis], atomSubDigits(graph, opinion, axis)))
      addAnchors(chains, factors, chainOf, digit, axis, sides, pieces);
  return chains;
}

// The links and chains of each rule step of `key`, read as `opinion`.
void printChains(raw_ostream &os, BottomUpExpander &expander, KeyId key,
                 const Opinion &opinion, bool showAssignments) {
  KeySides sides = keySidesOf(expander.key(key).getRoles());
  for (unsigned index : ruleStepIndexesOf(expander, key)) {
    StepRef ref{key, index};
    const StepGraph &graph = expander.graph(ref);
    os << "\nchains of ";
    printStep(os, expander, ref);
    for (const DigitLink &link : graph.links)
      printLink(os, graph, link);
    std::vector<Chain> chains = chainsOf(graph, sides, opinion);
    std::map<DigitSlice, Assignment> assignments;
    if (showAssignments)
      assignments = constrain(chains);
    for (const Chain &chain : chains) {
      os << "\n  chain ";
      printSlices(os, graph, chain.members);
      for (const DigitLink &link : chain.links)
        printLink(os, graph, link, /*indent=*/4);
      for (const auto &[factor, anchor] : chain.anchors) {
        assert((anchor.onInput || anchor.onOutput) &&
               "an anchor's axis is on a side of the key");
        os << "\n    anchor ";
        printSlice(os, graph, factor, /*withExtent=*/false);
        os << " "
           << (anchor.onInput ? (anchor.onOutput ? "in+out" : "in") : "out")
           << " axis " << anchor.axis << " [";
        llvm::interleave(
            anchor.pieces, os, [&](const SubDigit &piece) { piece.print(os); },
            " ");
        os << "]";
      }
      os << "\n    free ";
      printSlices(os, graph, chain.freeFactors());
      if (showAssignments)
        for (const DigitSlice &member : chain.members) {
          os << "\n    assign ";
          printSlice(os, graph, member, /*withExtent=*/false);
          os << " ";
          printAssignment(os, assignments.at(member));
        }
    }
  }
}

} // namespace mlir::enzyme::distributed
