#include "src/enzyme_ad/jax/Dialect/Distributed/Utilities.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsPlan.h"
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"

#include <set>

namespace mlir::enzyme::distributed {

#define GEN_PASS_DEF_PRINTPLANDIGITSPASS
#include "src/enzyme_ad/jax/Passes/Distributed/Passes.h.inc"

namespace {

template <typename Range>
std::string formatList(Range &&values, StringRef separator = " ") {
  return llvm::join(
      llvm::map_range(values, [](auto value) { return std::to_string(value); }),
      separator);
}

// `[<prime>:{<axes>} ...]`.
std::string formatGroups(llvm::ArrayRef<lns::Group> groups) {
  return "[" +
         llvm::join(llvm::map_range(groups,
                                    [](const lns::Group &group) {
                                      return std::to_string(group.prime) +
                                             ":{" +
                                             formatList(group.axes, ",") + "}";
                                    }),
                    " ") +
         "]";
}

struct PrintPlanDigitsPass
    : public impl::PrintPlanDigitsPassBase<PrintPlanDigitsPass> {
  using PrintPlanDigitsPassBase::PrintPlanDigitsPassBase;

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    FailureOr<lns::DigitProgram> program = lns::DigitProgram::build(moduleOp);
    if (failed(program))
      return signalPassFailure();
    printProgram(*program);

    if (plan.empty()) {
      if (!binding.empty()) {
        moduleOp.emitError() << "binding needs a plan";
        return signalPassFailure();
      }
      return;
    }
    FailureOr<lns::Plan> parsedPlan = parsePlan(*program);
    if (failed(parsedPlan))
      return signalPassFailure();
    std::optional<lns::Binding> parsedBinding;
    if (!binding.empty()) {
      FailureOr<lns::Binding> found = parseBinding(*program, *parsedPlan);
      if (failed(found))
        return signalPassFailure();
      parsedBinding = std::move(*found);
    }
    printPlan(*program, *parsedPlan, parsedBinding);
  }

  void printProgram(const lns::DigitProgram &program) {
    for (auto [index, axis] : llvm::enumerate(program.axes))
      axis.value.getDefiningOp()->emitRemark()
          << "logical axis " << index << ": primes [" << formatList(axis.primes)
          << "] conflicts [" << formatList(program.conflicts[index]) << "]";

    // DigitProgram::build found the unique mesh, so this lookup succeeds.
    PhysicalMeshOp physicalMesh = *findUniquePhysicalMesh(getOperation());
    InFlightDiagnostic remark = physicalMesh.emitRemark();
    remark << "mesh digits";
    for (auto [index, digit] : llvm::enumerate(program.meshDigits))
      remark << "\n  mesh digit " << index << ": physical axis "
             << digit.physicalAxis << " stride " << digit.stride << " prime "
             << digit.prime << " link class " << digit.linkClass
             << " term mesh index " << digit.termMeshIndex;
  }

  void printPlan(const lns::DigitProgram &program, const lns::Plan &given,
                 const std::optional<lns::Binding> &givenBinding) {
    InFlightDiagnostic remark = getOperation().emitRemark();
    remark << "plan " << formatGroups(given.groups);
    std::optional<std::string> reason = lns::legality(program, given);
    if (reason) {
      remark << ": illegal: " << *reason;
      return;
    }
    remark << ": legal\n  id " << formatGroups(lns::planId(given).groups);
    if (givenBinding)
      remark << "\n  canonical binding ["
             << formatList(lns::canonicalBinding(program, given, *givenBinding))
             << "]";
  }

  FailureOr<unsigned> parseIndex(StringRef text, StringRef what, size_t limit) {
    unsigned value;
    if (text.trim().getAsInteger(10, value))
      return getOperation().emitError()
             << "can't parse " << what << " '" << text << "'";
    if (value >= limit)
      return getOperation().emitError()
             << what << " " << value << " is out of range (" << limit << ")";
    return value;
  }

  // `plan` is `;`-separated groups, each `[<prime>:]<axis>,...`.
  FailureOr<lns::Plan> parsePlan(const lns::DigitProgram &program) {
    lns::Plan parsed;
    SmallVector<StringRef> entries;
    StringRef(plan).split(entries, ';');
    for (StringRef entry : entries) {
      uint64_t prime = 2;
      StringRef axesText = entry;
      if (entry.contains(':')) {
        StringRef primeText;
        std::tie(primeText, axesText) = entry.split(':');
        if (primeText.trim().getAsInteger(10, prime))
          return getOperation().emitError()
                 << "can't parse prime '" << primeText << "'";
        if (getPrimeFactors(prime).size() != 1)
          return getOperation().emitError()
                 << "group prime " << prime << " is not prime";
      }
      SmallVector<unsigned> axes;
      if (!axesText.trim().empty()) {
        SmallVector<StringRef> axisTexts;
        axesText.split(axisTexts, ',');
        for (StringRef axisText : axisTexts) {
          FailureOr<unsigned> axis =
              parseIndex(axisText, "logical axis", program.axes.size());
          if (failed(axis))
            return failure();
          if (llvm::is_contained(axes, *axis))
            return getOperation().emitError()
                   << "logical axis " << *axis << " is repeated in group "
                   << parsed.groups.size();
          axes.push_back(*axis);
        }
      }
      parsed.groups.emplace_back(prime, axes);
    }
    return parsed;
  }

  FailureOr<lns::Binding> parseBinding(const lns::DigitProgram &program,
                                       const lns::Plan &parsedPlan) {
    SmallVector<StringRef> entries;
    StringRef(binding).split(entries, ',');
    if (entries.size() != parsedPlan.groups.size())
      return getOperation().emitError()
             << "binding has " << entries.size() << " mesh digits for "
             << parsedPlan.groups.size() << " groups";
    lns::Binding parsed;
    std::set<unsigned> used;
    for (auto [group, entry] : llvm::zip_equal(parsedPlan.groups, entries)) {
      FailureOr<unsigned> meshDigit =
          parseIndex(entry, "mesh digit", program.meshDigits.size());
      if (failed(meshDigit))
        return failure();
      if (!used.insert(*meshDigit).second)
        return getOperation().emitError()
               << "mesh digit " << *meshDigit << " is bound twice";
      uint64_t prime = program.meshDigits[*meshDigit].prime;
      if (prime != group.prime)
        return getOperation().emitError()
               << "mesh digit " << *meshDigit << " has prime " << prime
               << " but group " << parsed.size() << " has prime "
               << group.prime;
      parsed.push_back(*meshDigit);
    }
    return parsed;
  }
};

} // namespace
} // namespace mlir::enzyme::distributed
