// The enzymexla dialect's Dialect.h leaves GET_OP_CLASSES defined for Ops.h,
// so these two headers must come before any header that includes Ops.h alone.
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Dialect/Ops.h"

#include "llvm/ADT/TypeSwitch.h"

#include "ChunkAttribute.h"
#include "CostBackend.h"
#include "CostCache.h"
#include "DerivationCache.h"
#include "Dialect.h"
#include "GrammarKinds/GrammarKinds.h"
#include "GrammarRegistry.h"
#include "LoweredCommunication.h"
#include "SetupStates.h"

#include "mlir/Interfaces/FoldInterfaces.h"
#include "shardy/dialect/sdy/ir/parsers.h"
#include "shardy/dialect/sdy/ir/printers.h"

#include <limits>

namespace mlir::enzyme::distributed {

namespace {
// Keeps constants in the DistributedFunction or DistributedKernel body that
// uses them: a function's constant is clustered into a kernel, and a kernel's
// is sharded with it. Neither op is IsolatedFromAbove, so greedy folding would
// otherwise hoist constants to the enclosing isolated region (the module, for
// a DistributedFunction), where they are never clustered and the exported
// func.func cannot reach them.
struct DistributedFoldInterface : public DialectFoldInterface {
  using DialectFoldInterface::DialectFoldInterface;

  bool shouldMaterializeInto(Region *region) const final {
    return isa<DistributedFunctionOp, DistributedKernelOp>(
        region->getParentOp());
  }
};
} // namespace

// OperatorAxesAttr prints its axis extents as #sdy.op_sharding_rule prints its
// factor sizes (`{i=4, j=8}`), through custom<FactorSizes>.
using ::mlir::sdy::parseFactorSizes;
using ::mlir::sdy::printFactorSizes;

// OperatorAxesAttr's mapping lists, e.g. `([i, k], [k, j])`, in Shardy's
// syntax except that a dimension with no operator axes is written `1`, which
// Shardy's syntax cannot express. The parser skips every `1` token within a
// dimension (`[1]`, `[1 i]`); the printer emits a single `1` exactly when a
// dimension has no axes.
static ParseResult
parseTensorMappings(AsmParser &parser,
                    SmallVector<sdy::TensorMappingAttr> &mappings) {
  auto parseDim = [&](SmallVector<sdy::DimMappingAttr> &dims) -> ParseResult {
    SMLoc loc = parser.getCurrentLocation();
    SmallVector<int64_t> axes;
    bool sawToken = false;
    while (true) {
      int64_t one;
      OptionalParseResult integer = parser.parseOptionalInteger(one);
      if (integer.has_value()) {
        if (failed(*integer))
          return failure();
        if (one != 1)
          return parser.emitError(loc)
                 << "expected operator axes or 1 for a dimension, got " << one;
        sawToken = true;
        continue;
      }
      // Shardy's DimMappingAttr parser reads one run of axis symbols (`ij`),
      // and parses nothing when the next token isn't a keyword.
      auto dim = cast_or_null<sdy::DimMappingAttr>(
          sdy::DimMappingAttr::parse(parser, Type()));
      if (!dim)
        return failure();
      if (dim.getFactorIndices().empty())
        break;
      llvm::append_range(axes, dim.getFactorIndices());
      sawToken = true;
    }
    if (!sawToken)
      return parser.emitError(loc,
                              "expected operator axes or 1 for a dimension");
    dims.push_back(sdy::DimMappingAttr::get(parser.getContext(), axes));
    return success();
  };
  auto parseTensor = [&]() -> ParseResult {
    SmallVector<sdy::DimMappingAttr> dims;
    if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                       [&] { return parseDim(dims); }))
      return failure();
    mappings.push_back(sdy::TensorMappingAttr::get(parser.getContext(), dims));
    return success();
  };
  return parser.parseCommaSeparatedList(AsmParser::Delimiter::Paren,
                                        parseTensor);
}

static void printTensorMappings(AsmPrinter &printer,
                                ArrayRef<sdy::TensorMappingAttr> mappings) {
  printer << '(';
  llvm::interleaveComma(mappings, printer, [&](sdy::TensorMappingAttr mapping) {
    printer << '[';
    llvm::interleaveComma(mapping.getDimMappings(), printer,
                          [&](sdy::DimMappingAttr dim) {
                            if (dim.getFactorIndices().empty())
                              printer << '1';
                            else
                              dim.print(printer);
                          });
    printer << ']';
  });
  printer << ')';
}

// Backing implementation for EmptyableArrayRefParameter (Attributes.td).
//
// ODS's default list parser is FieldParser<SmallVector<T>>, which calls
// parseCommaSeparatedList with Delimiter::None. MLIR only permits an empty list
// when a delimiter is supplied, so the default parser rejects the `[]` that its
// own printer emits. Owning the delimiter here is what makes the empty case
// round-trip.
template <typename ContainerT>
static FailureOr<ContainerT> parseEmptyableArrayRef(AsmParser &parser) {
  ContainerT elements;
  auto parseElement = [&]() -> ParseResult {
    auto element = FieldParser<typename ContainerT::value_type>::parse(parser);
    if (failed(element))
      return failure();
    elements.push_back(std::move(*element));
    return success();
  };
  if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                     parseElement))
    return failure();
  return elements;
}

template <typename RangeT>
static void printEmptyableArrayRef(AsmPrinter &printer, RangeT &&elements) {
  printer << '[';
  llvm::interleaveComma(elements, printer, [&](auto element) {
    printer.printStrippedAttrOrType(element);
  });
  printer << ']';
}

} // namespace mlir::enzyme::distributed

// Include the .cpp.inc files
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedTypes.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedAttrDefs.cpp.inc"

#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedInterfaces.cpp.inc"

// Initialize the dialect
void mlir::enzyme::distributed::DistributedDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedTypes.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedAttrDefs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "src/enzyme_ad/jax/Dialect/Distributed/DistributedOps.cpp.inc"
      >();
  addInterfaces<DistributedFoldInterface>();
  grammarRegistry = std::make_unique<GrammarRegistry>();
  registerBuiltinGrammarEntries(*grammarRegistry);
  derivationCache = std::make_unique<DerivationCache>(getContext());
  costCache = std::make_unique<CostCache>();
  setupStates = std::make_unique<SetupStates>();
}

mlir::enzyme::distributed::GrammarRegistry &
mlir::enzyme::distributed::DistributedDialect::getGrammarRegistry() {
  return *grammarRegistry;
}

mlir::enzyme::distributed::DerivationCache &
mlir::enzyme::distributed::DistributedDialect::getDerivationCache() {
  return *derivationCache;
}

mlir::enzyme::distributed::CostCache &
mlir::enzyme::distributed::DistributedDialect::getCostCache() {
  return *costCache;
}

mlir::enzyme::distributed::SetupStates &
mlir::enzyme::distributed::DistributedDialect::getSetupStates() {
  return *setupStates;
}

static mlir::LogicalResult verifySlotConflicts(mlir::Operation *op,
                                               mlir::Attribute value) {
  auto kernel =
      mlir::dyn_cast<mlir::enzyme::distributed::DistributedKernelOp>(op);
  if (!kernel)
    return op->emitOpError()
           << "expects '" << mlir::enzyme::distributed::kSlotConflictsAttrName
           << "' only on a distributed.DistributedKernel";
  auto pairs = mlir::dyn_cast<mlir::ArrayAttr>(value);
  if (!pairs)
    return op->emitOpError()
           << "expects '" << mlir::enzyme::distributed::kSlotConflictsAttrName
           << "' to be an array of slot pairs";
  int64_t slotCount = kernel.getPartitioningAxes().size();
  for (mlir::Attribute entry : pairs) {
    auto pair = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(entry);
    if (!pair || pair.size() != 2)
      return op->emitOpError()
             << "expects each entry of '"
             << mlir::enzyme::distributed::kSlotConflictsAttrName
             << "' to be a 2-element i64 array, got " << entry;
    if (!(0 <= pair[0] && pair[0] < pair[1] && pair[1] < slotCount))
      return op->emitOpError()
             << "expects each pair in '"
             << mlir::enzyme::distributed::kSlotConflictsAttrName
             << "' to satisfy 0 <= i < j < " << slotCount
             << " (the number of partitioning axes), got [" << pair[0] << ", "
             << pair[1] << "]";
  }
  return mlir::success();
}

// Discardable attributes in this dialect's namespace are unchecked except:
// - distributed.latency, whose consumers rely on it being a duration;
// - distributed.sharding_choice, which must be a ShardingChoiceAttr;
// - distributed.slot_conflicts, which must list ordered slot pairs of a
//   kernel's partitioning axes;
// - distributed.chunk, whose form verifyChunkAttribute checks;
// - distributed.communication, whose form verifyCommunicationAttribute checks.
mlir::LogicalResult
mlir::enzyme::distributed::DistributedDialect::verifyOperationAttribute(
    Operation *op, NamedAttribute attribute) {
  if (attribute.getName() == kShardingChoiceAttrName &&
      !isa<ShardingChoiceAttr>(attribute.getValue()))
    return op->emitOpError() << "expects '" << kShardingChoiceAttrName
                             << "' to be a #distributed.sharding_choice";
  if (attribute.getName() == kSlotConflictsAttrName)
    return verifySlotConflicts(op, attribute.getValue());
  if (attribute.getName() == kChunkAttrName)
    return verifyChunkAttribute(op, attribute.getValue());
  if (attribute.getName() == kCommunicationAttrName)
    return verifyCommunicationAttribute(op, attribute.getValue());
  if (attribute.getName() == kDecimationThresholdAttr) {
    auto threshold = dyn_cast<IntegerAttr>(attribute.getValue());
    if (!isa<ModuleOp>(op) || !threshold ||
        !threshold.getType().isSignlessInteger(64) ||
        threshold.getValue().isNegative() ||
        threshold.getInt() > std::numeric_limits<unsigned>::max())
      return op->emitOpError()
             << "expects '" << kDecimationThresholdAttr
             << "' on a module, as a non-negative i64 that fits 32 bits, got "
             << attribute.getValue();
    return success();
  }
  if (attribute.getName() != kLatencyAttrName)
    return success();
  auto latency = dyn_cast<FloatAttr>(attribute.getValue());
  // Written as !(x >= 0) so that NaN is rejected too.
  if (!latency || !latency.getType().isF64() ||
      !(latency.getValueAsDouble() >= 0))
    return op->emitOpError()
           << "expects '" << kLatencyAttrName
           << "' to be a non-negative f64 number of nanoseconds, got "
           << attribute.getValue();
  return success();
}