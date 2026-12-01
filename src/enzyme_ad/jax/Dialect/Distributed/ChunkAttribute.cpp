// Reads, builds and checks the form of the `distributed.chunk` attribute,
// whose form ChunkAttribute.h describes. Whether an item carries its digit is
// checked in ChunkItems.cpp.

#include "ChunkAttribute.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"

namespace mlir::enzyme::distributed {

namespace {

constexpr llvm::StringLiteral kTermField = "term";

// The fields of one item, `term` aside.
constexpr std::array<llvm::StringLiteral, 6> kItemFields = {
    "run", "dimension", "digit", "extents", "stage", "position"};

// Reads one item from `dictionary`, with its `term` when `inUnit`. Reports
// what is malformed through `emitError`, which starts a diagnostic on the
// attribute's op.
FailureOr<std::pair<std::optional<int64_t>, ChunkItem>>
parseItem(DictionaryAttr dictionary, bool inUnit,
          function_ref<InFlightDiagnostic()> emitError) {
  auto expects = [&]() -> InFlightDiagnostic {
    return emitError() << "expects '" << kChunkAttrName << "' ";
  };
  for (NamedAttribute field : dictionary) {
    StringRef name = field.getName().getValue();
    if (!llvm::is_contained(kItemFields, name) &&
        !(inUnit && name == kTermField))
      return expects() << "to have no field `" << name << "`";
  }
  auto readCount = [&](StringRef name) -> FailureOr<int64_t> {
    // getInt requires a signless integer type, and a boolean (i1) is not a
    // count; a type wider than 64 bits is accepted when its value fits.
    auto value = dictionary.getAs<IntegerAttr>(name);
    auto type = value ? dyn_cast<IntegerType>(value.getType()) : IntegerType();
    if (!type || !type.isSignless() || type.getWidth() < 2 ||
        value.getValue().getSignificantBits() > 64 || value.getInt() < 0)
      return expects() << "to have a non-negative signless integer `" << name
                       << "` that fits in 64 bits";
    return value.getInt();
  };

  std::optional<int64_t> term;
  if (inUnit) {
    FailureOr<int64_t> read = readCount(kTermField);
    if (failed(read))
      return failure();
    term = *read;
  }
  FailureOr<int64_t> run = readCount("run");
  if (failed(run))
    return failure();
  FailureOr<int64_t> dimension = readCount("dimension");
  if (failed(dimension))
    return failure();
  FailureOr<int64_t> digit = readCount("digit");
  if (failed(digit))
    return failure();
  auto extents = dictionary.getAs<DenseI64ArrayAttr>("extents");
  if (!extents || extents.empty() ||
      llvm::any_of(extents.asArrayRef(),
                   [](int64_t extent) { return extent < 2; }))
    return expects() << "to have `extents`, a non-empty array<i64> of "
                        "extents of at least 2";
  FailureOr<int64_t> stage = readCount("stage");
  if (failed(stage))
    return failure();
  FailureOr<int64_t> position = readCount("position");
  if (failed(position))
    return failure();
  return std::make_pair(term, ChunkItem{*run, DigitPlace{*dimension, *digit},
                                        llvm::to_vector(extents.asArrayRef()),
                                        *stage, *position});
}

bool isUnit(Operation *op) {
  return isa<DistributedKernelOp>(op) && op->hasAttr(kDerivationUnitAttrName);
}

} // namespace

int64_t ChunkItem::count() const {
  int64_t product = 1;
  for (int64_t extent : extents)
    product *= extent;
  return product;
}

LogicalResult verifyChunkAttribute(Operation *op, Attribute value) {
  auto emitError = [&] { return op->emitOpError(); };
  if (!isa<DistributedKernelOp, DistributedAwait>(op))
    return emitError() << "expects '" << kChunkAttrName
                       << "' only on a distributed.DistributedKernel or a "
                          "distributed.Await";

  // A unit's plan isn't known here, so its terms' places are checked against
  // the plan where it is read.
  if (isUnit(op)) {
    auto items = dyn_cast<ArrayAttr>(value);
    if (!items || items.empty())
      return emitError() << "expects '" << kChunkAttrName
                         << "' on a derivation unit to be a non-empty array "
                            "of dictionaries, one per chunked term";
    llvm::SmallSet<int64_t, 4> terms;
    for (Attribute entry : items) {
      auto dictionary = dyn_cast<DictionaryAttr>(entry);
      if (!dictionary)
        return emitError() << "expects '" << kChunkAttrName
                           << "' on a derivation unit to be a non-empty array "
                              "of dictionaries, one per chunked term";
      auto parsed = parseItem(dictionary, /*inUnit=*/true, emitError);
      if (failed(parsed))
        return failure();
      if (!terms.insert(*parsed->first).second)
        return emitError() << "expects '" << kChunkAttrName
                           << "' to name each term once, got term "
                           << *parsed->first << " twice";
    }
    return success();
  }

  auto dictionary = dyn_cast<DictionaryAttr>(value);
  if (!dictionary)
    return emitError() << "expects '" << kChunkAttrName
                       << "' to be a dictionary";
  auto parsed = parseItem(dictionary, /*inUnit=*/false, emitError);
  if (failed(parsed))
    return failure();
  auto output = op->getNumResults() == 0
                    ? RankedTensorType()
                    : dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!output)
    return emitError() << "expects '" << kChunkAttrName
                       << "' only on an op whose first result is a ranked "
                          "tensor, which the chunked digit lies on";
  int64_t dimension = parsed->second.place.dimension;
  if (dimension >= output.getRank())
    return emitError() << "expects '" << kChunkAttrName
                       << "' to name a dimension of the op's first result, "
                          "got dimension "
                       << dimension << " of a rank-" << output.getRank()
                       << " result";
  return success();
}

std::optional<ChunkItem> getChunkItem(Operation *op) {
  assert(!isUnit(op) && "a unit's items are per term (getUnitChunkItems)");
  auto dictionary = op->getAttrOfType<DictionaryAttr>(kChunkAttrName);
  if (!dictionary)
    return std::nullopt;
  auto parsed = parseItem(dictionary, /*inUnit=*/false,
                          [&] { return op->emitOpError(); });
  assert(succeeded(parsed) && "the verifier checks the chunk's form");
  return std::move(parsed->second);
}

SmallVector<std::pair<int64_t, ChunkItem>>
getUnitChunkItems(DistributedKernelOp unit) {
  assert(isUnit(unit) && "only a derivation unit has per-term chunk items");
  SmallVector<std::pair<int64_t, ChunkItem>> items;
  auto entries = unit->getAttrOfType<ArrayAttr>(kChunkAttrName);
  if (!entries)
    return items;
  for (Attribute entry : entries) {
    auto parsed = parseItem(cast<DictionaryAttr>(entry), /*inUnit=*/true,
                            [&] { return unit.emitOpError(); });
    assert(succeeded(parsed) && "the verifier checks the chunk's form");
    items.emplace_back(*parsed->first, std::move(parsed->second));
  }
  return items;
}

DictionaryAttr buildChunkAttribute(MLIRContext *context,
                                   const ChunkItem &item) {
  Builder builder(context);
  return builder.getDictionaryAttr({
      builder.getNamedAttr("run", builder.getI64IntegerAttr(item.run)),
      builder.getNamedAttr("dimension",
                           builder.getI64IntegerAttr(item.place.dimension)),
      builder.getNamedAttr("digit",
                           builder.getI64IntegerAttr(item.place.digit)),
      builder.getNamedAttr("extents",
                           builder.getDenseI64ArrayAttr(item.extents)),
      builder.getNamedAttr("stage", builder.getI64IntegerAttr(item.stage)),
      builder.getNamedAttr("position",
                           builder.getI64IntegerAttr(item.position)),
  });
}

ArrayAttr
buildUnitChunkAttribute(MLIRContext *context,
                        ArrayRef<std::pair<int64_t, ChunkItem>> items) {
  Builder builder(context);
  SmallVector<Attribute> entries;
  for (const auto &[term, item] : items) {
    NamedAttrList fields(buildChunkAttribute(context, item));
    fields.set(kTermField, builder.getI64IntegerAttr(term));
    entries.push_back(fields.getDictionary(context));
  }
  return builder.getArrayAttr(entries);
}

InFlightDiagnostic emitChunkError(Operation *op) {
  return op->emitError() << "'" << kChunkAttrName << "': ";
}

} // namespace mlir::enzyme::distributed
