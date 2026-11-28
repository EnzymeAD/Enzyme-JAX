#include "CostCache.h"

#include "Dialect.h"

namespace mlir::enzyme::distributed {

std::optional<CostCache::StructuralEntry>
CostCache::lookupStructural(llvm::StringRef key) {
  return structural.lookup(key);
}
void CostCache::insertStructural(llvm::StringRef key, StructuralEntry entry) {
  structural.insert(key, std::move(entry));
}

std::optional<CostCache::AnnotatedKernel>
CostCache::lookupAnnotated(llvm::StringRef textKey) {
  return annotated.lookup(textKey);
}
void CostCache::insertAnnotated(llvm::StringRef textKey,
                                AnnotatedKernel entry) {
  annotated.insert(textKey, std::move(entry));
}

std::optional<double>
CostCache::lookupAnnotatedLatency(llvm::StringRef textKey) {
  std::lock_guard<std::mutex> lock(annotated.mutex);
  auto it = annotated.entries.find(textKey);
  if (it == annotated.entries.end())
    return std::nullopt;
  return it->second.latency;
}

namespace {
// The target and key as one map key; the NUL cannot occur in a canonical key.
std::string collectiveMapKey(llvm::StringRef target, llvm::StringRef key) {
  std::string combined = target.str();
  combined.push_back('\0');
  combined += key;
  return combined;
}
} // namespace

std::optional<CostCache::CollectiveEntry>
CostCache::lookupCollective(llvm::StringRef key) {
  return collectives.lookup(key);
}
void CostCache::insertCollective(llvm::StringRef key, CollectiveEntry entry) {
  collectives.insert(key, std::move(entry));
}

std::shared_ptr<const Frontier>
CostCache::lookupCollectiveFrontier(llvm::StringRef target,
                                    llvm::StringRef key) {
  return collectiveFrontiers.lookup(collectiveMapKey(target, key))
      .value_or(nullptr);
}
std::shared_ptr<const Frontier>
CostCache::insertCollectiveFrontier(llvm::StringRef target, llvm::StringRef key,
                                    Frontier frontier) {
  std::string mapKey = collectiveMapKey(target, key);
  collectiveFrontiers.insert(
      mapKey, std::make_shared<const Frontier>(std::move(frontier)));
  return *collectiveFrontiers.lookup(mapKey);
}

std::optional<CostCache::UnitEntry> CostCache::lookupUnit(llvm::StringRef key) {
  return units.lookup(key);
}
void CostCache::insertUnit(llvm::StringRef key, UnitEntry entry) {
  units.insert(key, std::move(entry));
}
void CostCache::keepSearchAnswer(llvm::StringRef key, UnitEntry entry) {
  entry.keptBySearch = true;
  units.replace(key, std::move(entry));
  ++searchAnswersKept;
}

std::optional<CostCache::TermEntry> CostCache::lookupTerm(llvm::StringRef key) {
  return terms.lookup(key);
}
void CostCache::insertTerm(llvm::StringRef key, TermEntry entry) {
  terms.insert(key, std::move(entry));
}

namespace {
template <typename Record>
std::optional<Record> takeRecord(std::map<Operation *, Record> &records,
                                 Operation *module) {
  auto found = records.find(module);
  if (found == records.end())
    return std::nullopt;
  Record record = std::move(found->second);
  records.erase(found);
  return record;
}
} // namespace

void CostCache::setManifestedUnits(Operation *module, ManifestedUnits units) {
  std::lock_guard<std::mutex> lock(recordsMutex);
  manifested[module] = std::move(units);
}
void CostCache::setSplicedCollectives(Operation *module,
                                      SplicedCollectives collectives) {
  std::lock_guard<std::mutex> lock(recordsMutex);
  spliced[module] = std::move(collectives);
}
std::optional<CostCache::ManifestedUnits>
CostCache::takeManifestedUnits(Operation *module) {
  std::lock_guard<std::mutex> lock(recordsMutex);
  return takeRecord(manifested, module);
}
std::optional<CostCache::SplicedCollectives>
CostCache::takeSplicedCollectives(Operation *module) {
  std::lock_guard<std::mutex> lock(recordsMutex);
  return takeRecord(spliced, module);
}

CostCache &getCostCache(MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<DistributedDialect>();
  assert(dialect && "the distributed dialect must be loaded");
  return dialect->getCostCache();
}

} // namespace mlir::enzyme::distributed
