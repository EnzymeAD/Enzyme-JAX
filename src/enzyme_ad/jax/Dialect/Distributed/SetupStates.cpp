#include "SetupStates.h"

#include "Dialect.h"

namespace mlir::enzyme::distributed {

std::shared_ptr<void>
SetupStates::getOrCreate(llvm::StringRef key,
                         llvm::function_ref<std::shared_ptr<void>()> create) {
  std::lock_guard<std::mutex> lock(mutex);
  std::shared_ptr<void> &state = states[key];
  if (!state)
    state = create();
  return state;
}

SetupStates &getSetupStates(MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<DistributedDialect>();
  assert(dialect && "the distributed dialect must be loaded");
  return dialect->getSetupStates();
}

} // namespace mlir::enzyme::distributed
