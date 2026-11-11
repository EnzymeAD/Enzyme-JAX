#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_SETUP_STATES_H
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_SETUP_STATES_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"

#include "mlir/IR/MLIRContext.h"

#include <memory>
#include <mutex>

namespace mlir::enzyme::distributed {

// Context-wide state that belongs to one cost setup (backend, target and mesh),
// created on first use and kept for the life of the context, beside the
// CostCache it builds on. A setup is identified by a string of the values that
// determine it, never by the address of the op it was read from: a search
// clones its module, and addresses of destroyed modules are reused.
//
// The state is type-erased so that this header does not depend on what the
// passes keep (an explore cache with its term pricer). The dialect owns the
// states and declares them after the caches they refer to, so they are
// destroyed first.
class SetupStates {
public:
  // The state under `key`, made by `create` when there is none yet.
  std::shared_ptr<void>
  getOrCreate(llvm::StringRef key,
              llvm::function_ref<std::shared_ptr<void>()> create);

private:
  std::mutex mutex;
  llvm::StringMap<std::shared_ptr<void>> states;
};

// The states of the DistributedDialect, which must be loaded in `context`.
SetupStates &getSetupStates(MLIRContext *context);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_SETUP_STATES_H
