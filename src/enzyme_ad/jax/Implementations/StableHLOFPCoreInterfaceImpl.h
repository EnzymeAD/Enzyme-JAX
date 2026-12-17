#pragma once

namespace mlir {
class DialectRegistry;

namespace enzyme {
// Attaches Poseidon's FPCoreDialectInterface, the vocabulary of its
// poseidon-rewrite pass, to the StableHLO and CHLO dialects.
void registerStableHLOFPCoreInterface(mlir::DialectRegistry &registry);
} // namespace enzyme
} // namespace mlir
