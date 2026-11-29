#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_TEST_GRAMMAR_KINDS_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_TEST_GRAMMAR_KINDS_H

#include "mlir/IR/DialectRegistry.h"

namespace mlir::enzyme::distributed {

// Adds an extension that registers the test grammar kinds when the
// DistributedDialect loads:
// - `test_scale` multiplies each element by one plus its global flat index;
// - `test_negate` negates each element, with hand-written parts;
// - `test_shift` shifts its tensor cyclically by one along dimension 0.
// A term naming a kind must find it registered when it is parsed, so only a
// tool that adds this before parsing can lower or price these kinds;
// enzymexlamlir-opt does, for lit tests.
void registerTestGrammarKinds(DialectRegistry &registry);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_TEST_GRAMMAR_KINDS_H
