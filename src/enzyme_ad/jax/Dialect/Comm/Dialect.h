#ifndef ENZYMEXLA_COMM_DIALECT_H
#define ENZYMEXLA_COMM_DIALECT_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"

#include "src/enzyme_ad/jax/Dialect/Comm/CommDialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "src/enzyme_ad/jax/Dialect/Comm/Types.h.inc"
#undef GET_TYPEDEF_CLASSES

#include "src/enzyme_ad/jax/Dialect/Comm/AttrEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "src/enzyme_ad/jax/Dialect/Comm/AttrDefs.h.inc"
#undef GET_ATTRDEF_CLASSES

#endif // ENZYMEXLA_COMM_DIALECT_H
