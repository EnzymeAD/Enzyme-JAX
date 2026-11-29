#ifndef ENZYME_AD_JAX_DIALECT_TESSERA_DIALECT_H
#define ENZYME_AD_JAX_DIALECT_TESSERA_DIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

// Include the dialect
#include "src/enzyme_ad/jax/Dialect/Tessera/TesseraDialect.h.inc"

// Attribute declarations
#include "src/enzyme_ad/jax/Dialect/Tessera/TesseraEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "src/enzyme_ad/jax/Dialect/Tessera/TesseraAttrs.h.inc"

// Include ops
#define GET_OP_CLASSES
#include "src/enzyme_ad/jax/Dialect/Tessera/TesseraOps.h.inc"

namespace mlir::enzyme::tessera {
// Memory on the GPU: a device write cannot change what a host pointer points
// to.
struct DeviceMemoryResource
    : public SideEffects::Resource::Base<DeviceMemoryResource> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DeviceMemoryResource)

  StringRef getName() const final { return "<DeviceMemory>"; }
};
} // namespace mlir::enzyme::tessera

#endif // ENZYME_AD_JAX_DIALECT_TESSERA_DIALECT_H
