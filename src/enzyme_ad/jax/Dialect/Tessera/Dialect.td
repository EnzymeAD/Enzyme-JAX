#ifndef ENZYME_AD_JAX_DIALECT_TESSERA_DIALECT_TD
#define ENZYME_AD_JAX_DIALECT_TESSERA_DIALECT_TD

include "mlir/IR/DialectBase.td"
include "mlir/IR/Traits.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
//===----------------------------------------------------------------------===//
// Tessera dialect definition.
//===----------------------------------------------------------------------===//

def TesseraDialect : Dialect {
    let name = "tessera";
    let summary = "A dialect for custom operations and scientific optimizations";
    let description = [{
        Tessera enables users to mark certain functions in their source code to have defined
        semantics and thus enable user-defined optimizations on the DSL their code represents.
    }];
    let cppNamespace = "::mlir::enzyme::tessera";
    let useDefaultAttributePrinterParser = 1;
}

//===----------------------------------------------------------------------===//
// Base Tessera operation definition.
//===----------------------------------------------------------------------===//

class TesseraOp<string mnemonic, list<Trait> traits = []>
    : Op<TesseraDialect, mnemonic, traits>;

def TesseraDataLayoutAttr : I32EnumAttr
    <"Layout", "", [
        I32EnumAttrCase<"1DMatrix", 0>,
        I32EnumAttrCase<"2DMatrix", 1>,
        I32EnumAttrCase<"3DMatrix", 2>
    ]> {
  let cppNamespace = "::mlir::enzyme::tessera";
}

#endif // ENZYME_AD_JAX_DIALECT_TESSERA_DIALECT_TD
