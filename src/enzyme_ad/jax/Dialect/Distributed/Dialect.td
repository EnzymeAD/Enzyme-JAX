#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DIALECT_TD
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DIALECT_TD

include "mlir/IR/DialectBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/Traits.td"
include "mlir/IR/OpBase.td"

def DistributedDialect : Dialect {
  let name = "distributed";
  let description = [{}];
  let cppNamespace = "::mlir::enzyme::distributed";
  // OperatorAxesAttr stores sdy tensor mappings, and a base case may emit an
  // enzymexla op (the tridiagonal kind's solve).
  let dependentDialects = ["::mlir::sdy::SdyDialect",
                           "::mlir::enzymexla::EnzymeXLADialect"];
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
  // Inherent attributes print and parse through attr-dict, so mesh
  // configuration files and other hand-written inputs keep their spelling.
  let useStrictPropertiesInAssemblyFormat = 0;
  // Checks distributed.latency (CostBackend.h).
  let hasOperationAttrVerify = 1;
  let extraClassDeclaration = [{
    // The grammar kinds GrammarTerms are looked up in. Code outside the
    // dialect registers its own kinds here.
    GrammarRegistry &getGrammarRegistry();
    // The derivation frontiers shared by the whole context.
    DerivationCache &getDerivationCache();
    // The memo of backend kernel costs and collective costs shared by the
    // whole context.
    CostCache &getCostCache();
    // The per-setup state of the passes (pricing-fault records), keyed by the
    // setup's values.
    SetupStates &getSetupStates();

  private:
    std::unique_ptr<GrammarRegistry> grammarRegistry;
    std::unique_ptr<DerivationCache> derivationCache;
    std::unique_ptr<CostCache> costCache;
    std::unique_ptr<SetupStates> setupStates;

  public:
  }];
}

class DistributedType<string name, string type_mnemonic, list<Trait> traits = [
]> : TypeDef<DistributedDialect, name, traits> {
  let mnemonic = type_mnemonic;
}

class DistributedOp<string mnemonic, list<Trait> traits = []>
    : Op<DistributedDialect, mnemonic, traits> {}

#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_DIALECT_TD