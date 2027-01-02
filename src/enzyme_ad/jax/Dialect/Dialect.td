//===- EnzymeXLA.td - EnzymeXLA dialect --------------------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEXLA_DIALECT
#define ENZYMEXLA_DIALECT

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"

//===----------------------------------------------------------------------===//
// Enzyme dialect definition.
//===----------------------------------------------------------------------===//

def EnzymeXLA_Dialect : Dialect {
  let name = "enzymexla";
  let description = [{}];
  let cppNamespace = "::mlir::enzymexla";
  let useDefaultAttributePrinterParser = 1;
  // let useDefaultTypePrinterParser = 1;
  // Canonicalization patterns on these ops build memref views, arith
  // selects and scf/affine ifs, so those dialects must be loaded
  // wherever enzymexla is.
  let dependentDialects = ["mlir::gpu::GPUDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::arith::ArithDialect", "mlir::scf::SCFDialect",
                           "mlir::affine::AffineDialect"];
  let extraClassDeclaration = [{
    static constexpr ::llvm::StringLiteral getParallelAttrName() {
      return "enzymexla.parallel";
    }

    ::std::mutex &getPatternSetCacheMutex() { return patternSetCacheMutex; }
    ::std::shared_ptr<void> &getPatternSetCache() { return patternSetCache; }

  private:
    ::std::mutex patternSetCacheMutex;
    ::std::shared_ptr<void> patternSetCache;
  }];
}

//===----------------------------------------------------------------------===//
// Base Enzyme operation definition.
//===----------------------------------------------------------------------===//

class EnzymeXLA_Op<string mnemonic, list<Trait> traits = []>
    : Op<EnzymeXLA_Dialect, mnemonic, traits>;

class EnzymeXLA_Type<string name> : TypeDef<EnzymeXLA_Dialect, name>;

#endif // ENZYMEXLA_DIALECT
