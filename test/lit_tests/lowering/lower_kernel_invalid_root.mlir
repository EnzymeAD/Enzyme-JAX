// RUN: enzymexlamlir-opt %s --verify-diagnostics --pass-pipeline="builtin.module(func.func(lower-kernel{backend=cpu}))"

// Running `lower-kernel` on an operation without the `SymbolTable` trait fails
// cleanly with a diagnostic instead of asserting.
module {
  // expected-error @below {{expected operation with SymbolTable trait}}
  func.func @negative_non_symbol_table_root() {
    return
  }
}
