// RUN: enzymexlamlir-opt --raise-alloc-funcs %s | FileCheck %s

// A module that defines malloc itself means something by the body: calls to
// it are not the library's allocation.
llvm.func @malloc(%n: i64) -> !llvm.ptr {
  %p = llvm.mlir.zero : !llvm.ptr
  llvm.return %p : !llvm.ptr
}

// CHECK-LABEL: llvm.func @user(
// CHECK:         llvm.call @malloc
// CHECK-NOT:     llvm_ext.alloc
llvm.func @user(%n: i64) -> !llvm.ptr {
  %p = llvm.call @malloc(%n) : (i64) -> !llvm.ptr
  llvm.return %p : !llvm.ptr
}
