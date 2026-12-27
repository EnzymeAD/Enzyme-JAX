// RUN: enzymexlamlir-opt --raise-alloc-funcs %s | FileCheck %s

llvm.func @malloc(i64) -> !llvm.ptr
llvm.func @free(!llvm.ptr)
llvm.func @_Znwm(i64) -> !llvm.ptr
llvm.func @_Znam(i64) -> !llvm.ptr
llvm.func @_ZdlPv(!llvm.ptr)
llvm.func @_ZdlPvm(!llvm.ptr, i64)
llvm.func @_ZdaPv(!llvm.ptr)
llvm.func @_ZnwmSt11align_val_t(i64, i64) -> !llvm.ptr

// CHECK-LABEL: llvm.func @c(
// CHECK-SAME:    %[[N:.+]]: i64)
// CHECK-NEXT:    %[[P:.+]] = llvm_ext.alloc %[[N]] : (i64) -> !llvm.ptr
// CHECK-NEXT:    llvm_ext.free %[[P]] : !llvm.ptr
// CHECK-NEXT:    llvm.return
llvm.func @c(%n: i64) {
  %p = llvm.call @malloc(%n) : (i64) -> !llvm.ptr
  llvm.call @free(%p) : (!llvm.ptr) -> ()
  llvm.return
}

// CHECK-LABEL: llvm.func @cxx(
// CHECK-SAME:    %[[N:.+]]: i64)
// CHECK-NEXT:    %[[P:.+]] = llvm_ext.alloc %[[N]] : (i64) -> !llvm.ptr
// CHECK-NEXT:    %[[Q:.+]] = llvm_ext.alloc %[[N]] : (i64) -> !llvm.ptr
// CHECK-NEXT:    %[[R:.+]] = llvm_ext.alloc %[[N]] : (i64) -> !llvm.ptr
// CHECK-NEXT:    llvm_ext.free %[[P]] : !llvm.ptr
// CHECK-NEXT:    llvm_ext.free %[[Q]] : !llvm.ptr
// CHECK-NEXT:    llvm_ext.free %[[R]] : !llvm.ptr
// CHECK-NEXT:    llvm.return
llvm.func @cxx(%n: i64) {
  %p = llvm.call @_Znwm(%n) : (i64) -> !llvm.ptr
  %q = llvm.call @_Znwm(%n) : (i64) -> !llvm.ptr
  %r = llvm.call @_Znam(%n) : (i64) -> !llvm.ptr
  llvm.call @_ZdlPv(%p) : (!llvm.ptr) -> ()
  llvm.call @_ZdlPvm(%q, %n) : (!llvm.ptr, i64) -> ()
  llvm.call @_ZdaPv(%r) : (!llvm.ptr) -> ()
  llvm.return
}

// malloc promises no particular alignment, so the aligned forms stay calls.
// CHECK-LABEL: llvm.func @aligned(
// CHECK:         llvm.call @_ZnwmSt11align_val_t
llvm.func @aligned(%n: i64, %a: i64) -> !llvm.ptr {
  %p = llvm.call @_ZnwmSt11align_val_t(%n, %a) : (i64, i64) -> !llvm.ptr
  llvm.return %p : !llvm.ptr
}
