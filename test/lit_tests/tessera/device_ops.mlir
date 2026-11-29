// RUN: enzymexlamlir-opt %s | enzymexlamlir-opt | FileCheck %s
// RUN: enzymexlamlir-opt %s -cse | FileCheck %s --check-prefix=CSE
// RUN: enzymexlamlir-opt %s -canonicalize | FileCheck %s --check-prefix=DCE

// CHECK-LABEL: llvm.func @round_trip
// CHECK: %[[DEV:.*]] = tessera.to_device %{{.*}}, %{{.*}} : (!llvm.ptr, i64) -> !llvm.ptr
// CHECK: tessera.from_device %{{.*}}, %[[DEV]], %{{.*}} : !llvm.ptr, !llvm.ptr, i64
// CHECK: tessera.free_device %[[DEV]] : !llvm.ptr
llvm.func @round_trip(%host: !llvm.ptr, %bytes: i64) {
  %dev = tessera.to_device %host, %bytes : (!llvm.ptr, i64) -> !llvm.ptr
  tessera.from_device %host, %dev, %bytes : !llvm.ptr, !llvm.ptr, i64
  tessera.free_device %dev : !llvm.ptr
  llvm.return
}

// Each to_device makes its own buffer, so CSE keeps both.
// CSE-LABEL: llvm.func @two_copies
// CSE-COUNT-2: tessera.to_device
llvm.func @two_copies(%host: !llvm.ptr, %bytes: i64) {
  %a = tessera.to_device %host, %bytes : (!llvm.ptr, i64) -> !llvm.ptr
  %b = tessera.to_device %host, %bytes : (!llvm.ptr, i64) -> !llvm.ptr
  llvm.call @use(%a, %b) : (!llvm.ptr, !llvm.ptr) -> ()
  llvm.return
}
llvm.func @use(!llvm.ptr, !llvm.ptr)

// An unused copy to the device is dead; copying back and freeing are not.
// DCE-LABEL: llvm.func @dead_copy
// DCE-NOT: tessera.to_device
// DCE: tessera.from_device
// DCE: tessera.free_device
llvm.func @dead_copy(%host: !llvm.ptr, %dev: !llvm.ptr, %bytes: i64) {
  %unused = tessera.to_device %host, %bytes : (!llvm.ptr, i64) -> !llvm.ptr
  tessera.from_device %host, %dev, %bytes : !llvm.ptr, !llvm.ptr, i64
  tessera.free_device %dev : !llvm.ptr
  llvm.return
}