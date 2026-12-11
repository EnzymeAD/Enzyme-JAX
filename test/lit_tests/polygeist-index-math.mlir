// RUN: enzymexlamlir-opt %s --convert-polygeist-to-llvm=index-bitwidth=32 | FileCheck %s

module {
  func.func @main(%arg0: memref<10x10xf32>, %i: index, %j: index) {
    %cst = arith.constant 0.0 : f32
    memref.store %cst, %arg0[%i, %j] : memref<10x10xf32>
    return
  }
}

// CHECK:  llvm.func @main(%arg0: !llvm.ptr, %arg1: i32, %arg2: i32) {
// CHECK-NEXT:    %0 = llvm.mlir.constant(0.000000e+00 : f32) : f32
// CHECK-NEXT:    %1 = llvm.mlir.constant(10 : i32) : i32
// CHECK-NEXT:    %2 = llvm.mul %arg1, %1 overflow<nsw> : i32
// CHECK-NEXT:    %3 = llvm.add %2, %arg2 overflow<nsw> : i32
// CHECK-NEXT:    %4 = llvm.getelementptr %arg0[%3] : (!llvm.ptr, i32) -> !llvm.ptr, f32
// CHECK-NEXT:    llvm.store %0, %4 : f32, !llvm.ptr
// CHECK-NEXT:    llvm.return
// CHECK-NEXT:  }
