// RUN: enzymexlamlir-opt %s -split-input-file -verify-diagnostics

// Dependency and record ops require a capture region.

llvm.func @record_outside(%s: !llvm.ptr, %nodes: !llvm.ptr) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{must be inside a gpu_graph_capture region}}
  enzymexla.gpu_capture_record %s, %nodes [%c0] : !llvm.ptr, !llvm.ptr
  llvm.return
}

// -----

llvm.func @dependencies_outside(%s: !llvm.ptr, %nodes: !llvm.ptr) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{must be inside a gpu_graph_capture region}}
  enzymexla.gpu_capture_dependencies %s, %nodes [%c0] : !llvm.ptr, !llvm.ptr
  llvm.return
}

// -----

// The stream is an operand. The capture region takes no block arguments.

llvm.func @capture_with_arguments(%s: !llvm.ptr) {
  // expected-error @+1 {{region must not have block arguments}}
  %g = enzymexla.gpu_graph_capture %s : !llvm.ptr -> !llvm.ptr {
  ^bb0(%arg: i32):
    llvm.call @consume(%arg) : (i32) -> ()
  }
  llvm.return
}
llvm.func @consume(i32)
