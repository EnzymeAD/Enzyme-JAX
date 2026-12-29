// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --split-input-file --verify-diagnostics --enzyme-triton-opt="function=reverse noalias-args=0 saved-output-args=0"

// The caller cannot supply the overwritten input from the end of forward.
// expected-error@+1 {{expected a write-only saved output at index 0}}
tt.func @reverse(%y: !tt.ptr<f32>, %x: f32) {
  %old = tt.load %y : !tt.ptr<f32>
  %updated = arith.addf %old, %x : f32
  tt.store %y, %updated : !tt.ptr<f32>
  tt.return
}

// -----

// A read-only input is not an output either.
// expected-error@+1 {{expected a write-only saved output at index 0}}
tt.func @reverse(%y: !tt.ptr<f32>) -> f32 {
  %v = tt.load %y : !tt.ptr<f32>
  tt.return %v : f32
}

// -----

// expected-error@+1 {{expected a write-only saved output at index 0}}
tt.func @reverse(%y: !tt.ptr<f32>, %x: f32) -> !tt.ptr<f32> {
  tt.store %y, %x : !tt.ptr<f32>
  tt.return %y : !tt.ptr<f32>
}

// -----

// A boolean pointer cast cannot hide a read of the saved output.
// expected-error@+1 {{expected a write-only saved output at index 0}}
tt.func @reverse(%y: !tt.ptr<i1>) {
  %byte = tt.bitcast %y : !tt.ptr<i1> -> !tt.ptr<i8>
  %old = tt.load %byte : !tt.ptr<i8>
  %bit = arith.trunci %old : i8 to i1
  tt.store %y, %bit : !tt.ptr<i1>
  tt.return
}

// -----

// A view of a caller-supplied memref could overlap the saved output.
// expected-error@+1 {{saved-output-args requires known pointer accesses}}
tt.func @reverse(%y: !tt.ptr<f32>, %buffer: memref<2x4xf32>, %x: f32) {
  %zero = arith.constant 0 : index
  %row = memref.subview %buffer[0, 0] [1, 4] [1, 1] : memref<2x4xf32> to memref<4xf32, strided<[1]>>
  memref.store %x, %row[%zero] : memref<4xf32, strided<[1]>>
  tt.store %y, %x : !tt.ptr<f32>
  tt.return
}
