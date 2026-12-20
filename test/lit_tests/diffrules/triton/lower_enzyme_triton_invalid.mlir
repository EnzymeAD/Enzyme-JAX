// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --lower-enzyme-triton --split-input-file --verify-diagnostics

tt.func @unbounded(%n: i32) {
  %size = arith.index_cast %n : i32 to index
  // expected-error@+1 {{cannot prove a constant upper bound for Triton tape length}}
  %cache = memref.alloc(%size) : memref<?xf32>
  memref.dealloc %cache : memref<?xf32>
  tt.return
}

// -----

tt.func @too_large() {
  // expected-error@+1 {{Triton tape exceeds the scratch offset range}}
  %cache = memref.alloc() : memref<536870912xf32>
  memref.dealloc %cache : memref<536870912xf32>
  tt.return
}

// -----

tt.func @sum_overflows() {
  %a = memref.alloc() : memref<268435456xf32>
  // expected-error@+1 {{combined Triton tapes exceed the scratch offset range}}
  %b = memref.alloc() : memref<268435456xf32>
  memref.dealloc %a : memref<268435456xf32>
  memref.dealloc %b : memref<268435456xf32>
  tt.return
}

// -----

tt.func @escape() -> memref<4xf32> {
  %cache = memref.alloc() : memref<4xf32>
  // expected-error@+1 {{unsupported use of a Triton tape}}
  tt.return %cache : memref<4xf32>
}

// -----

tt.func @missing_index() -> f32 {
  %cache = memref.alloc() : memref<4xf32>
  // expected-error@+1 {{expected exactly one Triton tape index}}
  %read = enzyme.load %cache[] ([4]) : memref<4xf32>
  memref.dealloc %cache : memref<4xf32>
  tt.return %read : f32
}
