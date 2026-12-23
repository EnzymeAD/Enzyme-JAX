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
  // expected-error@+1 {{expected one Triton tape index per dimension}}
  %read = enzyme.load %cache[] ([4]) : memref<4xf32>
  memref.dealloc %cache : memref<4xf32>
  tt.return %read : f32
}

// -----

tt.func @unbounded_inner(%n: i32) {
  %size = arith.index_cast %n : i32 to index
  // expected-error@+1 {{cannot prove a constant upper bound for Triton tape length}}
  %cache = memref.alloc(%size) : memref<4x?xf32>
  memref.dealloc %cache : memref<4x?xf32>
  tt.return
}

// -----

tt.func @shape_overflow() {
  // expected-error@+1 {{Triton tape exceeds the scratch offset range}}
  %cache = memref.alloc() : memref<65536x65536xi8>
  memref.dealloc %cache : memref<65536x65536xi8>
  tt.return
}

// -----

tt.func @escape_view() -> memref<3xf32> {
  %tape = memref.alloc() : memref<4x3xf32>
  %row = memref.subview %tape[0, 0] [1, 3] [1, 1] : memref<4x3xf32> to memref<3xf32>
  // expected-error@+1 {{unsupported use of a Triton tape}}
  tt.return %row : memref<3xf32>
}

// -----

tt.func @overlap(%x: f32) -> f32 {
  %zero = arith.constant 0 : index
  // expected-error@+1 {{expected separate forward and reverse tape accesses}}
  %tape = memref.alloc() : memref<4x3xf32>
  %row = memref.subview %tape[0, 0] [1, 3] [1, 1] : memref<4x3xf32> to memref<3xf32>
  %y = memref.load %row[%zero] : memref<3xf32>
  memref.store %x, %row[%zero] : memref<3xf32>
  memref.dealloc %tape : memref<4x3xf32>
  tt.return %y : f32
}
