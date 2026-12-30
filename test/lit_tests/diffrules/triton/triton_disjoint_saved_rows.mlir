// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=8,1,1 gradient-constants=2,1 noalias-args=1 saved-output-args=1" | FileCheck %s --implicit-check-not=tt.store --implicit-check-not=math.rsqrt
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=8,1,1 gradient-constants=2,0 noalias-args=1 saved-output-args=1" | FileCheck %s --check-prefix=KEEP --implicit-check-not=tt.load --implicit-check-not=tt.store
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=8,1,1 gradient-constants=2,2 noalias-args=1 saved-output-args=1" | FileCheck %s --check-prefix=KEEP --implicit-check-not=tt.load --implicit-check-not=tt.store
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=8,2,1 gradient-constants=2,1 noalias-args=1 saved-output-args=1" | FileCheck %s --check-prefix=KEEP --implicit-check-not=tt.load --implicit-check-not=tt.store
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=8,1,1 noalias-args=1 saved-output-args=1" | FileCheck %s --check-prefix=KEEP --implicit-check-not=tt.load --implicit-check-not=tt.store
// RUN: sed 's/tt.store %%q, %%b : !tt.ptr<f32>/tt.store %%q, %%b, %%tail : !tt.ptr<f32>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=8,1,1 gradient-constants=2,1 noalias-args=1 saved-output-args=1" | FileCheck %s --check-prefix=MASK --implicit-check-not=tt.store

// An unrolled normalization kernel writes two distinct statistics.
// Shift 0 aliases a store in this program. Shift 2 aliases the next
// program even though each store is independently injective.
// CHECK-LABEL: tt.func @rows(
// CHECK: %[[A:.*]] = tt.load
// CHECK: %[[B:.*]] = tt.load
// CHECK: tt.return %[[A]], %[[B]]
// KEEP-LABEL: tt.func @rows(
// KEEP-COUNT-2: math.rsqrt
// KEEP: tt.return
// MASK-LABEL: tt.func @rows(
// MASK: %[[A:.*]] = tt.load
// MASK: %[[B:.*]] = math.rsqrt
// MASK-NOT: tt.load
// MASK: tt.return %[[A]], %[[B]]
tt.func @rows(%dx: !tt.ptr<f32>, %stats: !tt.ptr<f32>, %shift: i32, %x: f32, %y: f32, %tail: i1) -> (f32, f32) {
  %two = arith.constant 2 : i32
  %pid = tt.get_program_id x : i32
  %i = arith.muli %pid, %two : i32
  %p = tt.addptr %stats, %i : !tt.ptr<f32>, i32
  %q = tt.addptr %p, %shift : !tt.ptr<f32>, i32
  %a = math.rsqrt %x : f32
  tt.store %p, %a : !tt.ptr<f32>
  %b = math.rsqrt %y : f32
  tt.store %q, %b : !tt.ptr<f32>
  tt.return %a, %b : f32, f32
}
