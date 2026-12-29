// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s
// RUN: sed 's/tf32x3/ieee/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tf32x3/tf32/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%out, %%valid/%%out, %%cols/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%lse, %%active/%%lse/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/arith.andi/arith.ori/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%tiles#1, %%one/%%tiles#1, %%tiles#0/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/^  tt.return/  tt.store %%stats, %%out, %%cols : tensor<16x16x!tt.ptr<f32>>\n  tt.return/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives

// RUN: sed 's/%%c0 to %%c4 step %%c1/%%c0 to %%limit step %%c4/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives

// The quotient is scale-invariant only on rows that use the real mass.
// The two stores must mask out all other rows. Column padding can
// independently remove more output elements.
// CHECK-LABEL: tt.func @masked(
// CHECK: %[[M:.*]] = arith.maxnumf {{.*}} : tensor<16xf32>
// CHECK-NEXT: %[[S:.*]] = enzyme.ignore_derivatives %[[M]]
// CHECK: arith.subf {{.*}}, %[[S]]
// CHECK: scf.yield %[[S]],
// CHECK: tt.store
// CHECK: tt.store
// KEEP-LABEL: tt.func @masked(
// KEEP: tt.return
tt.func @masked(%count: i32, %x: tensor<16x16xf32>, %v: tensor<16x16xf32>,
                %active: tensor<16xi1>, %cols: tensor<16x16xi1>,
                %stats: tensor<16x16x!tt.ptr<f32>>, %logp: tensor<16x!tt.ptr<f32>>) {
  %zero = arith.constant dense<0.0> : tensor<16xf32>
  %one = arith.constant dense<1.0> : tensor<16xf32>
  %neg = arith.constant dense<0xFF800000> : tensor<16xf32>
  %empty = arith.constant dense<0.0> : tensor<16x16xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %limit = arith.minsi %count, %c1 : i32
  %tiles:3 = scf.for %i = %c0 to %c4 step %c1 iter_args(%max = %neg, %mass = %zero, %acc = %empty) -> (tensor<16xf32>, tensor<16xf32>, tensor<16x16xf32>) : i32 {
    %peak = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.maxnumf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<16x16xf32>) -> tensor<16xf32>
    %next = arith.maxnumf %max, %peak : tensor<16xf32>
    %delta = arith.subf %max, %next : tensor<16xf32>
    %scale = math.exp %delta : tensor<16xf32>
    %expand = tt.expand_dims %next {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
    %shift = tt.broadcast %expand : tensor<16x1xf32> -> tensor<16x16xf32>
    %z = arith.subf %x, %shift : tensor<16x16xf32>
    %w = math.exp %z : tensor<16x16xf32>
    %carry = arith.mulf %mass, %scale : tensor<16xf32>
    %sum = "tt.reduce"(%w) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.reduce.return %r : f32
    }) : (tensor<16x16xf32>) -> tensor<16xf32>
    %total = arith.addf %sum, %carry : tensor<16xf32>
    %factor = tt.expand_dims %scale {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
    %bc = tt.broadcast %factor : tensor<16x1xf32> -> tensor<16x16xf32>
    %scaled = arith.mulf %acc, %bc : tensor<16x16xf32>
    %updated = tt.dot %w, %v, %scaled, inputPrecision = tf32x3 : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    scf.yield %next, %total, %updated : tensor<16xf32>, tensor<16xf32>, tensor<16x16xf32>
  }
  %safe = arith.select %active, %tiles#1, %one : tensor<16xi1>, tensor<16xf32>
  %den = tt.expand_dims %safe {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
  %wide = tt.broadcast %den : tensor<16x1xf32> -> tensor<16x16xf32>
  %out = arith.divf %tiles#2, %wide : tensor<16x16xf32>
  %log = math.log %safe : tensor<16xf32>
  %lse = arith.addf %tiles#0, %log : tensor<16xf32>
  %a = tt.expand_dims %active {axis = 1 : i32} : tensor<16xi1> -> tensor<16x1xi1>
  %rows = tt.broadcast %a : tensor<16x1xi1> -> tensor<16x16xi1>
  %valid = arith.andi %rows, %cols : tensor<16x16xi1>
  tt.store %stats, %out, %valid : tensor<16x16x!tt.ptr<f32>>
  tt.store %logp, %lse, %active : tensor<16x!tt.ptr<f32>>
  tt.return
}
