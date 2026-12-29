// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s
// RUN: sed 's/math.exp /math.exp2 /g;s/math.log /math.log2 /;s/xf16/xbf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/ {enzymexla_tt_ext.primal_only = 1 : i32}//' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%out, %%lse/tt.return %%out, %%tiles#1/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%out, %%lse/%%other = tt.load %%p : tensor<16x!tt.ptr<f32>>\n  %%add = arith.addf %%other, %%lse : tensor<16xf32>\n  tt.return %%out, %%add/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%next, %%total, %%updated/%%total, %%next, %%updated/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%out, %%lse/tt.return %%out, %%tiles#0/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%out, %%lse/tt.return %%tiles#2, %%lse/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%sum = "tt.reduce"(%%w) <{axis = 1/%%sum = "tt.reduce"(%%w) <{axis = 0/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%carry = arith.mulf %%mass, %%scale/%%carry = arith.mulf %%mass, %%next/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%m = %%neg/%%m = %%zero/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/scf.condition(%%cond) %%m, %%l/scf.condition(%%cond) %%l, %%m/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%scale = math.exp /%%scale = math.exp2 /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/math.log /math.log2 /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-attention-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives

// The raw mass goes to a primal-only destination. Returning it or the
// peak separately, or requesting a mass tangent, prevents the rewrite.
// CHECK-LABEL: tt.func @attention(
// CHECK-NOT: primal_only
// CHECK: %[[T:.*]]:4 = scf.while
// CHECK: scf.for
// CHECK: %[[M:.*]] = arith.maxnumf {{.*}} : tensor<16xf32>
// CHECK-NEXT: %[[S:.*]] = enzyme.ignore_derivatives %[[M]]
// CHECK: arith.subf {{.*}}, %[[S]]
// CHECK: tt.expand_dims %[[S]]
// CHECK: tt.dot
// CHECK: scf.yield %[[S]],
// CHECK: tt.store {{.*}}, %[[T]]#1
// CHECK: tt.return
// KEEP-LABEL: tt.func @attention(
// KEEP: scf.for
// KEEP: tt.return
tt.func @attention(%x: tensor<16x16xf32>, %v: tensor<16x16xf16>,
                   %dst: !tt.ptr<f32> {enzymexla_tt_ext.primal_only = 1 : i32},
                   %count: i32)
    -> (tensor<16x16xf32>, tensor<16xf32>) {
  %zero = arith.constant dense<0.0> : tensor<16xf32>
  %neg = arith.constant dense<0xFF800000> : tensor<16xf32>
  %empty = arith.constant dense<0.0> : tensor<16x16xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %tiles:4 = scf.while (%m = %neg, %l = %zero, %a = %empty, %i = %c0) : (tensor<16xf32>, tensor<16xf32>, tensor<16x16xf32>, i32) -> (tensor<16xf32>, tensor<16xf32>, tensor<16x16xf32>, i32) {
    %cond = arith.cmpi slt, %i, %count : i32
    scf.condition(%cond) %m, %l, %a, %i : tensor<16xf32>, tensor<16xf32>, tensor<16x16xf32>, i32
  } do {
  ^bb0(%mi: tensor<16xf32>, %li: tensor<16xf32>, %ai: tensor<16x16xf32>, %iv: i32):
    %part:3 = scf.for %i = %c0 to %c4 step %c1 iter_args(%max = %mi, %mass = %li, %acc = %ai) -> (tensor<16xf32>, tensor<16xf32>, tensor<16x16xf32>) : i32 {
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
      %p = arith.truncf %w : tensor<16x16xf32> to tensor<16x16xf16>
      %updated = tt.dot %p, %v, %scaled : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
      scf.yield %next, %total, %updated : tensor<16xf32>, tensor<16xf32>, tensor<16x16xf32>
    }
    %next_i = arith.addi %iv, %c1 : i32
    scf.yield %part#0, %part#1, %part#2, %next_i : tensor<16xf32>, tensor<16xf32>, tensor<16x16xf32>, i32
  }
  %den = tt.expand_dims %tiles#1 {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
  %wide = tt.broadcast %den : tensor<16x1xf32> -> tensor<16x16xf32>
  %out = arith.divf %tiles#2, %wide : tensor<16x16xf32>
  %log = math.log %tiles#1 : tensor<16xf32>
  %lse = arith.addf %tiles#0, %log : tensor<16xf32>
  %ptr = tt.splat %dst : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %idx = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %p = tt.addptr %ptr, %idx : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  tt.store %p, %tiles#1 : tensor<16x!tt.ptr<f32>>
  tt.return %out, %lse : tensor<16x16xf32>, tensor<16xf32>
}
