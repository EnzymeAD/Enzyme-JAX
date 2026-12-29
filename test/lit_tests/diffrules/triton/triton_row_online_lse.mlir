// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/%%out = arith.subf %%residual, %%log/%%out = arith.addf %%tiles#0, %%log/;s/math.exp /math.exp2 /g;s/math.log /math.log2 /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=BASE2
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%mass = %%zero/%%mass = %%bias/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%max = %%neg/%%max = %%zero/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%scale = math.exp /%%scale = math.exp2 /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/subf %%max, %%next/subf %%next, %%max/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%peak = "tt.reduce"(%%x) <{axis = 1/%%peak = "tt.reduce"(%%x) <{axis = 0/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%out, %%tiles#0/tt.return %%out, %%tiles#1/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%carry = arith.mulf %%mass, %%scale/%%carry = arith.mulf %%mass, %%mass/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives

// The output is bias - logsumexp(x). A caller also consumes the maximum,
// so stop the derivative only on the three cancelling paths.
// CHECK-LABEL: tt.func @rows(
// CHECK: %[[T:.*]]:2 = scf.for
// CHECK: %[[F:.*]] = math.exp
// CHECK: %[[BC:.*]] = tt.broadcast
// CHECK: %[[M:.*]] = enzyme.ignore_derivatives %[[BC]]
// CHECK: arith.subf %arg0, %[[M]]
// CHECK: %[[S:.*]] = enzyme.ignore_derivatives %[[F]]
// CHECK: arith.mulf {{.*}}, %[[S]]
// CHECK: %[[FINAL:.*]] = enzyme.ignore_derivatives %[[T]]#0
// CHECK: arith.subf %arg1, %[[FINAL]]
// CHECK: tt.return {{.*}}, %[[T]]#0
// BASE2-LABEL: tt.func @rows(
// BASE2-COUNT-3: enzyme.ignore_derivatives
// BASE2: tt.return
// KEEP-LABEL: tt.func @rows(
// KEEP: scf.for
// KEEP: tt.return
tt.func @rows(%x: tensor<16x16xf32>, %bias: tensor<16xf32>)
    -> (tensor<16xf32>, tensor<16xf32>) {
  %zero = arith.constant dense<0.0> : tensor<16xf32>
  %neg = arith.constant dense<0xFF800000> : tensor<16xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %tiles:2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%max = %neg, %mass = %zero) -> (tensor<16xf32>, tensor<16xf32>) : i32 {
    %peak = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.maxnumf %a, %b : f32
      tt.reduce.return %v : f32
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
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<16x16xf32>) -> tensor<16xf32>
    %total = arith.addf %sum, %carry : tensor<16xf32>
    scf.yield %next, %total : tensor<16xf32>, tensor<16xf32>
  }
  %residual = arith.subf %bias, %tiles#0 : tensor<16xf32>
  %log = math.log %tiles#1 : tensor<16xf32>
  %out = arith.subf %residual, %log : tensor<16xf32>
  tt.return %out, %tiles#0 : tensor<16xf32>, tensor<16xf32>
}
