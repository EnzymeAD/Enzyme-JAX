// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/%%tiles#2, %%log_y/%%tiles#0, %%log_y/;s/%%bias, %%tiles#0/%%bias, %%tiles#2/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%out, %%second, %%tiles#4/tt.return %%out, %%second, %%tiles#1/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=ONE
// RUN: sed 's/%%extra, %%bias/%%mass_y, %%bias/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=ONE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives

// Two normalizations in one loop. The first computes a log probability,
// the second a base-two log-sum-exp. The extra accumulator can be active.
// Crossed pairs must stay active, and an escaping mass disables only its pair.
// CHECK-LABEL: tt.func @paired(
// CHECK: scf.for
// CHECK-COUNT-4: enzyme.ignore_derivatives
// CHECK: scf.yield
// CHECK-COUNT-2: enzyme.ignore_derivatives
// CHECK-NOT: enzyme.ignore_derivatives
// CHECK: tt.return
// KEEP-LABEL: tt.func @paired(
// KEEP: tt.return
// ONE-LABEL: tt.func @paired(
// ONE-COUNT-3: enzyme.ignore_derivatives
// ONE-NOT: enzyme.ignore_derivatives
// ONE: tt.return
tt.func @paired(%x: tensor<16x16xf32>, %y: tensor<16x16xf32>, %bias: tensor<16xf32>)
    -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) {
  %zero = arith.constant dense<0.0> : tensor<16xf32>
  %neg = arith.constant dense<0xFF800000> : tensor<16xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %tiles:5 = scf.for %i = %c0 to %c4 step %c1 iter_args(%max = %neg, %mass = %zero, %max_y = %neg, %mass_y = %zero, %extra = %zero) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) : i32 {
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
    %peak_y = "tt.reduce"(%y) <{axis = 1 : i32}> ({
    ^bb0(%a_y: f32, %b_y: f32):
      %v_y = arith.maxnumf %a_y, %b_y : f32
      tt.reduce.return %v_y : f32
    }) : (tensor<16x16xf32>) -> tensor<16xf32>
    %next_y = arith.maxnumf %max_y, %peak_y : tensor<16xf32>
    %delta_y = arith.subf %max_y, %next_y : tensor<16xf32>
    %scale_y = math.exp2 %delta_y : tensor<16xf32>
    %expand_y = tt.expand_dims %next_y {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
    %shift_y = tt.broadcast %expand_y : tensor<16x1xf32> -> tensor<16x16xf32>
    %z_y = arith.subf %y, %shift_y : tensor<16x16xf32>
    %w_y = math.exp2 %z_y : tensor<16x16xf32>
    %carry_y = arith.mulf %mass_y, %scale_y : tensor<16xf32>
    %sum_y = "tt.reduce"(%w_y) <{axis = 1 : i32}> ({
    ^bb0(%a_y: f32, %b_y: f32):
      %v_y = arith.addf %a_y, %b_y : f32
      tt.reduce.return %v_y : f32
    }) : (tensor<16x16xf32>) -> tensor<16xf32>
    %total_y = arith.addf %sum_y, %carry_y : tensor<16xf32>
    %more = arith.addf %extra, %bias : tensor<16xf32>
    scf.yield %next, %total, %next_y, %total_y, %more : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>
  }
  %residual = arith.subf %bias, %tiles#0 : tensor<16xf32>
  %log = math.log %tiles#1 : tensor<16xf32>
  %out = arith.subf %residual, %log : tensor<16xf32>
  %log_y = math.log2 %tiles#3 : tensor<16xf32>
  %second = arith.addf %tiles#2, %log_y : tensor<16xf32>
  tt.return %out, %second, %tiles#4 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>
}
