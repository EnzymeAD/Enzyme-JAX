// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/%%peak, %%inf/%%inf, %%peak/;s/%%scale, %%zero/%%zero, %%scale/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/dense<0.0>/dense<1.0>/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/0xFF800000/0xC6100000/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%inf, %%m/%%inf, %%peak/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%out, %%m/tt.return %%out, %%total/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives

// A one-tile recurrence must still match both initial values and
// rescale the zero mass with the same shift. Keep the extra peak active.
// CHECK-LABEL: tt.func @inlined(
// CHECK: %[[M:.*]] = arith.maxnumf {{.*}}tensor<16xf32>
// CHECK: %[[SCALE:.*]] = math.exp
// CHECK: %[[BC:.*]] = tt.broadcast
// CHECK: enzyme.ignore_derivatives %[[BC]]
// CHECK: enzyme.ignore_derivatives %[[SCALE]]
// CHECK: enzyme.ignore_derivatives %[[M]]
// CHECK: tt.return {{.*}}, %[[M]]
// KEEP-LABEL: tt.func @inlined(
// KEEP: tt.return
tt.func @inlined(%x: tensor<16x16xf32>, %y: tensor<16x16xf32>)
    -> (tensor<16xf32>, tensor<16xf32>) {
  %inf = arith.constant dense<0xFF800000> : tensor<16xf32>
  %zero = arith.constant dense<0.0> : tensor<16xf32>
  %peak = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.maxnumf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<16x16xf32>) -> tensor<16xf32>
  %m = arith.maxnumf %peak, %inf : tensor<16xf32>
  %diff = arith.subf %inf, %m : tensor<16xf32>
  %scale = math.exp %diff : tensor<16xf32>
  %expand = tt.expand_dims %m {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
  %bc = tt.broadcast %expand : tensor<16x1xf32> -> tensor<16x16xf32>
  %shift = arith.subf %x, %bc : tensor<16x16xf32>
  %w = math.exp %shift : tensor<16x16xf32>
  %den = "tt.reduce"(%w) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.addf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<16x16xf32>) -> tensor<16xf32>
  %carry = arith.mulf %scale, %zero : tensor<16xf32>
  %total = arith.addf %carry, %den : tensor<16xf32>
  %log = math.log %total : tensor<16xf32>
  %out = arith.addf %log, %m : tensor<16xf32>
  tt.return %out, %m : tensor<16xf32>, tensor<16xf32>
}
