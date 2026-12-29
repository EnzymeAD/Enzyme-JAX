// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/math.log /math.log2 /;s/math.exp /math.exp2 /;s/%%log, %%m/%%m, %%log/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/math.exp /math.exp2 /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%out, %%m/tt.return %%out, %%den/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/arith.subf %%x,/arith.subf %%y,/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%m = "tt.reduce"(%%x) <{axis = 1/%%m = "tt.reduce"(%%x) <{axis = 0/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/f32/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives

// A tile can feed both a log-sum-exp recurrence and a separate active maximum.
// CHECK-LABEL: tt.func @local(
// CHECK: %[[M:.*]] = "tt.reduce"(%arg0)
// CHECK: %[[SHIFT:.*]] = tt.broadcast
// CHECK: %[[STOP:.*]] = enzyme.ignore_derivatives %[[SHIFT]]
// CHECK: arith.subf %arg0, %[[STOP]]
// CHECK: %[[LOG:.*]] = math.log
// CHECK: %[[OUT:.*]] = enzyme.ignore_derivatives %[[M]]
// CHECK: arith.addf
// CHECK: tt.return {{.*}}, %[[M]]
// KEEP-LABEL: tt.func @local(
// KEEP: tt.return
tt.func @local(%x: tensor<16x16xf32>, %y: tensor<16x16xf32>)
    -> (tensor<16xf32>, tensor<16xf32>) {
  %m = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.maxnumf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<16x16xf32>) -> tensor<16xf32>
  %expand = tt.expand_dims %m {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
  %bc = tt.broadcast %expand : tensor<16x1xf32> -> tensor<16x16xf32>
  %shift = arith.subf %x, %bc : tensor<16x16xf32>
  %w = math.exp %shift : tensor<16x16xf32>
  %den = "tt.reduce"(%w) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.addf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<16x16xf32>) -> tensor<16xf32>
  %log = math.log %den : tensor<16xf32>
  %out = arith.addf %log, %m : tensor<16xf32>
  tt.return %out, %m : tensor<16xf32>, tensor<16xf32>
}
