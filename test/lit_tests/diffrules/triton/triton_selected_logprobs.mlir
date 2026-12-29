// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --implicit-check-not=primal_only
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --implicit-check-not=primal_only
// RUN: sed 's/f32/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/ {enzymexla_tt_ext.primal_only = 1 : i32}//' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%b, %%peak/%%b, %%a/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%y, %%z, %%peak/tt.return %%y, %%z, %%left/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.return %%y, %%z, %%peak/%%read = tt.load %%out : !tt.ptr<f32>\n  tt.return %%y, %%z, %%read/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives

// Two selected log probabilities share a scalar shifted log normalizer.
// The maximum is independently active. The raw log may be saved only if
// the write-only destination has no derivative.
// CHECK-LABEL: tt.func @scores(
// CHECK: %[[PEAK:.*]] = "tt.reduce"
// CHECK: %[[SHIFT:.*]] = tt.splat %[[PEAK]]
// CHECK: enzyme.ignore_derivatives %[[SHIFT]]
// CHECK: %[[DEN:.*]] = math.log
// CHECK: enzyme.ignore_derivatives %[[PEAK]]
// CHECK: arith.subf {{.*}}, %[[DEN]]
// CHECK: tt.store %arg3, %[[DEN]]
// CHECK: enzyme.ignore_derivatives %[[PEAK]]
// CHECK: arith.subf {{.*}}, %[[DEN]]
// CHECK: tt.return {{.*}}, %[[PEAK]]
// KEEP-LABEL: tt.func @scores(
// KEEP: tt.return
tt.func @scores(%x: tensor<16xf32>, %a: f32, %b: f32,
                %out: !tt.ptr<f32> {enzymexla_tt_ext.primal_only = 1 : i32})
    -> (f32, f32, f32) {
  %peak = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%u: f32, %v: f32):
    %m = arith.maxnumf %u, %v : f32
    tt.reduce.return %m : f32
  }) : (tensor<16xf32>) -> f32
  %shift = tt.splat %peak : f32 -> tensor<16xf32>
  %centered = arith.subf %x, %shift : tensor<16xf32>
  %exp = math.exp %centered : tensor<16xf32>
  %total = "tt.reduce"(%exp) <{axis = 0 : i32}> ({
  ^bb0(%u: f32, %v: f32):
    %s = arith.addf %u, %v : f32
    tt.reduce.return %s : f32
  }) : (tensor<16xf32>) -> f32
  %log = math.log %total : f32
  %left = arith.subf %a, %peak : f32
  %y = arith.subf %left, %log : f32
  tt.store %out, %log : !tt.ptr<f32>
  %right = arith.subf %b, %peak : f32
  %z = arith.subf %right, %log : f32
  tt.return %y, %z, %peak : f32, f32, f32
}
