// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/%%raw = arith.addf %%log, %%m/%%target = arith.subf %%one, %%m : f32\n    %%raw = arith.subf %%target, %%log/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=LOGP
// RUN: sed 's/%%raw = arith.addf %%log, %%m/%%target = arith.subf %%one, %%m : f32\n    %%raw = arith.subf %%target, %%log/;s/tt.store %extra, %%m /tt.store %extra, %%target /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/math.log /math.log2 /;s/math.exp /math.exp2 /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/%%m, %%empty/%%empty, %%m/;s/%%log, %%m/%%m, %%log/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=SWAP
// RUN: sed 's/math.log /math.log2 /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%none, %%zero, %%m/%%none, %%zero, %%one/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.store %extra, %m /tt.store %extra, %%sum /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%log, %m : f32/%log, %%safe : f32/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/1.000000e+00/2.000000e+00/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed '/^    tt.store %extra/d' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=guarded outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt --lower-enzyme-triton --canonicalize | FileCheck %s --check-prefix=REV
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=guarded outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_dup mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt --lower-enzyme-triton --canonicalize | FileCheck %s --check-prefix=ALSO

// SWAP-LABEL: tt.func public @guarded(
// SWAP-COUNT-2: enzyme.ignore_derivatives
// The selected log probability subtracts its shift before the logarithm.
// Preserve that ordering and keep the gradient of an independent max use.
// LOGP-LABEL: tt.func public @guarded(
// LOGP: %[[MAX:.*]] = "tt.reduce"
// LOGP: enzyme.ignore_derivatives
// LOGP: %[[LOG:.*]] = math.log
// LOGP: %[[DET:.*]] = enzyme.ignore_derivatives %[[MAX]] : f32
// LOGP: %[[TARGET:.*]] = arith.subf %{{.*}}, %[[DET]] : f32
// LOGP: arith.subf %[[TARGET]], %[[LOG]] : f32
// LOGP: tt.store %{{.*}}, %[[MAX]] : !tt.ptr<f32>
// KEEP-LABEL: tt.func public @guarded(
// CHECK-LABEL: tt.func public @guarded(
// CHECK: %[[MAX:.*]] = "tt.reduce"
// CHECK: arith.cmpf oeq, %[[MAX]],
// CHECK: arith.select
// CHECK: enzyme.ignore_derivatives
// CHECK: arith.subf
// CHECK: math.log
// CHECK: %[[DET:.*]] = enzyme.ignore_derivatives %[[MAX]] : f32
// CHECK: arith.addf %{{.*}}, %[[DET]]
// CHECK: arith.select
// CHECK: tt.store
// CHECK: tt.store %{{.*}}, %[[MAX]] : !tt.ptr<f32>
// ALSO-LABEL: tt.func {{.*}}@diff(
// ALSO: arith.uitofp
// ALSO: tt.return
// REV-LABEL: tt.func {{.*}}@diff(
// REV-COUNT-2: "tt.reduce"
// REV-NOT: "tt.reduce"
// REV-NOT: arith.uitofp
// REV: tt.return
module {
  tt.func public @guarded(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>, %extra: !tt.ptr<f32>) {
    %offset = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %base = tt.splat %x : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %q = tt.addptr %base, %offset : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %row = tt.load %q : tensor<32x!tt.ptr<f32>>
    %empty = arith.constant 0xFF800000 : f32
    %zero = arith.constant 0.000000e+00 : f32
    %one = arith.constant 1.000000e+00 : f32
    %m = "tt.reduce"(%row) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.maxnumf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<32xf32>) -> f32
    %none = arith.cmpf oeq, %m, %empty : f32
    %safe = arith.select %none, %zero, %m : f32
    %shift = tt.splat %safe : f32 -> tensor<32xf32>
    %center = arith.subf %row, %shift : tensor<32xf32>
    %exp = math.exp %center : tensor<32xf32>
    %sum = "tt.reduce"(%exp) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<32xf32>) -> f32
    %den = arith.select %none, %one, %sum : f32
    %log = math.log %den : f32
    %raw = arith.addf %log, %m : f32
    %lse = arith.select %none, %empty, %raw : f32
    tt.store %out, %lse : !tt.ptr<f32>
    tt.store %extra, %m : !tt.ptr<f32>
    tt.return
  }
}
