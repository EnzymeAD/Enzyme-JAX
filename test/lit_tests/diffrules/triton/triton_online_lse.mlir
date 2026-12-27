// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/math.exp /math.exp2 /g;s/math.log /math.log2 /g;s/%%mass, %%scale/%%scale, %%mass/g;s/%%peak, %%old/%%old, %%peak/g;s/%%part, %%rescaled/%%rescaled, %%part/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=THREE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%mass = %%zero/%%mass = %%one/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%old = %%neg/%%old = %%zero/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/subf %%old, %%safe/subf %%safe, %%old/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/%%scale = math.exp /%%scale = math.exp2 /' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/select %%none, %%zero, %%both/select %%none, %%one, %%both/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed 's/tt.store %%extra, %%res#0/tt.store %%extra, %%res#1/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed '/^      scf.yield/i\      tt.store %%extra, %%mass : !tt.ptr<f32>' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=ignore_derivatives
// RUN: sed '/^    tt.store %%extra/d' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=online outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=diff noalias-args=0" | FileCheck %s --check-prefix=REPLAY
// RUN: sed '/^    tt.store %%extra/d' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=online outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=diff noalias-args=0 gradient-args=1 gradient-grid=1,1,1 cuda-atomic-add=true" --lower-enzyme-triton --canonicalize | FileCheck %s --check-prefix=HISTORY --implicit-check-not=ttg.global_scratch_alloc
// RUN: sed 's/constant 96 :/constant 1056 :/;/^    tt.store %%extra/d' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=online outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=diff noalias-args=0 gradient-args=1 gradient-grid=1,1,1 cuda-atomic-add=true" --lower-enzyme-triton --canonicalize | FileCheck %s --check-prefix=SCRATCH --implicit-check-not=tt.gather
// RUN: sed '/^    tt.store %%extra/d' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=online outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=diff noalias-args=0 gradient-args=1 gradient-grid=1,1,1" --lower-enzyme-triton --canonicalize | FileCheck %s --check-prefix=SCRATCH --implicit-check-not=tt.gather
// RUN: sed 's/constant 96 :/constant 32 :/;/^    tt.store %%extra/d' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=online outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=diff noalias-args=0" --lower-enzyme-triton --canonicalize | FileCheck %s --check-prefix=SINGLE --implicit-check-not=scf.for --implicit-check-not=ttg.global_scratch_alloc --implicit-check-not='enzyme.{{(init|push|pop)}}'
// RUN: sed 's/constant 96 :/constant 0 :/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s --check-prefix=EMPTY --implicit-check-not=scf.for --implicit-check-not=tt.load

// The normalization has three cancelling uses of the shift. Its running
// sum must not escape, but an independent user of the maximum is fine.
// CHECK-LABEL: tt.func public @online(
// CHECK: %[[RES:.*]]:2 = scf.for
// CHECK: %[[SCALE:.*]] = math.exp
// CHECK: %[[FACTOR:.*]] = enzyme.ignore_derivatives %[[SCALE]]
// CHECK: arith.mulf {{.*}}, %[[FACTOR]]
// CHECK: %[[ROW:.*]] = enzyme.ignore_derivatives
// CHECK: arith.subf {{.*}}, %[[ROW]]
// CHECK: scf.yield
// CHECK: %[[FINAL:.*]] = enzyme.ignore_derivatives %[[RES]]#0
// CHECK: arith.addf {{.*}}, %[[FINAL]]
// CHECK: tt.store {{.*}}, %[[RES]]#0
// THREE-LABEL: tt.func public @online(
// THREE-COUNT-3: enzyme.ignore_derivatives
// KEEP-LABEL: tt.func public @online(
// REPLAY-LABEL: tt.func {{.*}}@diff(
// REPLAY-NOT: memref<3xtensor
// REPLAY: scf.for
// REPLAY: tt.load
// REPLAY: scf.for
// REPLAY: tt.load
// REPLAY-NOT: "tt.reduce"
// REPLAY: tt.return

// Three slots fit in four lanes. Carry the final maximum back and
// fetch exactly the incoming value of each iteration, in reverse order.
// HISTORY-LABEL: tt.func private @diff(
// HISTORY: %[[F:.*]]:3 = scf.for {{.*}} -> (f32, f32, tensor<4xf32>)
// HISTORY: arith.select {{.*}} : tensor<4xi1>, tensor<4xf32>
// HISTORY: scf.yield {{.*}} : f32, f32, tensor<4xf32>
// HISTORY: scf.for {{.*}} = %[[F]]#0) -> (f32, f32)
// HISTORY: %[[G:.*]] = tt.gather %[[F]]#2[
// HISTORY: %[[IN:.*]] = tt.unsplat %[[G]]
// HISTORY: scf.yield {{.*}}, %[[IN]] : f32, f32
// HISTORY: tt.return
// SCRATCH-LABEL: tt.func private @diff(
// SCRATCH: ttg.global_scratch_alloc
// SCRATCH: scf.for
// SCRATCH: scf.for
// SCRATCH: tt.return

// A single tile needs no tape. Promoting it only after AD used to leave
// cache operations in the derivative, which Triton cannot lower.
// SINGLE-LABEL: tt.func private @diff(
// SINGLE: tt.load
// SINGLE: tt.store
// SINGLE: tt.load
// SINGLE: tt.atomic_rmw fadd
// SINGLE: tt.return
// EMPTY-LABEL: tt.func public @online(
// EMPTY: %[[NEG:.*]] = arith.constant 0xFF800000 : f32
// EMPTY: tt.store {{.*}}, %[[NEG]]
// EMPTY: tt.store {{.*}}, %[[NEG]]
// EMPTY: tt.return
module {
  tt.func public @online(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>, %extra: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : i32
    %step = arith.constant 32 : i32
    %n = arith.constant 96 : i32
    %neg = arith.constant 0xFF800000 : f32
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %lane = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %res:2 = scf.for %i = %c0 to %n step %step iter_args(%old = %neg, %mass = %zero) -> (f32, f32) : i32 {
      %p = tt.addptr %x, %i : !tt.ptr<f32>, i32
      %base = tt.splat %p : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
      %q = tt.addptr %base, %lane : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
      %row = tt.load %q : tensor<32x!tt.ptr<f32>>
      %peak = "tt.reduce"(%row) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %v = arith.maxnumf %a, %b : f32
        tt.reduce.return %v : f32
      }) : (tensor<32xf32>) -> f32
      %maximum = arith.maxnumf %peak, %old : f32
      %none = arith.cmpf oeq, %maximum, %neg : f32
      %safe = arith.select %none, %zero, %maximum : f32
      %delta = arith.subf %old, %safe : f32
      %scale = math.exp %delta : f32
      %rescaled = arith.mulf %mass, %scale : f32
      %shift = tt.splat %safe : f32 -> tensor<32xf32>
      %center = arith.subf %row, %shift : tensor<32xf32>
      %exp = math.exp %center : tensor<32xf32>
      %part = "tt.reduce"(%exp) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %v = arith.addf %a, %b : f32
        tt.reduce.return %v : f32
      }) : (tensor<32xf32>) -> f32
      %both = arith.addf %part, %rescaled : f32
      %new = arith.select %none, %zero, %both : f32
      scf.yield %maximum, %new : f32, f32
    }
    %empty = arith.cmpf oeq, %res#0, %neg : f32
    %log = math.log %res#1 : f32
    %value = arith.addf %log, %res#0 : f32
    %answer = arith.select %empty, %neg, %value : f32
    tt.store %out, %answer : !tt.ptr<f32>
    tt.store %extra, %res#0 : !tt.ptr<f32>
    tt.return
  }
}
