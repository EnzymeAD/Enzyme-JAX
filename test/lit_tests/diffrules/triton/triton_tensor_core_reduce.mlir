// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=chain tensor-core-reduce=true" | FileCheck %s --check-prefix=CHAIN
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=chain tensor-core-reduce=true top_down=true" | FileCheck %s --check-prefix=CHAIN
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=chain" | FileCheck %s --check-prefix=DEFAULT
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scaled tensor-core-reduce=true" | FileCheck %s --check-prefixes=DEFAULT,SCALED
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=keep tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="tensor-core-reduce=true" 2>&1 | FileCheck %s --check-prefix=ERROR

// ERROR: tensor-core-reduce requires a function name

// A causal dQ pullback reduces the diagonal tile and then the prefix.
// Keep the FP32 carry across both loops and the final rescale.
// DEFAULT-LABEL: tt.func @chain(
// DEFAULT: scf.for {{.*}} -> (tensor<16x64xf16>)
// DEFAULT: tt.dot {{.*}} : tensor<16x32xf32> * tensor<32x64xf32>
// CHAIN-LABEL: tt.func @chain(
// CHAIN: %[[INIT:.*]] = arith.extf %arg2 : tensor<16x64xf16> to tensor<16x64xf32>
// CHAIN: %[[FIRST:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (tensor<16x64xf32>)
// CHAIN: %[[X:.*]] = arith.truncf %arg0 : tensor<16x32xf32> to tensor<16x32xf16>
// CHAIN: %[[D:.*]] = tt.dot %[[X]], %arg1, {{.*}} : tensor<16x32xf16> * tensor<32x64xf16> -> tensor<16x64xf32>
// CHAIN: %[[SUM:.*]] = arith.addf %[[ACC]], %[[D]] fastmath<fast> : tensor<16x64xf32>
// CHAIN: scf.yield %[[SUM]]
// CHAIN: tt.num_stages = 2
// CHAIN-NOT: arith.truncf
// CHAIN: %[[SECOND:.*]]:2 = scf.for {{.*}} iter_args({{.*}} = %[[FIRST]], {{.*}}) -> (tensor<16x64xf32>, i32)
// CHAIN: tt.dot {{.*}} : tensor<16x32xf16> * tensor<32x64xf16> -> tensor<16x64xf32>
// CHAIN: scf.yield {{.*}} : tensor<16x64xf32>, i32
// CHAIN-NOT: arith.truncf
// CHAIN: %[[RESCALED:.*]] = arith.mulf %[[SECOND]]#0, %arg3
// CHAIN: arith.truncf %[[RESCALED]] : tensor<16x64xf32> to tensor<16x64xf16>
// CHAIN: tt.return {{.*}}, %[[SECOND]]#1
tt.func @chain(%a: tensor<16x32xf32>, %b: tensor<32x64xf16>, %init: tensor<16x64xf16>, %scale: tensor<16x64xf32>, %n: i32) -> (tensor<16x64xf16>, i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<16x64xf32>
  %x = arith.extf %b : tensor<32x64xf16> to tensor<32x64xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %init) -> (tensor<16x64xf16>) : i32 {
    %d = tt.dot %a, %x, %zero : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>
    %t = arith.truncf %d : tensor<16x64xf32> to tensor<16x64xf16>
    %next = arith.addf %s, %t fastmath<fast> : tensor<16x64xf16>
    scf.yield %next : tensor<16x64xf16>
  } {tt.num_stages = 2 : i32}
  %q:2 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %r, %other = %n) -> (tensor<16x64xf16>, i32) : i32 {
    %d = tt.dot %a, %x, %zero : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>
    %count = arith.addi %i, %other : i32
    %t = arith.truncf %d : tensor<16x64xf32> to tensor<16x64xf16>
    %next = arith.addf %t, %s : tensor<16x64xf16>
    scf.yield %next, %count : tensor<16x64xf16>, i32
  }
  %wide = arith.extf %q#0 : tensor<16x64xf16> to tensor<16x64xf32>
  %scaled = arith.mulf %wide, %scale : tensor<16x64xf32>
  %result = arith.truncf %scaled : tensor<16x64xf32> to tensor<16x64xf16>
  tt.return %result, %q#1 : tensor<16x64xf16>, i32
}

// Both sides can be scaled. Preserve a separate narrow consumer of a
// truncated dot when both inputs already came from that precision.
// SCALED-LABEL: tt.func @scaled(
// SCALED: scf.for {{.*}} -> (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xbf16>)
// SCALED: %[[D:.*]] = tt.dot %arg0, %arg1, {{.*}} : tensor<16x16xbf16> * tensor<16x16xbf16>
// SCALED: %[[T:.*]] = arith.truncf %[[D]] : tensor<16x16xf32> to tensor<16x16xbf16>
// SCALED: arith.mulf {{.*}} : tensor<16x16xf32>
// SCALED: arith.mulf {{.*}}, %[[D]] : tensor<16x16xf32>
// SCALED: arith.addf {{.*}} : tensor<16x16xf32>
// SCALED: tt.dot {{.*}} : tensor<16x16xbf16> * tensor<16x16xbf16>
// SCALED: arith.mulf {{.*}} : tensor<16x16xf32>
// SCALED: arith.addf {{.*}} : tensor<16x16xf32>
// SCALED: scf.yield {{.*}}, %[[T]] : tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xbf16>
// SCALED-COUNT-2: arith.truncf {{.*}} : tensor<16x16xf32> to tensor<16x16xbf16>
// SCALED: tt.return
tt.func @scaled(%a: tensor<16x16xbf16>, %b: tensor<16x16xbf16>, %f: tensor<16x16xf32>, %n: index) -> (tensor<16x16xbf16>, tensor<16x16xbf16>, tensor<16x16xbf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %q:3 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %a, %t = %b, %v = %b) -> (tensor<16x16xbf16>, tensor<16x16xbf16>, tensor<16x16xbf16>) {
    %x = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
    %y = arith.extf %b : tensor<16x16xbf16> to tensor<16x16xf32>
    %d = tt.dot %x, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %z = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xbf16>
    %left = arith.mulf %v, %s : tensor<16x16xbf16>
    %right = arith.mulf %a, %z : tensor<16x16xbf16>
    %sum = arith.addf %right, %left : tensor<16x16xbf16>
    %d2 = tt.dot %x, %f, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %p = arith.mulf %d2, %f : tensor<16x16xf32>
    %half = arith.truncf %p : tensor<16x16xf32> to tensor<16x16xbf16>
    %next = arith.addf %t, %half : tensor<16x16xbf16>
    scf.yield %sum, %next, %z : tensor<16x16xbf16>, tensor<16x16xbf16>, tensor<16x16xbf16>
  }
  tt.return %q#0, %q#1, %q#2 : tensor<16x16xbf16>, tensor<16x16xbf16>, tensor<16x16xbf16>
}

// A standalone dot, an accumulator-dependent dot, an observed sum, a
// shared FP32 dot and an unrelated FP16 loop carry must all stay intact.
// KEEP-LABEL: tt.func @keep(
// KEEP: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// KEEP: scf.for {{.*}} -> (tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>)
// KEEP-COUNT-3: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// KEEP: scf.yield {{.*}} : tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>
tt.func @keep(%a: tensor<16x16xf16>, %b: tensor<16x16xf32>, %n: index) -> (tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xf16> to tensor<16x16xf32>
  %outside = tt.dot %x, %b, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %init = arith.truncf %outside : tensor<16x16xf32> to tensor<16x16xf16>
  %r:4 = scf.for %i = %c0 to %n step %c1 iter_args(%p = %init, %q = %a, %r0 = %a, %v = %a) -> (tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>) {
    %e = arith.extf %p : tensor<16x16xf16> to tensor<16x16xf32>
    %d = tt.dot %e, %b, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %t = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xf16>
    %p1 = arith.addf %p, %t : tensor<16x16xf16>
    %g = tt.dot %x, %d, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %h = arith.truncf %g : tensor<16x16xf32> to tensor<16x16xf16>
    %q1 = arith.addf %q, %h : tensor<16x16xf16>
    %l = tt.dot %x, %b, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %m = arith.truncf %l : tensor<16x16xf32> to tensor<16x16xf16>
    %r1 = arith.addf %r0, %m : tensor<16x16xf16>
    %f = arith.addf %l, %b : tensor<16x16xf32>
    %j = arith.truncf %f : tensor<16x16xf32> to tensor<16x16xf16>
    %w = arith.addf %q1, %j : tensor<16x16xf16>
    scf.yield %p1, %q1, %r1, %w : tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>
  }
  tt.return %r#0, %r#1, %r#2, %r#3 : tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>
}

// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=forward outfn=rev argTys=enzyme_active,enzyme_const,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev tensor-core-reduce=true" --canonicalize | FileCheck %s --check-prefix=AD
// AD-LABEL: tt.func private @rev(
// AD: %[[R:.*]] = scf.for {{.*}} -> (tensor<16x32xf32>)
// AD: %[[B:.*]] = tt.trans %arg1
// AD: %[[A:.*]] = arith.truncf %arg3 : tensor<16x64xf32> to tensor<16x64xf16>
// AD: %[[DOT:.*]] = tt.dot %[[A]], %[[B]], {{.*}} : tensor<16x64xf16> * tensor<64x32xf16> -> tensor<16x32xf32>
// AD: arith.addf {{.*}}, %[[DOT]] fastmath<fast> : tensor<16x32xf32>
// AD: scf.yield {{.*}} : tensor<16x32xf32>
// AD: arith.truncf %[[R]] : tensor<16x32xf32> to tensor<16x32xf16>
// AD: tt.return
tt.func @forward(%a: tensor<16x32xf16>, %b: tensor<32x64xf16>, %n: i32) -> tensor<16x64xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<16x64xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero) -> (tensor<16x64xf32>) : i32 {
    %d = tt.dot %a, %b, %s : tensor<16x32xf16> * tensor<32x64xf16> -> tensor<16x64xf32>
    scf.yield %d : tensor<16x64xf32>
  }
  tt.return %r : tensor<16x64xf32>
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=gated_pair tensor-core-reduce=true" | FileCheck %s --check-prefix=PAIR
// A value loop and a key loop accumulate dBeta. The narrow sum and
// gated product are also used for dV and dK, respectively.
// PAIR-LABEL: tt.func @gated_pair(
// PAIR: %[[V:.*]]:2 = scf.for {{.*}} -> (tensor<16x16xf32>, tensor<16x16xf16>)
// PAIR: %[[VD0:.*]] = tt.dot %arg0, %arg1,
// PAIR: %[[VD1:.*]] = tt.dot %arg1, %arg0,
// PAIR: %[[NARROW:.*]] = arith.addf {{.*}} : tensor<16x16xf16>
// PAIR: arith.addf %[[VD0]], %[[VD1]] : tensor<16x16xf32>
// PAIR: arith.mulf {{.*}} : tensor<16x16xf32>
// PAIR: scf.yield {{.*}}, %[[NARROW]] : tensor<16x16xf32>, tensor<16x16xf16>
// PAIR: %[[K:.*]]:2 = scf.for {{.*}} iter_args({{.*}} = %[[V]]#0, {{.*}}) -> (tensor<16x16xf32>, tensor<16x16xf16>)
// PAIR: %[[KD0:.*]] = tt.dot %arg0, %arg1,
// PAIR: %[[KD1:.*]] = tt.dot %arg1, %arg0,
// PAIR: arith.mulf %arg2, {{.*}} : tensor<16x16xf32>
// PAIR: %[[LOW:.*]] = arith.truncf {{.*}} : tensor<16x16xf32> to tensor<16x16xf16>
// PAIR: %[[HIGH:.*]] = arith.addf %[[KD0]], %[[KD1]] : tensor<16x16xf32>
// PAIR: arith.mulf %arg2, %[[HIGH]] : tensor<16x16xf32>
// PAIR: arith.mulf {{.*}} : tensor<16x16xf32>
// PAIR: scf.yield {{.*}}, %[[LOW]] : tensor<16x16xf32>, tensor<16x16xf16>
// PAIR: arith.truncf %[[K]]#0
// PAIR: tt.return {{.*}}, %[[V]]#1, %[[K]]#1
tt.func @gated_pair(%a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %gate: tensor<16x16xf32>, %n: index) -> (tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xf16> to tensor<16x16xf32>
  %y = arith.extf %b : tensor<16x16xf16> to tensor<16x16xf32>
  %v:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %a, %other = %b) -> (tensor<16x16xf16>, tensor<16x16xf16>) {
    %d0 = tt.dot %x, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %d1 = tt.dot %y, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %t0 = arith.truncf %d0 : tensor<16x16xf32> to tensor<16x16xf16>
    %t1 = arith.truncf %d1 : tensor<16x16xf32> to tensor<16x16xf16>
    %sum = arith.addf %t0, %t1 : tensor<16x16xf16>
    %dv = arith.mulf %sum, %a : tensor<16x16xf16>
    %next = arith.addf %acc, %dv : tensor<16x16xf16>
    scf.yield %next, %sum : tensor<16x16xf16>, tensor<16x16xf16>
  }
  %k:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %v#0, %other = %b) -> (tensor<16x16xf16>, tensor<16x16xf16>) {
    %d0 = tt.dot %x, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %d1 = tt.dot %y, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %t0 = arith.truncf %d0 : tensor<16x16xf32> to tensor<16x16xf16>
    %t1 = arith.truncf %d1 : tensor<16x16xf32> to tensor<16x16xf16>
    %sum = arith.addf %t0, %t1 : tensor<16x16xf16>
    %wide = arith.extf %sum : tensor<16x16xf16> to tensor<16x16xf32>
    %decay = arith.mulf %gate, %wide : tensor<16x16xf32>
    %low = arith.truncf %decay : tensor<16x16xf32> to tensor<16x16xf16>
    %dk = arith.mulf %low, %b : tensor<16x16xf16>
    %next = arith.addf %dk, %acc : tensor<16x16xf16>
    scf.yield %next, %low : tensor<16x16xf16>, tensor<16x16xf16>
  }
  tt.return %k#0, %v#1, %k#1 : tensor<16x16xf16>, tensor<16x16xf16>, tensor<16x16xf16>
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=lanes tensor-core-reduce=true" | FileCheck %s --check-prefix=LANES
// LANES-LABEL: tt.func @lanes(
// LANES: %[[L:.*]] = scf.for {{.*}} -> (tensor<16x16xf32>)
// LANES: %[[CAST:.*]] = arith.truncf %[[L]]
// LANES: "tt.reduce"(%[[CAST]])
// LANES: arith.mulf {{.*}} : bf16
// LANES: tt.return
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=final_sum tensor-core-reduce=true" | FileCheck %s --check-prefix=FINAL
// FINAL-LABEL: tt.func @final_sum(
// FINAL: %[[L:.*]] = scf.for {{.*}} -> (tensor<16x16xf32>)
// FINAL: %[[R:.*]] = "tt.reduce"(%[[L]])
// FINAL: arith.addf {{.*}} : f32
// FINAL: tt.reduce.return {{.*}} : f32
// FINAL: %[[HALF:.*]] = arith.truncf %[[R]] : tensor<16xf32> to tensor<16xbf16>
// FINAL: tt.return %[[HALF]]
tt.func @final_sum(%a: tensor<16x16xbf16>, %b: tensor<16x16xf32>, %n: index) -> tensor<16xbf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %a) -> (tensor<16x16xbf16>) {
    %d = tt.dot %x, %b, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %t = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xbf16>
    %next = arith.addf %s, %t : tensor<16x16xbf16>
    scf.yield %next : tensor<16x16xbf16>
  }
  %sum = "tt.reduce"(%r) <{axis = 1 : i32}> ({
  ^bb0(%a0: bf16, %a1: bf16):
    %total = arith.addf %a0, %a1 : bf16
    tt.reduce.return %total : bf16
  }) : (tensor<16x16xbf16>) -> tensor<16xbf16>
  tt.return %sum : tensor<16xbf16>
}

tt.func @lanes(%a: tensor<16x16xbf16>, %b: tensor<16x16xf32>, %n: index) -> tensor<16xbf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %a) -> (tensor<16x16xbf16>) {
    %d = tt.dot %x, %b, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %t = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xbf16>
    %next = arith.addf %s, %t : tensor<16x16xbf16>
    scf.yield %next : tensor<16x16xbf16>
  }
  %sum = "tt.reduce"(%r) <{axis = 1 : i32}> ({
  ^bb0(%a0: bf16, %a1: bf16):
    %total = arith.mulf %a0, %a1 : bf16
    tt.reduce.return %total : bf16
  }) : (tensor<16x16xbf16>) -> tensor<16xbf16>
  tt.return %sum : tensor<16xbf16>
}
