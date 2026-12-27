// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=updates gradient-args=0,1,2 gradient-grid=2,1,1 tensor-core-reduce=true" --cse | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=updates gradient-args=0,1,2 gradient-grid=2,1,1" | FileCheck %s --check-prefix=OFF
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=updates tensor-core-reduce=true" | FileCheck %s --check-prefix=OFF
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=keep gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP

// dK and dQ are FP32, dH is BF16. The three updates still contend.
// CHECK-LABEL: tt.func @updates(
// CHECK: %[[S:.*]] = arith.truncf %arg5 : tensor<16x16xf32> to tensor<16x16xbf16>
// CHECK: %[[K:.*]] = tt.dot %arg3, %[[S]],
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[K]] :
// CHECK: %[[Q0:.*]] = tt.dot %[[S]], %arg4,
// CHECK: %[[Q1:.*]] = tt.dot %arg4, %[[S]],
// CHECK: %[[Q:.*]] = arith.addf %[[Q0]], %[[Q1]] fastmath<fast> : tensor<16x16xf32>
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[Q]] :
// CHECK: %[[H:.*]] = tt.dot %arg4, %arg3,
// CHECK: %[[LOW:.*]] = arith.truncf %[[H]] : tensor<16x16xf32> to tensor<16x16xbf16>
// CHECK: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[LOW]] :
// OFF-LABEL: tt.func @updates(
// OFF: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// OFF: arith.addf {{.*}} : tensor<16x16xbf16>
// OFF: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
tt.func @updates(%dk: !tt.ptr<f32>, %dq: !tt.ptr<f32>, %dh: !tt.ptr<bf16>, %a: tensor<16x16xbf16>, %b: tensor<16x16xbf16>, %s: tensor<16x16xf32>) {
  %pk = tt.splat %dk : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %pq = tt.splat %dq : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %ph = tt.splat %dh : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
  %y = arith.extf %b : tensor<16x16xbf16> to tensor<16x16xf32>
  %k = tt.dot %x, %s, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %kl = arith.truncf %k : tensor<16x16xf32> to tensor<16x16xbf16>
  %kw = arith.extf %kl : tensor<16x16xbf16> to tensor<16x16xf32>
  %u = tt.atomic_rmw fadd, relaxed, gpu, %pk, %kw : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
  %q0 = tt.dot %s, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %q1 = tt.dot %y, %s, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %l = arith.truncf %q0 : tensor<16x16xf32> to tensor<16x16xbf16>
  %r = arith.truncf %q1 : tensor<16x16xf32> to tensor<16x16xbf16>
  %q = arith.addf %l, %r fastmath<fast> : tensor<16x16xbf16>
  %qw = arith.extf %q : tensor<16x16xbf16> to tensor<16x16xf32>
  %v = tt.atomic_rmw fadd, relaxed, gpu, %pq, %qw : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
  %h = tt.dot %y, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %hl = arith.truncf %h : tensor<16x16xf32> to tensor<16x16xbf16>
  %w = tt.atomic_rmw fadd, relaxed, gpu, %ph, %hl : (tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xbf16>) -> tensor<16x16xbf16>
  tt.return
}

// A shared rounded value and a live atomic result must stay intact.
// KEEP-LABEL: tt.func @keep(
// KEEP-COUNT-2: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// KEEP: tt.return
tt.func @keep(%p: !tt.ptr<f16>, %a: tensor<16x16xf16>, %b: tensor<16x16xf32>) -> (tensor<16x16xf16>, tensor<16x16xf16>) {
  %ptr = tt.splat %p : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xf16> to tensor<16x16xf32>
  %one = tt.dot %x, %b, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %shared = arith.truncf %one : tensor<16x16xf32> to tensor<16x16xf16>
  %unused = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %shared : (tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>) -> tensor<16x16xf16>
  %two = tt.dot %b, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %term = arith.truncf %two : tensor<16x16xf32> to tensor<16x16xf16>
  %live = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %term : (tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>) -> tensor<16x16xf16>
  tt.return %shared, %live : tensor<16x16xf16>, tensor<16x16xf16>
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=SCAN
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan gradient-args=0,1 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" --cse | FileCheck %s --check-prefix=CARRIED
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scan gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" --cse | FileCheck %s --check-prefix=LEFT
// dH is used on both sides of gradient dots, as an accumulator and in an
// unrelated FP32 computation. Only the selected gradient products may round it.
// SCAN-LABEL: tt.func @scan(
// SCAN: scf.for
// SCAN-COUNT-2: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// CARRIED-LABEL: tt.func @scan(
// CARRIED: scf.for {{.*}} iter_args(%[[STATE:.*]] = %arg3) -> (tensor<16x16xf32>)
// CARRIED: %[[LOW:.*]] = arith.truncf %[[STATE]] : tensor<16x16xf32> to tensor<16x16xbf16>
// CARRIED: tt.dot %[[LOW]], %arg2, {{.*}} -> tensor<16x16xf32>
// CARRIED: tt.dot %arg2, %[[LOW]], {{.*}} -> tensor<16x16xf32>
// CARRIED: %[[ACC:.*]] = tt.dot %arg2, %arg2, %[[STATE]]
// CARRIED: %[[EXTRA:.*]] = arith.mulf %[[STATE]], %arg3 : tensor<16x16xf32>
// CARRIED: arith.addf %[[ACC]], %[[EXTRA]] : tensor<16x16xf32>
// LEFT-LABEL: tt.func @scan(
// LEFT: %[[X:.*]] = arith.extf %arg2
// LEFT: %[[LOW:.*]] = arith.truncf %[[STATE:.*]] : tensor<16x16xf32> to tensor<16x16xbf16>
// LEFT: tt.dot %[[LOW]], %arg2,
// LEFT: tt.dot %[[X]], %[[STATE]],
tt.func @scan(%p: !tt.ptr<bf16>, %q: !tt.ptr<bf16>, %a: tensor<16x16xbf16>, %init: tensor<16x16xf32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %ptr = tt.splat %p : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
  %other = tt.splat %q : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%state = %init) -> tensor<16x16xf32> : i32 {
    %d = tt.dot %state, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %v = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xbf16>
    %unused = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %v : (tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xbf16>) -> tensor<16x16xbf16>
    %d2 = tt.dot %x, %state, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %v2 = arith.truncf %d2 : tensor<16x16xf32> to tensor<16x16xbf16>
    %unused2 = tt.atomic_rmw fadd, relaxed, gpu, %other, %v2 : (tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xbf16>) -> tensor<16x16xbf16>
    %acc = tt.dot %a, %a, %state : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
    %scale = arith.mulf %state, %init : tensor<16x16xf32>
    %next = arith.addf %acc, %scale : tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  tt.return
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scaled gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=SCALE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scaled gradient-args=1 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=OTHER
// A nested loop captures scale * extend(truncate(dO @ V.T)).
// SCALE-LABEL: tt.func @scaled(
// SCALE: %[[S:.*]] = tt.dot %arg2, %arg3,
// SCALE-NOT: arith.truncf
// SCALE: %[[DS:.*]] = arith.mulf %[[S]], %arg4
// SCALE: scf.for
// SCALE: %[[L:.*]] = arith.truncf %[[DS]]
// SCALE: %[[K:.*]] = tt.dot %arg3, %[[L]],
// SCALE: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[K]] :
// OTHER-LABEL: tt.func @scaled(
// OTHER: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// OTHER: arith.truncf
// OTHER: arith.extf
// OTHER: arith.mulf
tt.func @scaled(%dk: !tt.ptr<f32>, %other: !tt.ptr<f32>, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %scale: tensor<16x16xf32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %pk = tt.splat %dk : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xf16> to tensor<16x16xf32>
  %y = arith.extf %b : tensor<16x16xf16> to tensor<16x16xf32>
  %s = tt.dot %x, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %low = arith.truncf %s : tensor<16x16xf32> to tensor<16x16xf16>
  %wide = arith.extf %low : tensor<16x16xf16> to tensor<16x16xf32>
  %ds = arith.mulf %wide, %scale : tensor<16x16xf32>
  scf.for %i = %c0 to %n step %c1 : i32 {
    %k = tt.dot %y, %ds, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %kl = arith.truncf %k : tensor<16x16xf32> to tensor<16x16xf16>
    %kw = arith.extf %kl : tensor<16x16xf16> to tensor<16x16xf32>
    %u = tt.atomic_rmw fadd, relaxed, gpu, %pk, %kw : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
  }
  tt.return
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=paired gradient-args=0,1 gradient-grid=2,1,1 tensor-core-reduce=true" --cse | FileCheck %s --check-prefix=BOTH
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=paired gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=ONE
// Both products use the narrowed state. The carried state and all three
// multiplications stay wide, including the scale feeding a third result.
// BOTH-LABEL: tt.func @paired(
// BOTH: scf.for {{.*}} iter_args(%[[STATE:.*]] = %arg4) -> (tensor<16x16xf32>)
// BOTH: %[[LOW:.*]] = arith.truncf %[[STATE]]
// BOTH: tt.dot %[[LOW]], %arg2,
// BOTH: %[[DV:.*]] = tt.dot %arg3, %[[LOW]],
// BOTH: arith.mulf %[[DV]], %arg4
// BOTH: arith.mulf %[[DV]], %[[STATE]]
// BOTH: arith.mulf %[[STATE]], %arg4
// BOTH-COUNT-2: tt.atomic_rmw
// ONE-LABEL: tt.func @paired(
// ONE-COUNT-2: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
tt.func @paired(%dk: !tt.ptr<bf16>, %dv: !tt.ptr<bf16>, %v: tensor<16x16xbf16>, %k: tensor<16x16xbf16>, %init: tensor<16x16xf32>, %n: i32) -> tensor<16x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %pk = tt.splat %dk : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
  %pv = tt.splat %dv : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %v : tensor<16x16xbf16> to tensor<16x16xf32>
  %y = arith.extf %k : tensor<16x16xbf16> to tensor<16x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%state = %init) -> (tensor<16x16xf32>) : i32 {
    %d0 = tt.dot %state, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %l = arith.truncf %d0 : tensor<16x16xf32> to tensor<16x16xbf16>
    %d1 = tt.dot %y, %state, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %low = arith.truncf %d1 : tensor<16x16xf32> to tensor<16x16xbf16>
    %wide = arith.extf %low : tensor<16x16xbf16> to tensor<16x16xf32>
    %dv0 = arith.mulf %wide, %init : tensor<16x16xf32>
    %dv1 = arith.truncf %dv0 : tensor<16x16xf32> to tensor<16x16xbf16>
    %gate = arith.mulf %wide, %state : tensor<16x16xf32>
    %scaled = arith.mulf %state, %init : tensor<16x16xf32>
    %a = tt.atomic_rmw fadd, relaxed, gpu, %pv, %dv1 : (tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xbf16>) -> tensor<16x16xbf16>
    %b = tt.atomic_rmw fadd, relaxed, gpu, %pk, %l : (tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xbf16>) -> tensor<16x16xbf16>
    %next = arith.addf %scaled, %gate : tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  tt.return %r : tensor<16x16xf32>
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=recurrent gradient-args=0,1,2 gradient-grid=2,1,1 tensor-core-reduce=true" --cse | FileCheck %s --check-prefix=REC
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=recurrent gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" --cse | FileCheck %s --check-prefix=PARTIAL
// Two pairs share the FP32 carry and the negated local gradient respectively.
// Only the gradient written to a BF16 buffer needs a final truncation.
// REC-LABEL: tt.func @recurrent(
// REC: scf.for {{.*}} iter_args(%[[H:.*]] = %arg5)
// REC: %[[LOW:.*]] = arith.truncf %[[H]]
// REC: %[[DK:.*]] = tt.dot %[[LOW]], %arg3,
// REC: %[[DV:.*]] = tt.dot %arg4, %[[LOW]],
// REC: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[DK]] :
// REC: %[[S:.*]] = arith.mulf %[[DV]], %arg5
// REC: %[[U:.*]] = arith.addf %[[S]],
// REC: %[[G:.*]] = arith.subf {{.*}}, %[[U]]
// REC: %[[DU:.*]] = arith.truncf %[[U]]
// REC: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[DU]] :
// REC: %[[GLOW:.*]] = arith.truncf %[[G]]
// REC: %[[DW:.*]] = tt.dot %[[GLOW]], %arg4,
// REC: %[[DH:.*]] = tt.dot %arg3, %[[GLOW]],
// REC: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[DW]] :
// REC: %[[DHADD:.*]] = arith.addf {{.*}}, %[[DH]] : tensor<16x16xf32>
// REC: %[[DECAY:.*]] = arith.mulf %[[H]], %arg5
// REC: %[[NEXT:.*]] = arith.addf %[[DECAY]], %[[DHADD]] : tensor<16x16xf32>
// REC: scf.yield %[[NEXT]]
// PARTIAL-LABEL: tt.func @recurrent(
// PARTIAL-COUNT-4: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
tt.func @recurrent(%dk: !tt.ptr<f32>, %du: !tt.ptr<bf16>, %dw: !tt.ptr<f32>, %a: tensor<16x16xbf16>, %b: tensor<16x16xbf16>, %init: tensor<16x16xf32>, %n: i32) -> tensor<16x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %pk = tt.splat %dk : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %pu = tt.splat %du : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
  %pw = tt.splat %dw : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
  %y = arith.extf %b : tensor<16x16xbf16> to tensor<16x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%state = %init) -> (tensor<16x16xf32>) : i32 {
    %k = tt.dot %state, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %kl = arith.truncf %k : tensor<16x16xf32> to tensor<16x16xbf16>
    %v = tt.dot %y, %state, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %vl = arith.truncf %v : tensor<16x16xf32> to tensor<16x16xbf16>
    %kw = arith.extf %kl : tensor<16x16xbf16> to tensor<16x16xf32>
    %ak = tt.atomic_rmw fadd, relaxed, gpu, %pk, %kw : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
    %vw = arith.extf %vl : tensor<16x16xbf16> to tensor<16x16xf32>
    %scaled = arith.mulf %vw, %init : tensor<16x16xf32>
    %u = arith.addf %scaled, %x : tensor<16x16xf32>
    %g = arith.subf %zero, %u : tensor<16x16xf32>
    %ul = arith.truncf %u : tensor<16x16xf32> to tensor<16x16xbf16>
    %au = tt.atomic_rmw fadd, relaxed, gpu, %pu, %ul : (tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xbf16>) -> tensor<16x16xbf16>
    %w = tt.dot %g, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %wl = arith.truncf %w : tensor<16x16xf32> to tensor<16x16xbf16>
    %h = tt.dot %x, %g, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %hl = arith.truncf %h : tensor<16x16xf32> to tensor<16x16xbf16>
    %ww = arith.extf %wl : tensor<16x16xbf16> to tensor<16x16xf32>
    %aw = tt.atomic_rmw fadd, relaxed, gpu, %pw, %ww : (tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>) -> tensor<16x16xf32>
    %low = arith.addf %b, %hl : tensor<16x16xbf16>
    %wide = arith.extf %low : tensor<16x16xbf16> to tensor<16x16xf32>
    %decay = arith.mulf %state, %init : tensor<16x16xf32>
    %next = arith.addf %decay, %wide : tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  tt.return %r : tensor<16x16xf32>
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" --cse | FileCheck %s --check-prefix=TILES
// A fused chunk contributes two products to each gradient. The decay can
// scale one dot before the sum (dV), or scale the whole sum (dQ).
// TILES-LABEL: tt.func @tiles(
// TILES: %[[A:.*]] = tt.dot %arg1, %arg2,
// TILES: %[[G:.*]] = arith.mulf %[[A]], %arg3
// TILES: %[[B:.*]] = tt.dot %arg2, %arg1,
// TILES: %[[S:.*]] = arith.addf %[[G]], %[[B]] fastmath<fast> : tensor<16x16xf32>
// TILES: %[[OUT:.*]] = arith.mulf %arg3, %[[S]]
// TILES: %[[LOW:.*]] = arith.truncf %[[OUT]] : tensor<16x16xf32> to tensor<16x16xbf16>
// TILES: tt.atomic_rmw fadd, relaxed, gpu, {{.*}}, %[[LOW]] :
// TILES: arith.addf {{.*}} : tensor<16x16xbf16>
// TILES: tt.atomic_rmw
tt.func @tiles(%p: !tt.ptr<bf16>, %a: tensor<16x16xbf16>, %b: tensor<16x16xbf16>, %scale: tensor<16x16xf32>) {
  %ptr = tt.splat %p : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
  %y = arith.extf %b : tensor<16x16xbf16> to tensor<16x16xf32>
  %u = tt.dot %x, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %ul = arith.truncf %u : tensor<16x16xf32> to tensor<16x16xbf16>
  %uw = arith.extf %ul : tensor<16x16xbf16> to tensor<16x16xf32>
  %g = arith.mulf %uw, %scale fastmath<fast> : tensor<16x16xf32>
  %gl = arith.truncf %g : tensor<16x16xf32> to tensor<16x16xbf16>
  %v = tt.dot %y, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %vl = arith.truncf %v : tensor<16x16xf32> to tensor<16x16xbf16>
  %s = arith.addf %gl, %vl fastmath<fast> : tensor<16x16xbf16>
  %sw = arith.extf %s : tensor<16x16xbf16> to tensor<16x16xf32>
  %out = arith.mulf %scale, %sw fastmath<fast> : tensor<16x16xf32>
  %low = arith.truncf %out : tensor<16x16xf32> to tensor<16x16xbf16>
  %r = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %low : (tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xbf16>) -> tensor<16x16xbf16>

  // An addition without reassociation must retain both rounding points.
  %k = tt.dot %x, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %kl = arith.truncf %k : tensor<16x16xf32> to tensor<16x16xbf16>
  %l = tt.dot %y, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %ll = arith.truncf %l : tensor<16x16xf32> to tensor<16x16xbf16>
  %strict = arith.addf %kl, %ll : tensor<16x16xbf16>
  %t = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %strict : (tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xbf16>) -> tensor<16x16xbf16>
  tt.return
}
