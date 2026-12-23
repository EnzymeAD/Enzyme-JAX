// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=score tensor-core-reduce=true" | FileCheck %s --check-prefix=SCORE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=score" | FileCheck %s --check-prefix=DEFAULT
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=diagonal tensor-core-reduce=true" | FileCheck %s --check-prefix=DIAG
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shared tensor-core-reduce=true" | FileCheck %s --check-prefix=SHARED

// dS = dO @ V.T + dZ. V already has low-precision storage.
// DEFAULT-LABEL: tt.func @score(
// DEFAULT: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// DEFAULT: arith.truncf
// DEFAULT: arith.extf
// SCORE-LABEL: tt.func @score(
// SCORE: %[[DO:.*]] = arith.truncf %arg0 : tensor<16x16xf32> to tensor<16x16xf16>
// SCORE: %[[D:.*]] = tt.dot %[[DO]], %arg1, {{.*}} : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
// SCORE-NOT: arith.truncf
// SCORE-NOT: arith.extf
// SCORE: arith.addf %[[D]], %arg2 : tensor<16x16xf32>
tt.func @score(%do: tensor<16x16xf32>, %vt: tensor<16x16xf16>, %dz: tensor<16x16xf32>, %n: i32) -> tensor<16x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %v = arith.extf %vt : tensor<16x16xf16> to tensor<16x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero) -> (tensor<16x16xf32>) : i32 {
    %d = tt.dot %do, %v, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %lo = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xf16>
    %wide = arith.extf %lo : tensor<16x16xf16> to tensor<16x16xf32>
    %ds = arith.addf %wide, %dz : tensor<16x16xf32>
    %next = arith.addf %s, %ds : tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  tt.return %r : tensor<16x16xf32>
}

// The diagonal contribution initializes the split dK or dV loop.
// Even when the loop is empty, the previous gradient must be added once.
// DIAG-LABEL: tt.func @diagonal(
// DIAG: %[[OLD:.*]] = tt.load %arg3
// DIAG: %[[X:.*]] = arith.truncf %arg1 : tensor<16x16xf32> to tensor<16x16xbf16>
// DIAG: %[[D:.*]] = tt.dot %arg0, %[[X]], {{.*}} : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
// DIAG-NOT: arith.truncf
// DIAG: %[[WIDE:.*]] = arith.extf %[[OLD]] : tensor<16x16xbf16> to tensor<16x16xf32>
// DIAG: %[[START:.*]] = arith.addf %[[WIDE]], %[[D]] : tensor<16x16xf32>
// DIAG: scf.for {{.*}} iter_args({{.*}} = %[[START]])
tt.func @diagonal(%a: tensor<16x16xbf16>, %b: tensor<16x16xf32>, %n: i32, %ptr: tensor<16x16x!tt.ptr<bf16>>) -> tensor<16x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %init = tt.load %ptr : tensor<16x16x!tt.ptr<bf16>>
  %x = arith.extf %a : tensor<16x16xbf16> to tensor<16x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero) -> (tensor<16x16xf32>) : i32 {
    %d = tt.dot %x, %b, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %lo = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xbf16>
    %start = arith.addf %init, %lo : tensor<16x16xbf16>
    %wide = arith.extf %start : tensor<16x16xbf16> to tensor<16x16xf32>
    %q = scf.for %j = %i to %n step %c1 iter_args(%acc = %wide) -> (tensor<16x16xf32>) : i32 {
      %next = arith.addf %s, %acc : tensor<16x16xf32>
      scf.yield %next : tensor<16x16xf32>
    }
    scf.yield %q : tensor<16x16xf32>
  }
  tt.return %r : tensor<16x16xf32>
}

// The rounded value escapes through another result. Leave both paths intact.
// SHARED-LABEL: tt.func @shared(
// SHARED: %[[D:.*]] = tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// SHARED: %[[T:.*]] = arith.truncf %[[D]]
// SHARED: arith.extf %[[T]]
// SHARED: scf.yield {{.*}}, %[[T]]
tt.func @shared(%a: tensor<16x16xf32>, %b: tensor<16x16xf16>, %n: i32) -> (tensor<16x16xf32>, tensor<16x16xf16>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %b : tensor<16x16xf16> to tensor<16x16xf32>
  %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero, %last = %b) -> (tensor<16x16xf32>, tensor<16x16xf16>) : i32 {
    %d = tt.dot %a, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %lo = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xf16>
    %wide = arith.extf %lo : tensor<16x16xf16> to tensor<16x16xf32>
    %ds = arith.addf %s, %wide : tensor<16x16xf32>
    scf.yield %ds, %lo : tensor<16x16xf32>, tensor<16x16xf16>
  }
  tt.return %r#0, %r#1 : tensor<16x16xf32>, tensor<16x16xf16>
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=peeled tensor-core-reduce=true" | FileCheck %s --check-prefix=PEELED
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=standalone tensor-core-reduce=true" | FileCheck %s --check-prefix=STANDALONE

// The diagonal was folded into the entry block. Its score feeds the first
// dQ contribution, which initializes the remaining sum directly.
// PEELED-LABEL: tt.func @peeled(
// PEELED: %[[S:.*]] = tt.dot {{.*}}, %arg1, {{.*}} : tensor<16x16xf16> * tensor<16x16xf16>
// PEELED: %[[DS:.*]] = arith.addf %[[S]], %arg2
// PEELED: %[[LO:.*]] = arith.truncf %[[DS]]
// PEELED: %[[DQ:.*]] = tt.dot %[[LO]], %arg1, {{.*}} : tensor<16x16xf16> * tensor<16x16xf16>
// PEELED-NOT: arith.truncf
// PEELED: scf.for {{.*}} iter_args({{.*}} = %[[DQ]])
tt.func @peeled(%do: tensor<16x16xf32>, %v: tensor<16x16xf16>, %dz: tensor<16x16xf32>, %n: i32) -> tensor<16x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %vf = arith.extf %v : tensor<16x16xf16> to tensor<16x16xf32>
  %s = tt.dot %do, %vf, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %s16 = arith.truncf %s : tensor<16x16xf32> to tensor<16x16xf16>
  %s32 = arith.extf %s16 : tensor<16x16xf16> to tensor<16x16xf32>
  %ds = arith.addf %s32, %dz : tensor<16x16xf32>
  %dq = tt.dot %ds, %vf, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %lo = arith.truncf %dq : tensor<16x16xf32> to tensor<16x16xf16>
  %wide = arith.extf %lo : tensor<16x16xf16> to tensor<16x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %wide) -> (tensor<16x16xf32>) : i32 {
    %next = arith.addf %acc, %dz : tensor<16x16xf32>
    scf.yield %next : tensor<16x16xf32>
  }
  tt.return %r : tensor<16x16xf32>
}

// STANDALONE-LABEL: tt.func @standalone(
// STANDALONE: %[[D:.*]] = tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// STANDALONE: %[[T:.*]] = arith.truncf %[[D]]
// STANDALONE: arith.extf %[[T]]
tt.func @standalone(%a: tensor<16x16xf32>, %b: tensor<16x16xf16>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %bf = arith.extf %b : tensor<16x16xf16> to tensor<16x16xf32>
  %d = tt.dot %a, %bf, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %lo = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xf16>
  %wide = arith.extf %lo : tensor<16x16xf16> to tensor<16x16xf32>
  %out = arith.addf %wide, %c : tensor<16x16xf32>
  tt.return %out : tensor<16x16xf32>
}
