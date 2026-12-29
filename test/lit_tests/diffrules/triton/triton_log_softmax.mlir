// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=STRICT --implicit-check-not=ignore_derivatives --implicit-check-not=log_softmax
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=PRE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=normalize outfn=diff argTys=enzyme_dup,enzyme_dupnoneed mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt | FileCheck %s --check-prefix=REV --implicit-check-not=ignore_derivatives --implicit-check-not=log_softmax --implicit-check-not=arith.divf --implicit-check-not=arith.cmpf
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=normalize outfn=diff argTys=enzyme_dup,enzyme_dup mode=ForwardMode" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt | FileCheck %s --check-prefix=FWD --implicit-check-not=ignore_derivatives --implicit-check-not=log_softmax --implicit-check-not=arith.divf --implicit-check-not=arith.cmpf
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=PRE
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=normalize outfn=diff argTys=enzyme_dup,enzyme_dupnoneed mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt | FileCheck %s --check-prefix=REV --implicit-check-not=ignore_derivatives --implicit-check-not=log_softmax --implicit-check-not=arith.divf --implicit-check-not=arith.cmpf
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" --enzyme-wrap="infn=normalize outfn=diff argTys=enzyme_dup,enzyme_dup mode=ForwardMode" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt | FileCheck %s --check-prefix=FWD --implicit-check-not=ignore_derivatives --implicit-check-not=log_softmax --implicit-check-not=arith.divf --implicit-check-not=arith.cmpf
// RUN: sed 's/f32/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=STRICT --implicit-check-not=ignore_derivatives --implicit-check-not=log_softmax

// The two axes in one iteration of FLA Sinkhorn.
// STRICT-LABEL: tt.func public @normalize(
// STRICT: math.log2
// STRICT: math.log2
// PRE-LABEL: tt.func public @normalize(
// PRE: enzyme.ignore_derivatives
// PRE: enzymexla_tt_ext.log_softmax {{.*}} <axis = 0, base2 = true>
// PRE: enzyme.ignore_derivatives
// PRE: enzymexla_tt_ext.log_softmax {{.*}} <axis = 1, base2 = true>

// J dx = dx - sum(exp2(y) * dx).
// FWD-LABEL: tt.func private @diff(
// FWD: scf.for
// FWD: math.log2
// FWD: %[[Y:.*]] = arith.subf
// FWD: %[[P:.*]] = math.exp2 %[[Y]]
// FWD: %[[DX:.*]] = arith.mulf %[[P]], %[[SEED:.*]] :
// FWD: "tt.reduce"(%[[DX]]) <{axis = 0
// FWD: %[[NEXT:.*]] = arith.subf %[[SEED]],
// FWD: math.log2
// FWD: %[[Y2:.*]] = arith.subf
// FWD: %[[P2:.*]] = math.exp2 %[[Y2]]
// FWD: %[[DX2:.*]] = arith.mulf %[[P2]], %[[NEXT]]
// FWD: "tt.reduce"(%[[DX2]]) <{axis = 1
// FWD: arith.subf %[[NEXT]],

// J^T dy = dy - exp2(y) * sum(dy). Traverse the two axes in reverse.
// REV-LABEL: tt.func private @diff(
// REV-COUNT-2: memref.alloc() : memref<20xtensor<4x4xf{{32|64}}>>
// REV: scf.for
// REV: math.log2
// REV: %[[COL:.*]] = arith.subf
// REV: memref.store %[[COL]], %[[T0:[a-zA-Z_0-9]+]][
// REV: math.log2
// REV: %[[ROW:.*]] = arith.subf
// REV: memref.store %[[ROW]], %[[T1:[a-zA-Z_0-9]+]][
// REV: scf.for
// REV-DAG: %[[C:.*]] = memref.load %[[T0]][
// REV-DAG: %[[R:.*]] = memref.load %[[T1]][
// REV-NOT: math.log2
// REV: %[[PR:.*]] = math.exp2 %[[R]]
// REV: "tt.reduce"(%[[DY:.*]]) <{axis = 1
// REV: %[[PROD:.*]] = arith.mulf %[[PR]],
// REV: %[[STEP:.*]] = arith.subf %[[DY]], %[[PROD]]
// REV-NOT: math.log2
// REV: %[[PC:.*]] = math.exp2 %[[C]]
// REV: "tt.reduce"(%[[STEP]]) <{axis = 0
// REV: %[[PROD2:.*]] = arith.mulf %[[PC]],
// REV: %[[RESULT:.*]] = arith.subf %[[STEP]], %[[PROD2]]
// REV: scf.yield %[[RESULT]]
tt.func public @normalize(%x: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %n = arith.constant 20 : i32
  %i = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
  %idx = tt.reshape %i : tensor<16xi32> -> tensor<4x4xi32>
  %p = tt.splat %x : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
  %px = tt.addptr %p, %idx : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
  %tile = tt.load %px : tensor<4x4x!tt.ptr<f32>>
  %y = scf.for %iter = %zero to %n step %one iter_args(%a = %tile) -> (tensor<4x4xf32>) : i32 {
    %max0 = "tt.reduce"(%a) <{axis = 0 : i32}> ({
    ^bb0(%l: f32, %r: f32):
      %v = arith.maxnumf %l, %r : f32
      tt.reduce.return %v : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    %m0 = tt.expand_dims %max0 {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
    %shift0 = tt.broadcast %m0 : tensor<1x4xf32> -> tensor<4x4xf32>
    %z0 = arith.subf %a, %shift0 : tensor<4x4xf32>
    %e0 = math.exp2 %z0 : tensor<4x4xf32>
    %sum0 = "tt.reduce"(%e0) <{axis = 0 : i32}> ({
    ^bb0(%l: f32, %r: f32):
      %v = arith.addf %l, %r : f32
      tt.reduce.return %v : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    %log0 = math.log2 %sum0 : tensor<4xf32>
    %l0 = tt.expand_dims %log0 {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
    %b0 = tt.broadcast %l0 : tensor<1x4xf32> -> tensor<4x4xf32>
    %column = arith.subf %z0, %b0 : tensor<4x4xf32>
    %max1 = "tt.reduce"(%column) <{axis = 1 : i32}> ({
    ^bb0(%l: f32, %r: f32):
      %v = arith.maxnumf %l, %r : f32
      tt.reduce.return %v : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    %m1 = tt.expand_dims %max1 {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %shift1 = tt.broadcast %m1 : tensor<4x1xf32> -> tensor<4x4xf32>
    %z1 = arith.subf %column, %shift1 : tensor<4x4xf32>
    %e1 = math.exp2 %z1 : tensor<4x4xf32>
    %sum1 = "tt.reduce"(%e1) <{axis = 1 : i32}> ({
    ^bb0(%l: f32, %r: f32):
      %v = arith.addf %l, %r : f32
      tt.reduce.return %v : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    %log1 = math.log2 %sum1 : tensor<4xf32>
    %l1 = tt.expand_dims %log1 {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %b1 = tt.broadcast %l1 : tensor<4x1xf32> -> tensor<4x4xf32>
    %row = arith.subf %z1, %b1 : tensor<4x4xf32>
    scf.yield %row : tensor<4x4xf32>
  }
  %q = tt.splat %out : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
  %py = tt.addptr %q, %idx : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
  tt.store %py, %y : tensor<4x4x!tt.ptr<f32>>
  tt.return
}

// A maximum over a different axis or a separate use of the unnormalized
// weights still needs the shift derivative.
// PRE-LABEL: tt.func @mismatched_axis(
// PRE-NOT: enzyme.ignore_derivatives
// PRE-NOT: enzymexla_tt_ext.log_softmax
// PRE: tt.return
tt.func @mismatched_axis(%x: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %max = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.maxnumf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<4x4xf32>) -> tensor<4xf32>
  %m = tt.expand_dims %max {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
  %shift = tt.broadcast %m : tensor<1x4xf32> -> tensor<4x4xf32>
  %z = arith.subf %x, %shift : tensor<4x4xf32>
  %e = math.exp2 %z : tensor<4x4xf32>
  %sum = "tt.reduce"(%e) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.addf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<4x4xf32>) -> tensor<4xf32>
  %log = math.log2 %sum : tensor<4xf32>
  %l = tt.expand_dims %log {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
  %b = tt.broadcast %l : tensor<4x1xf32> -> tensor<4x4xf32>
  %y = arith.subf %z, %b : tensor<4x4xf32>
  tt.return %y : tensor<4x4xf32>
}

// PRE-LABEL: tt.func @exposed_weights(
// PRE-NOT: enzyme.ignore_derivatives
// PRE-NOT: enzymexla_tt_ext.log_softmax
// PRE: tt.return
tt.func @exposed_weights(%x: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
  %max = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.maxnumf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<8xf32>) -> f32
  %shift = tt.splat %max : f32 -> tensor<8xf32>
  %z = arith.subf %x, %shift : tensor<8xf32>
  %e = math.exp %z : tensor<8xf32>
  %sum = "tt.reduce"(%e) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.addf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<8xf32>) -> f32
  %log = math.log %sum : f32
  %l = tt.splat %log : f32 -> tensor<8xf32>
  %y = arith.subf %z, %l : tensor<8xf32>
  tt.return %y, %e : tensor<8xf32>, tensor<8xf32>
}
