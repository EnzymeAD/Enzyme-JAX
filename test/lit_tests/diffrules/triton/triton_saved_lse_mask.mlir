// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=vjp gradient-args=2 gradient-grid=32,1,1 noalias-args=1 saved-output-args=1 reuse-saved-lse=true" | FileCheck %s --implicit-check-not=arith.maxnumf --implicit-check-not=tt.store
// RUN: sed 's/%%lse, %%valid/%%lse, %%different/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=vjp gradient-args=2 gradient-grid=32,1,1 noalias-args=1 saved-output-args=1 reuse-saved-lse=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/dense<0xFF80>/dense<0.0>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=vjp gradient-args=2 gradient-grid=32,1,1 noalias-args=1 saved-output-args=1 reuse-saved-lse=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.get_program_id x/arith.constant 0/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=vjp gradient-args=2 gradient-grid=32,1,1 noalias-args=1 saved-output-args=1 reuse-saved-lse=true" | FileCheck %s --check-prefix=KEEP

// An ignored row neither reads its logits nor the caller's saved output.
// A different mask, a finite fill, or a shared address forbids the reuse.
// CHECK-LABEL: tt.func @vjp(
// CHECK: %[[NEG:.*]] = arith.constant 0xFF800000 : f32
// CHECK: %[[VALID:.*]] = tt.splat %arg4
// CHECK: tt.load %{{.*}}, %[[VALID]],
// CHECK: %[[P:.*]] = tt.addptr %arg1,
// CHECK: %[[LSE:.*]] = tt.load %[[P]], %arg4, %[[NEG]]
// CHECK: arith.cmpf oeq, %[[LSE]], %[[NEG]]
// CHECK: "tt.reduce"
// CHECK: arith.divf
// KEEP-LABEL: tt.func @vjp(
// KEEP: arith.maxnumf
// KEEP-NOT: tt.load
// KEEP: arith.divf
tt.func @vjp(%input: !tt.ptr<bf16>, %out: !tt.ptr<f32>, %dx: !tt.ptr<f32>, %seed: f32, %valid: i1, %different: i1) -> tensor<8xf32> {
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %inf = arith.constant 0xFF800000 : f32
  %pid = tt.get_program_id x : i32
  %fill = arith.constant dense<0xFF80> : tensor<8xbf16>
  %mask = tt.splat %valid : i1 -> tensor<8xi1>
  %tile = tt.splat %input : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
  %rawx = tt.load %tile, %mask, %fill : tensor<8x!tt.ptr<bf16>>
  %x = arith.extf %rawx : tensor<8xbf16> to tensor<8xf32>
  %max = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.maxnumf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<8xf32>) -> f32
  %empty = arith.cmpf oeq, %max, %inf : f32
  %shift = arith.select %empty, %zero, %max : f32
  %shifts = tt.splat %shift : f32 -> tensor<8xf32>
  %delta = arith.subf %x, %shifts : tensor<8xf32>
  %e = math.exp %delta : tensor<8xf32>
  %sum = "tt.reduce"(%e) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.addf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<8xf32>) -> f32
  %den = arith.select %empty, %one, %sum : f32
  %log = math.log %den : f32
  %raw = arith.addf %log, %max : f32
  %lse = arith.select %empty, %inf, %raw : f32
  %p = tt.addptr %out, %pid : !tt.ptr<f32>, i32
  tt.store %p, %lse, %valid : !tt.ptr<f32>
  %q = arith.divf %seed, %den : f32
  %scale = arith.select %empty, %zero, %q : f32
  %scales = tt.splat %scale : f32 -> tensor<8xf32>
  %again = math.exp %delta fastmath<fast> : tensor<8xf32>
  %grad = arith.mulf %scales, %again : tensor<8xf32>
  tt.return %grad : tensor<8xf32>
}
