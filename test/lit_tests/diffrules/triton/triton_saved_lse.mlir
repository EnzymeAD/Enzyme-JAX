// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=vjp gradient-args=2 gradient-grid=32,1,1 noalias-args=1 saved-output-args=1 reuse-saved-lse=true" | FileCheck %s --implicit-check-not=arith.maxnumf --implicit-check-not=tt.store --implicit-check-not=math.log
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=vjp gradient-args=2 gradient-grid=32,1,1 noalias-args=1 saved-output-args=1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.return %%grad, %%one/tt.return %%grad, %%max/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=vjp gradient-args=2 gradient-grid=32,1,1 noalias-args=1 saved-output-args=1 reuse-saved-lse=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.return %%grad, %%one/tt.return %%grad, %%den/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=vjp gradient-args=2 gradient-grid=32,1,1 noalias-args=1 saved-output-args=1 reuse-saved-lse=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.return %%grad, %%one/tt.return %%grad, %%q/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=vjp gradient-args=2 gradient-grid=32,1,1 noalias-args=1 saved-output-args=1 reuse-saved-lse=true" | FileCheck %s --check-prefix=KEEP

// The saved, rounded FP32 value is a shift. We still need the sum even
// when two logits tie at a magnitude where the LSE rounds to the peak.
// CHECK-LABEL: tt.func @vjp(
// CHECK: %[[P:.*]] = tt.addptr %arg1,
// CHECK: %[[LSE:.*]] = tt.load %[[P]]
// CHECK: %[[EMPTY:.*]] = arith.cmpf oeq, %[[LSE]],
// CHECK: %[[SAFE:.*]] = arith.select %[[EMPTY]], %{{.*}}, %[[LSE]]
// CHECK: %[[BCAST:.*]] = tt.splat %[[SAFE]]
// CHECK: %[[ROW:.*]] = arith.subf %arg0, %[[BCAST]]
// CHECK: %[[TERMS:.*]] = math.exp %[[ROW]]
// CHECK: %[[SUM:.*]] = "tt.reduce"(%[[TERMS]])
// CHECK: %[[DEN:.*]] = arith.select %[[EMPTY]], %{{.*}}, %[[SUM]]
// CHECK: arith.divf %arg3, %[[DEN]]
// CHECK: arith.mulf
// KEEP-LABEL: tt.func @vjp(
// KEEP-NOT: tt.load
// KEEP: arith.maxnumf
// KEEP: "tt.reduce"
// KEEP-NOT: tt.store
// KEEP: arith.divf
tt.func @vjp(%x: tensor<8xf32>, %out: !tt.ptr<f32>, %dx: !tt.ptr<f32>, %seed: f32) -> (tensor<8xf32>, f32) {
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %inf = arith.constant 0xFF800000 : f32
  %pid = tt.get_program_id x : i32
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
  tt.store %p, %lse : !tt.ptr<f32>
  %q = arith.divf %seed, %den : f32
  %scale = arith.select %empty, %zero, %q : f32
  %scales = tt.splat %scale : f32 -> tensor<8xf32>
  %again = math.exp %delta fastmath<fast> : tensor<8xf32>
  %grad = arith.mulf %scales, %again : tensor<8xf32>
  tt.return %grad, %one : tensor<8xf32>, f32
}
