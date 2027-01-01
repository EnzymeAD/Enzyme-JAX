// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=gated gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" --cse | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=gated gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=OFF
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=gated gradient-args=1 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" | FileCheck %s --check-prefix=OFF
// RUN: sed 's/tt.descriptor_reduce add/tt.descriptor_reduce min/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=gated gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" | FileCheck %s --check-prefix=OFF

// Two rounded products feed the same descriptor add. A third contributes
// through the next iteration's state. Keep the unrelated carry wide and
// use the original gated seed for the FP32 update.
// CHECK-LABEL: tt.func @gated(
// CHECK: scf.for {{.*}} iter_args(%[[STATE:.*]] = %arg4,
// CHECK: %[[G:.*]] = arith.mulf %arg4, %[[STATE]] : tensor<16x16xf32>
// CHECK: %[[S:.*]] = arith.truncf %[[STATE]] : tensor<16x16xf32> to tensor<16x16xbf16>
// CHECK: %[[A:.*]] = tt.dot %[[S]], %arg2, {{.*}} -> tensor<16x16xf32>
// CHECK: %[[AL:.*]] = arith.truncf %[[A]]
// CHECK: %[[L:.*]] = arith.truncf %[[G]] : tensor<16x16xf32> to tensor<16x16xbf16>
// CHECK: %[[B:.*]] = tt.dot %arg2, %[[L]], {{.*}} -> tensor<16x16xf32>
// CHECK: %[[BL:.*]] = arith.truncf %[[B]]
// CHECK: %[[SUM:.*]] = arith.addf %[[AL]], %[[BL]] : tensor<16x16xbf16>
// CHECK: tt.descriptor_reduce add, {{.*}}, %[[SUM]]
// CHECK: %[[C:.*]] = tt.dot %[[L]], %arg2, {{.*}} -> tensor<16x16xf32>
// CHECK: arith.truncf %[[C]]
// CHECK: %[[NEXT:.*]] = arith.addf %[[G]], {{.*}} : tensor<16x16xf32>
// CHECK: tt.dot %[[G]], {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// CHECK: scf.yield %[[NEXT]],
// OFF-LABEL: tt.func @gated(
// OFF-COUNT-4: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// OFF: scf.yield
tt.func @gated(%p: !tt.ptr<bf16>, %q: !tt.ptr<bf16>, %v: tensor<16x16xbf16>, %k: tensor<16x16xbf16>, %dout: tensor<16x16xf32>, %n: i32) -> tensor<16x16xbf16> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c16 = arith.constant 16 : i32
  %unit = arith.constant 1 : i64
  %stride = arith.constant 16 : i64
  %desc = tt.make_tensor_descriptor %p, [%c16, %c16], [%stride, %unit] : <bf16>, <16x16xbf16>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %v : tensor<16x16xbf16> to tensor<16x16xf32>
  %y = arith.extf %k : tensor<16x16xbf16> to tensor<16x16xf32>
  %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%state = %dout, %other = %k) -> (tensor<16x16xf32>, tensor<16x16xbf16>) : i32 {
    %g = arith.mulf %dout, %state : tensor<16x16xf32>
    %a = tt.dot %state, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %al = arith.truncf %a : tensor<16x16xf32> to tensor<16x16xbf16>
    %b = tt.dot %x, %g, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %bl = arith.truncf %b : tensor<16x16xf32> to tensor<16x16xbf16>
    %sum = arith.addf %al, %bl : tensor<16x16xbf16>
    tt.descriptor_reduce add, %desc[%i, %c0], %sum : !tt.tensordesc<16x16xbf16>, tensor<16x16xbf16>
    %c = tt.dot %g, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %cl = arith.truncf %c : tensor<16x16xf32> to tensor<16x16xbf16>
    %ct = tt.trans %cl {order = array<i32: 1, 0>} : tensor<16x16xbf16> -> tensor<16x16xbf16>
    %cw = arith.extf %ct : tensor<16x16xbf16> to tensor<16x16xf32>
    %next = arith.addf %g, %cw : tensor<16x16xf32>
    %d = tt.dot %g, %y, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %dl = arith.truncf %d : tensor<16x16xf32> to tensor<16x16xbf16>
    %out = arith.mulf %other, %dl : tensor<16x16xbf16>
    scf.yield %next, %out : tensor<16x16xf32>, tensor<16x16xbf16>
  }
  tt.return %r#1 : tensor<16x16xbf16>
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" | FileCheck %s --check-prefix=ROWS
// RUN: sed 's/tt.dot %%local/tt.dot %%outside/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.dot %%local/tt.dot %%loaded/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%wide = arith.extf %%low/%%twice = arith.addf %%low, %%low : tensor<16x16xf16>\n    %%wide = arith.extf %%twice/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.dot %%local/tt.dot %%neg/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.dot %%local, %%x/tt.dot %%local, %%outside/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%tile: tensor<16x16xf16>/%%tile: tensor<16x16xbf16>/;s/extf %%tile : tensor<16x16xf16>/extf %%tile : tensor<16x16xbf16>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=rows gradient-args=0 gradient-grid=2,1,1 tensor-core-reduce=true narrow-carried-dot-inputs=true" | FileCheck %s --check-prefix=KEEP

// The rotary pullback reshapes, splits and rejoins the product before
// reducing a bias gradient. Only the locally computed operand may be
// rounded. Keep shared results and mismatched promotions unchanged.
// ROWS-LABEL: tt.func @rows(
// ROWS: %[[G:.*]] = arith.mulf
// ROWS: %[[L:.*]] = arith.truncf %[[G]] : tensor<16x16xf32> to tensor<16x16xf16>
// ROWS: %[[D:.*]] = tt.dot %[[L]], %arg1, {{.*}} -> tensor<16x16xf32>
// ROWS: arith.truncf %[[D]] : tensor<16x16xf32> to tensor<16x16xf16>
// ROWS: "tt.reduce"
// ROWS: tt.atomic_rmw fadd
// KEEP-LABEL: tt.func @rows(
// KEEP: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// KEEP: tt.atomic_rmw fadd
tt.func @rows(%p: !tt.ptr<f32>, %tile: tensor<16x16xf16>, %seed: tensor<16x16xf32>, %src: tensor<16x16x!tt.ptr<f32>>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %ptr = tt.splat %p : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %x = arith.extf %tile : tensor<16x16xf16> to tensor<16x16xf32>
  %outside = arith.addf %seed, %x : tensor<16x16xf32>
  scf.for %i = %c0 to %n step %c1 : i32 {
    %neg = arith.negf %x : tensor<16x16xf32>
    %loaded = tt.load %src : tensor<16x16x!tt.ptr<f32>>
    %local = arith.mulf %outside, %loaded : tensor<16x16xf32>
    %dot = tt.dot %local, %x, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    %low = arith.truncf %dot : tensor<16x16xf32> to tensor<16x16xf16>
    %wide = arith.extf %low : tensor<16x16xf16> to tensor<16x16xf32>
    %pairs = tt.reshape %wide : tensor<16x16xf32> -> tensor<16x8x2xf32>
    %l, %r = tt.split %pairs : tensor<16x8x2xf32> -> tensor<16x8xf32>
    %swap = tt.join %r, %l : tensor<16x8xf32> -> tensor<16x8x2xf32>
    %rows = tt.reshape %swap : tensor<16x8x2xf32> -> tensor<16x16xf32>
    %sum = "tt.reduce"(%rows) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<16x16xf32>) -> tensor<16xf32>
    %col = tt.expand_dims %sum {axis = 1 : i32} : tensor<16xf32> -> tensor<16x1xf32>
    %old = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %col : (tensor<16x1x!tt.ptr<f32>>, tensor<16x1xf32>) -> tensor<16x1xf32>
  }
  tt.return
}
