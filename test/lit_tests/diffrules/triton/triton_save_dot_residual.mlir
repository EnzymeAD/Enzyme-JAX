// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=project tensor-core-reduce=true readonly-args=0" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=project readonly-args=0" | FileCheck %s --check-prefix=REPLAY
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=project tensor-core-reduce=true" | FileCheck %s --check-prefix=MUTABLE
// RUN: sed 's/f16/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project tensor-core-reduce=true noalias-args=0" | FileCheck %s --check-prefix=BF
// RUN: sed '/^  %%grad =/,$s/tt.dot %%a, %%x, %%zero :/tt.dot %%a, %%x, %%zero, inputPrecision = tf32 :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project tensor-core-reduce=true readonly-args=0" | FileCheck %s --check-prefix=REPLAY
// RUN: sed '/^  %%grad =/,$s/subf %%wide, %%d :/subf %%wide, %%d fastmath<fast> :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project tensor-core-reduce=true readonly-args=0" | FileCheck %s --check-prefix=REPLAY
// RUN: sed 's/tt.trans %%x {/tt.trans %%r {/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project tensor-core-reduce=true readonly-args=0" | FileCheck %s --check-prefix=REPLAY
// RUN: sed 's/%%a = enzyme.load %%th/%%z = arith.constant 0 : index\n    %%a = enzyme.load %%th/;s/enzyme.load %%th\[%%slot\]/enzyme.load %%th[%%z]/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project tensor-core-reduce=true readonly-args=0" | FileCheck %s --check-prefix=REPLAY
// RUN: sed '/^    %%dx =/c\    %%tf = arith.extf %%tr : tensor<16x32xf16> to tensor<16x32xf32>\n    %%af = arith.extf %%a : tensor<32x32xf16> to tensor<32x32xf32>\n    %%dx = tt.dot %%tf, %%af, %%g : tensor<16x32xf32> * tensor<32x32xf32> -> tensor<16x32xf32>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project tensor-core-reduce=true readonly-args=0" | FileCheck %s --check-prefix=REPLAY

// BF-LABEL: tt.func @project(
// BF: memref.alloc({{.*}}) : memref<?xtensor<16x32xbf16>>
// BF: scf.for
// BF: scf.for
// BF: enzyme.load {{.*}} : memref<?xtensor<16x32xbf16>>
// BF-NOT: arith.subf
// BF: tt.return

// Replaying X frees the input tape. Use that space to keep (X - H @ X).T
// in the consumer's layout. The other use of X still reloads from memory.
// CHECK-LABEL: tt.func @project(
// CHECK: %[[TAPE:.*]] = memref.alloc(%[[SIZE:.*]]) : memref<?xtensor<16x32xf16>>
// CHECK: %[[STATE:.*]] = memref.alloc(%[[SIZE]]) : memref<?xtensor<32x32xf16>>
// CHECK: scf.for
// CHECK: enzyme.store {{.*}}, %[[STATE]][%[[I:.*]]] ([%[[SIZE]]])
// CHECK: tt.dot
// CHECK: arith.subf
// CHECK: %[[R:.*]] = arith.truncf
// CHECK: tt.dot %[[R]],
// CHECK: %[[TRANS:.*]] = tt.trans %[[R]]
// CHECK: enzyme.store %[[TRANS]], %[[TAPE]][%[[I]]] ([%[[SIZE]]])
// CHECK: scf.for
// CHECK: %[[REV:.*]] = arith.subi
// CHECK: %[[J:.*]] = arith.index_castui %[[REV]]
// CHECK: %[[TR:.*]] = enzyme.load %[[TAPE]][%[[J]]] ([%[[SIZE]]])
// CHECK: tt.load
// CHECK: %[[H:.*]] = enzyme.load %[[STATE]][%[[J]]] ([%[[SIZE]]])
// CHECK-NOT: arith.subf
// CHECK: tt.dot %[[TR]], %[[H]],
// CHECK: memref.dealloc %[[TAPE]]
// CHECK: memref.dealloc %[[STATE]]
// REPLAY-LABEL: tt.func @project(
// REPLAY-NOT: memref<?xtensor<16x32xf16>>
// REPLAY: scf.for
// REPLAY: scf.for
// REPLAY: tt.load
// REPLAY: arith.subf
// MUTABLE-LABEL: tt.func @project(
// MUTABLE: memref.alloc({{.*}}) : memref<?xtensor<32x16xf16>>
// MUTABLE: scf.for
// MUTABLE: scf.for
// MUTABLE: enzyme.load {{.*}} : memref<?xtensor<32x16xf16>>
// MUTABLE: arith.subf
tt.func @project(%p: !tt.ptr<f16>, %w: tensor<16x32xf16>, %init: tensor<32x32xf32>, %n: i32) -> (tensor<32x32xf32>, tensor<16x32xf32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<32x16xf32>
  %acc = arith.constant dense<0.0> : tensor<16x32xf32>
  %count = arith.maxsi %n, %c0 : i32
  %size = arith.index_castui %count : i32 to index
  %tx = memref.alloc(%size) : memref<?xtensor<32x16xf16>>
  %th = memref.alloc(%size) : memref<?xtensor<32x32xf16>>
  %final = scf.for %i = %c0 to %n step %c1 iter_args(%h = %init) -> (tensor<32x32xf32>) : i32 {
    %slot = arith.index_castui %i : i32 to index
    %address = tt.addptr %p, %i : !tt.ptr<f16>, i32
    %ptr = tt.splat %address : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>>
    %x = tt.load %ptr : tensor<32x16x!tt.ptr<f16>>
    %a = arith.truncf %h : tensor<32x32xf32> to tensor<32x32xf16>
    enzyme.store %x, %tx[%slot] ([%size]) : memref<?xtensor<32x16xf16>>
    enzyme.store %a, %th[%slot] ([%size]) : memref<?xtensor<32x32xf16>>
    %d = tt.dot %a, %x, %zero : tensor<32x32xf16> * tensor<32x16xf16> -> tensor<32x16xf32>
    %wide = arith.extf %x : tensor<32x16xf16> to tensor<32x16xf32>
    %sub = arith.subf %wide, %d : tensor<32x16xf32>
    %r = arith.truncf %sub : tensor<32x16xf32> to tensor<32x16xf16>
    %next = tt.dot %r, %w, %h : tensor<32x16xf16> * tensor<16x32xf16> -> tensor<32x32xf32>
    scf.yield %next : tensor<32x32xf32>
  }
  %last = arith.subi %count, %c1 : i32
  %grad = scf.for %j = %c0 to %n step %c1 iter_args(%g = %acc) -> (tensor<16x32xf32>) : i32 {
    %rev = arith.subi %last, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %x = enzyme.load %tx[%slot] ([%size]) : memref<?xtensor<32x16xf16>>
    %a = enzyme.load %th[%slot] ([%size]) : memref<?xtensor<32x32xf16>>
    %d = tt.dot %a, %x, %zero : tensor<32x32xf16> * tensor<32x16xf16> -> tensor<32x16xf32>
    %wide = arith.extf %x : tensor<32x16xf16> to tensor<32x16xf32>
    %sub = arith.subf %wide, %d : tensor<32x16xf32>
    %r = arith.truncf %sub : tensor<32x16xf32> to tensor<32x16xf16>
    %tr = tt.trans %r {order = array<i32: 1, 0>} : tensor<32x16xf16> -> tensor<16x32xf16>
    %dx = tt.dot %tr, %a, %g : tensor<16x32xf16> * tensor<32x32xf16> -> tensor<16x32xf32>
    %xt = tt.trans %x {order = array<i32: 1, 0>} : tensor<32x16xf16> -> tensor<16x32xf16>
    %extra = arith.extf %xt : tensor<16x32xf16> to tensor<16x32xf32>
    %next = arith.addf %dx, %extra : tensor<16x32xf32>
    scf.yield %next : tensor<16x32xf32>
  }
  memref.dealloc %tx : memref<?xtensor<32x16xf16>>
  memref.dealloc %th : memref<?xtensor<32x32xf16>>
  tt.return %final, %grad : tensor<32x32xf32>, tensor<16x32xf32>
}
