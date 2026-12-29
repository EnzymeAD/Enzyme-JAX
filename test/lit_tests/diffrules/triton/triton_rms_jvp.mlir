// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="simplify-rms-jvp=true" --cse | FileCheck %s
// RUN: sed 's/%%t1 = arith.mulf %%x, %%dx/%%t1 = arith.mulf %%dx, %%x/' %s | enzymexlamlir-opt --cse --enzyme-triton-opt="simplify-rms-jvp=true" --cse | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%dr = arith.mulf %%dmean, %%slope fastmath<fast>/%%dr = arith.mulf %%dmean, %%slope/' %s | enzymexlamlir-opt --enzyme-triton-opt="simplify-rms-jvp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%t1 = arith.mulf %%x, %%dx/%%t1 = arith.mulf %%x, %%x/' %s | enzymexlamlir-opt --enzyme-triton-opt="simplify-rms-jvp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%scale = arith.mulf %%z, %%two/%%scale = arith.mulf %%mean, %%two/' %s | enzymexlamlir-opt --enzyme-triton-opt="simplify-rms-jvp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/constant 2.0/constant 3.0/' %s | enzymexlamlir-opt --enzyme-triton-opt="simplify-rms-jvp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.return %%r, %%dr/tt.return %%z, %%dr/' %s | enzymexlamlir-opt --enzyme-triton-opt="simplify-rms-jvp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%dmean = arith.divf %%ds, %%n/%%dmean = arith.divf %%ds, %%two/' %s | enzymexlamlir-opt --enzyme-triton-opt="simplify-rms-jvp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.sitofp %%width : i32 to f64/arith.extf %%a_eps : f32 to f64/' %s | enzymexlamlir-opt --enzyme-triton-opt="simplify-rms-jvp=true" | FileCheck %s --check-prefix=KEEP

// A single reduction with independent FP64 accumulators, a single width
// reciprocal, and three multiplies rather than a division by 2*z.
// CHECK-LABEL: tt.func @norm(
// CHECK: %[[S:.*]]:2 = "tt.reduce"(
// CHECK: tt.reduce.return {{.*}} : f64, f64
// CHECK: %[[INV:.*]] = arith.divf
// CHECK: %[[D:.*]] = arith.mulf %[[S]]#1, %[[INV]]
// CHECK: arith.mulf %[[S]]#0, %[[INV]]
// CHECK: %[[R:.*]] = math.rsqrt
// CHECK-NOT: arith.divf
// CHECK: %[[A:.*]] = arith.mulf %[[D]], %[[R]]
// CHECK: %[[B:.*]] = arith.mulf %[[A]], %[[R]]
// CHECK: %[[N:.*]] = arith.negf %[[R]]
// CHECK: %[[DR:.*]] = arith.mulf %[[B]], %[[N]]
// CHECK-NOT: math.rsqrt
// CHECK: tt.return %[[R]], %[[DR]]
// KEEP-LABEL: tt.func @norm(
// KEEP-COUNT-2: "tt.reduce"
// KEEP-COUNT-3: arith.divf
// KEEP: tt.return
tt.func @norm(%a: tensor<64xf32>, %da: tensor<64xf32>, %width: i32,
              %a_eps: f32) -> (f64, f64) {
  %two = arith.constant 2.0 : f64
  %n = arith.sitofp %width : i32 to f64
  %eps = arith.extf %a_eps : f32 to f64
  %x = arith.extf %a : tensor<64xf32> to tensor<64xf64>
  %dx = arith.extf %da : tensor<64xf32> to tensor<64xf64>
  %t0 = arith.mulf %dx, %x fastmath<fast> : tensor<64xf64>
  %t1 = arith.mulf %x, %dx fastmath<fast> : tensor<64xf64>
  %twice = arith.addf %t0, %t1 fastmath<fast> : tensor<64xf64>
  %square = arith.mulf %x, %x : tensor<64xf64>
  %s = "tt.reduce"(%square) <{axis = 0 : i32}> ({
  ^bb0(%l: f64, %h: f64):
    %r = arith.addf %l, %h : f64
    tt.reduce.return %r : f64
  }) : (tensor<64xf64>) -> f64
  %ds = "tt.reduce"(%twice) <{axis = 0 : i32}> ({
  ^bb0(%l: f64, %h: f64):
    %r = arith.addf %l, %h : f64
    tt.reduce.return %r : f64
  }) : (tensor<64xf64>) -> f64
  %dmean = arith.divf %ds, %n fastmath<fast> : f64
  %mean = arith.divf %s, %n : f64
  %z = arith.addf %mean, %eps : f64
  %root = math.rsqrt %z fastmath<fast> : f64
  %neg = arith.negf %root fastmath<fast> : f64
  %scale = arith.mulf %z, %two fastmath<fast> : f64
  %slope = arith.divf %neg, %scale fastmath<fast> : f64
  %dr = arith.mulf %dmean, %slope fastmath<fast> : f64
  %r = math.rsqrt %z : f64
  tt.return %r, %dr : f64, f64
}
