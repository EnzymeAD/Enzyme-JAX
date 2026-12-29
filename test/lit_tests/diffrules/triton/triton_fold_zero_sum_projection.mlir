// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s
// RUN: sed 's/%%base, %%zero/%%base, %%base/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=pair tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%mask, %%base, %%zero/%%partial, %%base, %%zero/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%b, %%mask, %%inf/%%b, %%partial, %%inf/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%b, %%mask, %%inf/%%b, %%mask, %%zero/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%base, %%zero/%%base, %%pa/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%mask, %%base, %%zero/%%mask, %%pa, %%zero/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%seed = arith.mulf %%s, %%d fastmath<fast>/%%seed = arith.mulf %%s, %%d/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%pa, %%pb/%%pa, %%eb/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%zb, %%lb/%%zb, %%la/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%zb, %%lb/%%zb, %%xb/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%xb, %%mb/%%xb, %%ma/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%weighta, %%ba/%%s, %%ba/;s/%%weightb, %%bb/%%s, %%bb/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=pair fold-zero-sum-projections=true" | FileCheck %s --check-prefix=KEEP

// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="fold-zero-sum-projections=true" 2>&1 | FileCheck %s --check-prefix=NONAME
// NONAME: fold-zero-sum-projections requires a function name

// The adjoint recomputes both weights before CSE. Preserve the signs of
// both input rows. Reject unrelated weights, incomplete support and
// elementwise scaling, even if the two normalizations are themselves valid.
// CHECK-LABEL: tt.func @pair(
// CHECK-COUNT-4: "tt.reduce"
// CHECK: %[[S:.+]] = arith.mulf {{.*}} fastmath<fast>
// CHECK: %[[N:.+]] = arith.subf {{.*}}, %[[S]] fastmath<fast>
// CHECK-NOT: "tt.reduce"
// CHECK: tt.return %[[S]], %[[N]]
// KEEP-LABEL: tt.func @pair(
// KEEP: arith.mulf
// KEEP-COUNT-2: "tt.reduce"
// KEEP: tt.return
tt.func @pair(%a: tensor<32x!tt.ptr<f32>>, %b: tensor<32x!tt.ptr<f32>>, %mask: tensor<32xi1>, %partial: tensor<32xi1>, %g: f32) -> (tensor<32xf32>, tensor<32xf32>) {
  %inf = arith.constant dense<0xFF800000> : tensor<32xf32>
  %zero = arith.constant dense<0.0> : tensor<32xf32>
  %xa = tt.load %a, %mask, %inf : tensor<32x!tt.ptr<f32>>
  %maxa = "tt.reduce"(%xa) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %rhs: f32):
    %result = arith.maxnumf %lhs, %rhs : f32
    tt.reduce.return %result : f32
  }) : (tensor<32xf32>) -> f32
  %ma = tt.splat %maxa : f32 -> tensor<32xf32>
  %za = arith.subf %xa, %ma : tensor<32xf32>
  %ea = math.exp %za : tensor<32xf32>
  %suma = "tt.reduce"(%ea) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %rhs: f32):
    %result = arith.addf %lhs, %rhs : f32
    tt.reduce.return %result : f32
  }) : (tensor<32xf32>) -> f32
  %loga = math.log %suma : f32
  %la = tt.splat %loga : f32 -> tensor<32xf32>
  %ya = arith.subf %za, %la : tensor<32xf32>
  %pa = math.exp %ya : tensor<32xf32>
  %xb = tt.load %b, %mask, %inf : tensor<32x!tt.ptr<f32>>
  %maxb = "tt.reduce"(%xb) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %rhs: f32):
    %result = arith.maxnumf %lhs, %rhs : f32
    tt.reduce.return %result : f32
  }) : (tensor<32xf32>) -> f32
  %mb = tt.splat %maxb : f32 -> tensor<32xf32>
  %zb = arith.subf %xb, %mb : tensor<32xf32>
  %eb = math.exp %zb : tensor<32xf32>
  %sumb = "tt.reduce"(%eb) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %rhs: f32):
    %result = arith.addf %lhs, %rhs : f32
    tt.reduce.return %result : f32
  }) : (tensor<32xf32>) -> f32
  %logb = math.log %sumb : f32
  %lb = tt.splat %logb : f32 -> tensor<32xf32>
  %yb = arith.subf %zb, %lb : tensor<32xf32>
  %pb = math.exp %yb : tensor<32xf32>
  %d = arith.subf %pa, %pb : tensor<32xf32>
  %base = tt.splat %g : f32 -> tensor<32xf32>
  %s = arith.select %mask, %base, %zero : tensor<32xi1>, tensor<32xf32>
  %seed = arith.mulf %s, %d fastmath<fast> : tensor<32xf32>
  %neg = arith.subf %zero, %seed fastmath<fast> : tensor<32xf32>
  %totala = "tt.reduce"(%seed) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %rhs: f32):
    %result = arith.addf %lhs, %rhs : f32
    tt.reduce.return %result : f32
  }) : (tensor<32xf32>) -> f32
  %ba = tt.splat %totala : f32 -> tensor<32xf32>
  %weighta = math.exp %ya : tensor<32xf32>
  %ca = arith.mulf %weighta, %ba : tensor<32xf32>
  %outa = arith.subf %seed, %ca : tensor<32xf32>
  %totalb = "tt.reduce"(%neg) <{axis = 0 : i32}> ({
  ^bb0(%lhs: f32, %rhs: f32):
    %result = arith.addf %lhs, %rhs : f32
    tt.reduce.return %result : f32
  }) : (tensor<32xf32>) -> f32
  %bb = tt.splat %totalb : f32 -> tensor<32xf32>
  %weightb = math.exp %yb : tensor<32xf32>
  %cb = arith.mulf %weightb, %bb : tensor<32xf32>
  %outb = arith.subf %neg, %cb : tensor<32xf32>
  tt.return %outa, %outb : tensor<32xf32>, tensor<32xf32>
}
