// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=repeat" | FileCheck %s
// RUN: sed 's/f64/f32/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=repeat" | FileCheck %s
// RUN: sed '/^  %%second =/d; s/%%partial, %%second/%%partial, %%first/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=repeat" | FileCheck %s
// RUN: sed '/^  %%first =/s/%%x, %%sum/%%x, %%u/; /^  %%second =/s/%%sum, %%x/%%u, %%x/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=repeat" | FileCheck %s --check-prefix=SINGLE
// RUN: sed '/^  %%first =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=repeat" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%sum =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=repeat" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%partial =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=repeat" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/f64/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=repeat" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/1.5/1.0e308/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=repeat" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%second = arith.mulf %%sum, %%x/%%second = arith.mulf %%sum, %%b/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=repeat" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.return %%g, %%x/tt.return %%g, %%first/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=repeat" | FileCheck %s --check-prefix=KEEP

// For (s*x)*x the cotangent of x*x can combine several scaled seeds.
// CHECK-LABEL: tt.func @repeat(
// CHECK-DAG: %[[C:.*]] = arith.constant dense<-3.000000e+00>
// CHECK: %[[V:.*]] = arith.mulf %arg1, %[[C]] fastmath<fast>
// CHECK: %[[S:.*]] = arith.addf %arg0, %[[V]] fastmath<fast>
// CHECK: %[[P:.*]] = arith.mulf %[[S]], %arg2 fastmath<fast>
// CHECK: %[[G:.*]] = arith.addf %arg3, %[[P]] fastmath<fast>
// CHECK: tt.return %[[G]], %arg2
// KEEP-LABEL: tt.func @repeat(
// KEEP-NOT: dense<-3.000000e+00>
// KEEP-COUNT-3: arith.addf
// KEEP: tt.return
// SINGLE-LABEL: tt.func @repeat(
// SINGLE: %[[P:.*]] = arith.mulf %arg0, %arg2 fastmath<fast>
// SINGLE: arith.addf %arg3, %[[P]] fastmath<fast>
tt.func @repeat(%a: tensor<32xf64>, %b: tensor<32xf64>, %x: tensor<32xf64>, %acc: tensor<32xf64>) -> (tensor<32xf64>, tensor<32xf64>) {
  %zero = arith.constant dense<0.0> : tensor<32xf64>
  %half = arith.constant dense<0.5> : tensor<32xf64>
  %c = arith.constant dense<1.5> : tensor<32xf64>
  %u = arith.mulf %a, %half fastmath<fast> : tensor<32xf64>
  %v = arith.mulf %b, %c fastmath<fast> : tensor<32xf64>
  %neg = arith.subf %zero, %v fastmath<fast> : tensor<32xf64>
  %sum = arith.addf %u, %neg fastmath<fast> : tensor<32xf64>
  %first = arith.mulf %x, %sum fastmath<fast> : tensor<32xf64>
  %partial = arith.addf %acc, %first fastmath<fast> : tensor<32xf64>
  %second = arith.mulf %sum, %x fastmath<fast> : tensor<32xf64>
  %g = arith.addf %partial, %second fastmath<fast> : tensor<32xf64>
  tt.return %g, %x : tensor<32xf64>, tensor<32xf64>
}
