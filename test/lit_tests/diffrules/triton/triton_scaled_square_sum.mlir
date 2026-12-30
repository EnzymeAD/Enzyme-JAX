// REQUIRES: triton
// DEFINE: %{products} = --enzyme-triton-opt="function=square reassociate-gradient-products=true"
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=square" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s %{products} | FileCheck %s
// RUN: sed 's/f64/f32/g' %s | enzymexlamlir-opt %{products} | FileCheck %s
// RUN: sed '/^  %%sum =/s/ fastmath<fast>//' %s | enzymexlamlir-opt %{products} | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%partial =/s/ fastmath<fast>//' %s | enzymexlamlir-opt %{products} | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/f64/f16/g' %s | enzymexlamlir-opt %{products} | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/2.5/1.0e308/' %s | enzymexlamlir-opt %{products} | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%partial =/d; s/%%partial, %%other/%%first, %%other/' %s | enzymexlamlir-opt %{products} | FileCheck %s --check-prefix=PAIR

// Adding the two derivative contributions of (x * c) * x permits
// folding 2 * c. A live primal still observes x * c exactly as written.
// CHECK-LABEL: tt.func @square(
// CHECK-DAG: %[[C:.*]] = arith.constant dense<2.500000e+00>
// CHECK-DAG: %[[TWO:.*]] = arith.constant dense<5.000000e+00>
// CHECK: %[[P:.*]] = arith.mulf %arg0, %[[C]] :
// CHECK: %[[S:.*]] = arith.mulf %arg2, %[[TWO]] fastmath<fast>
// CHECK: %[[V:.*]] = arith.mulf %[[S]], %arg0 fastmath<fast>
// CHECK: %[[SUM:.*]] = arith.addf %arg1, %[[V]] fastmath<fast>
// CHECK: tt.return %[[P]], %[[SUM]]
// KEEP-LABEL: tt.func @square(
// KEEP-NOT: dense<5.000000e+00>
// KEEP-COUNT-2: arith.addf
// KEEP: tt.return
// PAIR-LABEL: tt.func @square(
// PAIR: %[[TWO:.*]] = arith.constant dense<5.000000e+00>
// PAIR: %[[S:.*]] = arith.mulf %arg2, %[[TWO]] fastmath<fast>
// PAIR: %[[V:.*]] = arith.mulf %[[S]], %arg0 fastmath<fast>
// PAIR-NOT: arith.addf
// PAIR: tt.return %{{.*}}, %[[V]]
tt.func @square(%x: tensor<32xf64>, %init: tensor<32xf64>, %seed: tensor<32xf64>) -> (tensor<32xf64>, tensor<32xf64>) {
  %c = arith.constant dense<2.5> : tensor<32xf64>
  %scaled = arith.mulf %x, %c : tensor<32xf64>
  %pair = arith.mulf %seed, %x fastmath<fast> : tensor<32xf64>
  %first = arith.mulf %seed, %scaled fastmath<fast> : tensor<32xf64>
  %partial = arith.addf %init, %first fastmath<fast> : tensor<32xf64>
  %other = arith.mulf %pair, %c fastmath<fast> : tensor<32xf64>
  %sum = arith.addf %partial, %other fastmath<fast> : tensor<32xf64>
  tt.return %scaled, %sum : tensor<32xf64>, tensor<32xf64>
}
