// REQUIRES: triton
// DEFINE: %{products} = --enzyme-triton-opt="function=square reassociate-gradient-products=true"
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=square" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s %{products} | FileCheck %s
// RUN: sed 's/f64/f32/g' %s | enzymexlamlir-opt %{products} | FileCheck %s
// RUN: sed '/^  %%pair =/s/ fastmath<fast>//' %s | enzymexlamlir-opt %{products} | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%other =/s/ fastmath<fast>//' %s | enzymexlamlir-opt %{products} | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%first =/s/ fastmath<fast>//' %s | enzymexlamlir-opt %{products} | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%pair =/s/%%x/%%y/' %s | enzymexlamlir-opt %{products} | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/f64/f16/g' %s | enzymexlamlir-opt %{products} | FileCheck %s --check-prefix=KEEP

// d((c * x) * x) forms two products of the seed, x and c. The original
// strictly rounded c * x stays intact. A second product with a different
// input, a strict operation, or a narrow type must keep its own order.
// CHECK-LABEL: tt.func @square(
// CHECK: %[[P:.*]] = arith.mulf %arg0,
// CHECK: %[[A:.*]] = arith.mulf %arg2, %[[P]] fastmath<fast>
// CHECK-NOT: arith.mulf
// CHECK: tt.return %[[P]], %[[A]], %[[A]]
// KEEP-LABEL: tt.func @square(
// KEEP-COUNT-4: arith.mulf
// KEEP: tt.return
tt.func @square(%x: tensor<32xf64>, %y: tensor<32xf64>, %seed: tensor<32xf64>) -> (tensor<32xf64>, tensor<32xf64>, tensor<32xf64>) {
  %c = arith.constant dense<1.75> : tensor<32xf64>
  %scaled = arith.mulf %x, %c : tensor<32xf64>
  %pair = arith.mulf %seed, %x fastmath<fast> : tensor<32xf64>
  %first = arith.mulf %seed, %scaled fastmath<fast> : tensor<32xf64>
  %other = arith.mulf %pair, %c fastmath<fast> : tensor<32xf64>
  tt.return %scaled, %first, %other : tensor<32xf64>, tensor<32xf64>, tensor<32xf64>
}
