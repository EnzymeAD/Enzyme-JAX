// REQUIRES: triton
// DEFINE: %{products} = --enzyme-triton-opt="function=scaled reassociate-gradient-products=true"
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=scaled" --cse | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s %{products} --cse | FileCheck %s
// RUN: sed 's/f64/f32/g' %s | enzymexlamlir-opt %{products} --cse | FileCheck %s
// RUN: sed 's/f64/f16/g' %s | enzymexlamlir-opt %{products} --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%u =/s/ fastmath<fast>//' %s | enzymexlamlir-opt %{products} --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%sy =/s/ fastmath<fast>//' %s | enzymexlamlir-opt %{products} --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/2.5/1.0e-310/' %s | enzymexlamlir-opt %{products} --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%u, %%v, %%x/%%u, %%v, %%sx/' %s | enzymexlamlir-opt %{products} --cse | FileCheck %s --check-prefix=KEEP

// Both (s*x)*c and (y*s)*c can reuse one fast product s*c. Keep the
// original order if either inner product escapes or is strict.
// CHECK-LABEL: tt.func @scaled(
// CHECK: %[[C:.*]] = arith.constant dense<2.500000e+00>
// CHECK: %[[SC:.*]] = arith.mulf %arg0, %[[C]] fastmath<fast>
// CHECK: %[[U:.*]] = arith.mulf %arg1, %[[SC]] fastmath<fast>
// CHECK: %[[V:.*]] = arith.mulf %arg2, %[[SC]] fastmath<fast>
// CHECK: tt.return %[[U]], %[[V]], %arg1
// KEEP-LABEL: tt.func @scaled(
// KEEP: %[[SX:.*]] = arith.mulf %arg0, %arg1
// KEEP: %[[SY:.*]] = arith.mulf %arg2, %arg0
// KEEP: arith.mulf %[[SX]],
// KEEP: arith.mulf %[[SY]],
tt.func @scaled(%s: tensor<32xf64>, %x: tensor<32xf64>, %y: tensor<32xf64>) -> (tensor<32xf64>, tensor<32xf64>, tensor<32xf64>) {
  %c = arith.constant dense<2.5> : tensor<32xf64>
  %sx = arith.mulf %s, %x fastmath<fast> : tensor<32xf64>
  %sy = arith.mulf %y, %s fastmath<fast> : tensor<32xf64>
  %u = arith.mulf %sx, %c fastmath<fast> : tensor<32xf64>
  %v = arith.mulf %sy, %c fastmath<fast> : tensor<32xf64>
  tt.return %u, %v, %x : tensor<32xf64>, tensor<32xf64>, tensor<32xf64>
}
